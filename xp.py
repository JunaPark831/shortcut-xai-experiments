"""실험 공통부. 팀원 저장소의 common.py(데이터·분할·패치·증강)를 그대로 쓰고, 그 위에
단서 종류, 모델(픽셀 공간 입력), 학습 한 회(fit), 평가(evaluate)를 얹는다.
기본 설정(ResNet-18, 색 패치, method=erm)은 팀원 train.py와 같은 계산이 되도록 맞췄다."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import common as C
from common import DEV, IMG, PATCH, TEST_SEED, augment32, blur224, now, palette, paste, upsample

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
CL = torch.channels_last
PRETRAINED = True  # run.py --no-pretrained 가 끈다 (맥에서 코드 경로만 확인할 때)


def amp():
    return torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda")


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- 단서 (L07 p.27: 넣어 둔 bias = 정답 영역)
TINT, GRATE = 0.15, 0.06
LOCAL = ("patch", "pattern")  # 자리가 정해진 단서. 나머지는 사진 전체에 퍼진 단서
_cache = {}


def _patterns(dev):
    """흑백 무늬 10개(24x24): 세로·가로·대각 줄무늬 x 주기 2종 + 바둑판 2종."""
    if ("pat", dev) not in _cache:
        yy, xx = torch.meshgrid(torch.arange(PATCH), torch.arange(PATCH), indexing="ij")
        f = [xx // 3, xx // 6, yy // 3, yy // 6, (xx + yy) // 4, (xx + yy) // 8,
             (xx - yy + 24) // 4, (xx - yy + 24) // 8, xx // 4 + yy // 4, xx // 8 + yy // 8]
        _cache["pat", dev] = (torch.stack(f) % 2).float().to(dev)
    return _cache["pat", dev]


def _gratings(dev):
    """사진 전체에 더하는 옅은 사인 줄무늬 10개: 주기 2종(8, 16 px) x 방향 5종."""
    if ("gr", dev) not in _cache:
        yy, xx = torch.meshgrid(torch.arange(IMG).float(), torch.arange(IMG).float(), indexing="ij")
        g = [torch.sin(2 * math.pi * (xx * math.cos(a) + yy * math.sin(a)) / per)
             for per in (8, 16) for a in (math.pi * k / 5 for k in range(5))]
        _cache["gr", dev] = torch.stack(g).to(dev)
    return _cache["gr", dev]


def apply_cue(x, s, cue="patch", size=PATCH, corner="br"):
    """x: (B,3,224,224) [0,1], s: (B,) 단서 번호. 단서를 넣은 새 텐서를 돌려준다."""
    if cue == "patch":
        return paste(x, s, corner=corner, size=size)
    if cue == "pattern":
        x = x.clone()
        r0, c0 = C.corner_origin(corner, PATCH)
        x[:, :, r0:r0 + PATCH, c0:c0 + PATCH] = _patterns(x.device)[s][:, None]
        return x
    if cue == "tint":
        return (1 - TINT) * x + TINT * palette(x.device)[s][:, :, None, None]
    if cue == "grating":
        return (x + GRATE * _gratings(x.device)[s][:, None]).clamp(0, 1)
    raise ValueError(cue)


# ---------------------------------------------------------------- 모델
ARCH = {"resnet18": None,
        "deit_s": "deit_small_patch16_224.fb_in1k",     # ImageNet 지도학습
        "dino_s": "vit_small_patch16_224.dino",         # ImageNet 자기지도 (같은 ViT-S/16)
        "clip_b32": "vit_base_patch32_clip_quickgelu_224.openai"}  # 언어 지도 (CLIP, 원래 가중치는 QuickGELU)


class Net(nn.Module):
    """픽셀 공간 [0,1] 입력을 받아 안에서 정규화한다. body = 특징 추출, fc = 10-클래스 선형 head."""

    def __init__(self, arch="resnet18", init="imagenet", seed=0):
        super().__init__()
        pre = init != "random" and PRETRAINED
        if init == "random":
            torch.manual_seed(seed)
        if arch == "resnet18":
            body = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pre else None)
            d, mean, std = 512, C.MEAN, C.STD
            body.fc = nn.Identity()
        else:
            import timm
            body = timm.create_model(ARCH[arch], pretrained=pre, num_classes=0)
            d, mean, std = body.num_features, body.pretrained_cfg["mean"], body.pretrained_cfg["std"]
        torch.manual_seed(seed)  # 같은 seed면 전략이 달라도 head 초기값이 같다 (팀원 build_model과 같은 순서)
        self.body, self.fc = body, nn.Linear(d, 10)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def feats(self, x):
        return self.body(((x - self.mean) / self.std).contiguous(memory_format=CL))

    def forward(self, x):
        return self.fc(self.feats(x))


PARTS = ("all", "head", "conv1", "layer1", "layer2", "layer3", "layer4")


def set_trainable(net, part):
    """part: all | head | conv1(첫 층) | layer1..4 (그 블록과 head만 학습)."""
    assert part in PARTS, part
    pre = ("body.conv1.", "body.bn1.") if part == "conv1" else (f"body.{part}.",)
    for n, q in net.named_parameters():
        q.requires_grad = part == "all" or n.startswith("fc.") or n.startswith(pre)


def train_mode(net, part):
    """학습하는 부분만 train 모드. 얼린 부분은 eval(BatchNorm 통계 고정)."""
    net.eval()
    if part == "all":
        net.train()
    elif part == "conv1":
        net.body.bn1.train()
    elif part != "head":
        getattr(net.body, part).train()


DEFAULT = dict(arch="resnet18", init="imagenet", part="all", cue="patch", method="erm", opt="sgd", batch=256,
               lr_head=None, split="train", select="id", n_per_class=None, limit=None, reset_head=False,
               up_from=None, up=50.0, eps=4 / 255, alpha=1.0)


def build(c):
    """config -> 학습 전 상태의 Net. init이 'run:이름'이면 그 실행의 best.pt에서 시작한다."""
    if c["init"].startswith("run:"):
        net, _ = load(c["init"][4:])
        if c.get("reset_head"):
            torch.manual_seed(c["seed"])
            net.fc = nn.Linear(net.fc.in_features, 10).to(DEV)
        return net
    return Net(c["arch"], c["init"], c["seed"]).to(DEV)


def load(name):
    d = RUNS / name
    c = json.loads((d / "config.json").read_text())
    net = build(c)
    sd = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=len(sd) > 2)  # head만 저장한 실행은 fc 두 개만 들어 있다
    return net.to(DEV).eval(), c


def state_of(net, c):
    sd = net.state_dict()
    if c["part"] == "head" and c["init"] != "random":  # backbone은 init에서 다시 만들 수 있다
        sd = {k: v for k, v in sd.items() if k.startswith("fc.")}
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


# ---------------------------------------------------------------- 학습
def val_parts(y_va):
    """검증 5,000장을 클래스마다 앞 400장(head 재학습용)과 뒤 100장(선택용)으로 나눈다."""
    tr, se = [], []
    for k in range(10):
        i = np.flatnonzero(y_va == k)
        tr.append(i[:400])
        se.append(i[400:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(se))


def arrays(c, data):
    """돌려주는 것: 학습 X(uint8, DEV)·Y·S 와 선택용 (X, Y, S).
    select: id = 학습과 같은 p의 검증(bias 라벨을 모를 때) | bal = 단서와 라벨이 독립인 검증(bias 라벨을 알 때)."""
    if c["split"] == "train":
        X, Y, S = data.x_tr, data.y_tr, data.train_patches(c["p"], c["seed"])
        val = (data.x_va, data.y_va, data.val_patches(C.P_INDEP if c["select"] == "bal" else c["p"], c["seed"]))
    else:
        tr, se = val_parts(data.y_va)
        s_all = data.val_patches(c["p"], c["seed"])
        if c["n_per_class"]:
            tr = np.sort(np.concatenate([tr[data.y_va[tr] == k][:c["n_per_class"]] for k in range(10)]))
        X, Y, S = data.x_va[torch.from_numpy(tr).to(DEV)], data.y_va[tr], s_all[tr]
        val = (data.x_va[torch.from_numpy(se).to(DEV)], data.y_va[se], s_all[se])
    if c["limit"]:
        X, Y, S = X[:c["limit"]], Y[:c["limit"]], S[:c["limit"]]
        val = tuple(a[:c["limit"]] for a in val)
    return X, Y, S, val


@torch.no_grad()
def predict(net, X, s, cue, batch=500):
    """증강 없이 단서만 넣은 입력의 logit. X: uint8 (N,3,32,32), s: (N,) tensor."""
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        with amp():
            out.append(net(apply_cue(upsample(X[i:i + batch].float() / 255.0), s[i:i + batch], cue)).float())
    return torch.cat(out)


@torch.no_grad()
def features(net, X, s, cue, batch=500):
    """predict와 같되 head 앞의 특징을 돌려준다."""
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        with amp():
            out.append(net.feats(apply_cue(upsample(X[i:i + batch].float() / 255.0), s[i:i + batch], cue)).float())
    return torch.cat(out)


def pgd(net, x, y, eps, alpha, steps, mask=None, loss_fn=None):
    """손실을 키우는 쪽으로 가는 PGD (L14 p.10). eps가 None이면 [0,1] 안에서 크기 제한 없이,
    mask(1,1,H,W)가 있으면 그 영역만 바꾼다. 무작위 시작."""
    loss_fn = loss_fn or (lambda o: F.cross_entropy(o, y))
    m = 1.0 if mask is None else mask
    d = (torch.rand_like(x) * 2 - 1) * (eps if eps is not None else 0.5) * m
    for _ in range(steps):
        d = d.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(loss_fn(net((x + d).clamp(0, 1)).float()), d)
        d = d + alpha * g.sign() * m
        if eps is not None:
            d = d.clamp(-eps, eps)
        d = (x + d).clamp(0, 1) - x
    return (x + d).detach()


def grl(x, lam):
    """값은 그대로, gradient는 -lam배 (gradient reversal, L12 p.28 / L13 p.54)."""
    return -lam * x + ((1 + lam) * x).detach()


def fit(cfg, data):
    """학습 1회. 결과 폴더(runs/<name>): config.json, log.json(에폭별), best.pt(검증 정확도 최고 에폭), done.json.
    method: erm | rw(충돌 표본 가중, L13 p.46) | gdro(Group DRO, p.47) | dann(bias 적대, p.48-54)
            | jtt(틀린 표본 가중, bias 라벨 없이, p.56-59) | lff(일부러 편향시킨 모델과 다르게, p.58-59)
            | cuerand(단서 무작위 증강) | cueadv(10색 중 최악의 색, L14 p.30) | pgdat(L∞ 적대 학습, L14 p.30)
            | kd(CLIP zero-shot 선생의 soft label로 증류, L12 zero-shot + 지식 증류)"""
    c = {**DEFAULT, **cfg}
    out = RUNS / c["name"]
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {**c, "started": now(), "torch": torch.__version__, "gpu": gpu_name()}, indent=1))
    torch.manual_seed(c["seed"])
    np.random.seed(c["seed"])
    X, Y, S, (xv, yv, sv) = arrays(c, data)
    n, p, method, part, cue = len(Y), c["p"], c["method"], c["part"], c["cue"]
    y_t, s_t = torch.from_numpy(Y).to(DEV), torch.from_numpy(S).to(DEV)
    yv_t, sv_t = torch.from_numpy(yv).to(DEV), torch.from_numpy(sv).to(DEV)
    # 에폭마다 보는 추적 지표: 검증 앞 1,000장에 맞는 색 / 틀린 색을 붙였을 때
    nt = c["limit"] or 1000
    ty = torch.from_numpy(data.y_va[:nt]).to(DEV)
    tw = torch.from_numpy(C.coupled_draws(data.y_va, TEST_SEED, 4)[1][:nt]).to(DEV)

    def split_params(m):  # (backbone 쪽, head 쪽) 학습 파라미터
        return ([q for k, q in m.named_parameters() if q.requires_grad and not k.startswith("fc.")],
                list(m.fc.parameters()))

    net = build(c).to(memory_format=CL)
    set_trainable(net, part)
    rest, head = split_params(net)
    wt, info, gq, net_b, bias_head, teacher = torch.ones(n, device=DEV), {}, None, None, None, None
    if method == "rw" and p < 1:
        wt = torch.where(s_t != y_t, p / (1 - p), 1.0)
    elif method == "jtt":
        idn, _ = load(c["up_from"])
        err, conf = predict(idn, X, s_t, cue).argmax(1) != y_t, s_t != y_t
        info = dict(n_err=int(err.sum()), n_conflict=int(conf.sum()), err_and_conflict=int((err & conf).sum()))
        wt = torch.where(err, float(c["up"]), 1.0)
        del idn
    elif method == "gdro":
        gq = torch.ones(20, device=DEV) / 20
    elif method == "dann":
        bias_head = nn.Linear(net.fc.in_features, 10).to(DEV)
        head += list(bias_head.parameters())
    elif method == "lff":
        net_b = build(c).to(memory_format=CL)
        set_trainable(net_b, part)
        rb, hb = split_params(net_b)
        rest, head = rest + rb, head + hb
    elif method == "kd":  # 선생 = CLIP zero-shot이 패치 없는 학습 사진에 낸 logit (fixes.clip_zeroshot)
        teacher = torch.load(RUNS / "clip_zs" / "teacher_train.pt", map_location=DEV)[:n].float().softmax(1)
    wt = wt / wt.mean()  # 평균 1로 맞춰 학습률의 뜻이 방법끼리 같게 한다

    groups = [g for g in (dict(params=rest, lr=c["lr"]), dict(params=head, lr=c["lr_head"] or c["lr"]))
              if g["params"]]
    if c["opt"] == "sgd":
        opt = torch.optim.SGD(groups, lr=c["lr"], momentum=0.9, nesterov=True, weight_decay=c["wd"])
    else:
        opt = torch.optim.AdamW(groups, lr=c["lr"], weight_decay=c["wd"])
    batch = min(c["batch"], n)
    steps = math.ceil(n / batch)
    total, warm = c["epochs"] * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                              0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    gen = torch.Generator(device=DEV)
    gen.manual_seed(c["seed"])

    log, best, best_ep, t_start, t = [], -1.0, 0, time.time(), 0
    for ep in range(1, c["epochs"] + 1):
        t0 = time.time()
        perm = torch.randperm(n, device=DEV, generator=gen)
        tl = torch.zeros((), device=DEV)
        tc = torch.zeros((), device=DEV)
        w_conf, w_alig = [], []
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            x = upsample(augment32(X[idx].float() / 255.0, gen))
            y, sb = y_t[idx], s_t[idx]
            if method == "cuerand":
                sb = torch.randint(0, 10, sb.shape, device=DEV, generator=gen)
            elif method == "cueadv":  # 전략 공간 = 패치 색 10가지. 안쪽 max는 eval 모드에서 고른다
                net.eval()
                with torch.no_grad(), amp():
                    ls = torch.stack([F.cross_entropy(net(apply_cue(x, torch.full_like(y, k), cue)).float(), y,
                                                      reduction="none") for k in range(10)])
                sb = ls.argmax(0)
            x = apply_cue(x, sb, cue)
            if method == "pgdat":
                net.eval()
                x = pgd(net, x, y, c["eps"], c["eps"] / 2, 3)
            train_mode(net, part)
            with amp():
                if part == "head":
                    with torch.no_grad():
                        f = net.feats(x)
                else:
                    f = net.feats(x)
                logits = net.fc(f).float()
                ce = F.cross_entropy(logits, y, reduction="none")
                if method == "gdro":  # 그룹 = (클래스, 단서가 맞는가) 20개
                    g = 2 * y + (sb == y)
                    cnt = torch.bincount(g, minlength=20)
                    lg = torch.zeros(20, device=DEV).index_add_(0, g, ce) / cnt.clamp(min=1)
                    gq = gq * torch.exp(0.01 * lg.detach())
                    gq = gq / gq.sum()
                    loss = (gq * lg).sum()
                elif method == "dann":
                    lam = 2 / (1 + math.exp(-10 * t / total)) - 1
                    loss = ce.mean() + F.cross_entropy(bias_head(grl(f.float(), lam)), sb)
                elif method == "lff":  # ponytail: 표본별 손실의 EMA 없이 그 배치의 값만 쓴다. 불안정하면 EMA를 넣는다
                    train_mode(net_b, part)
                    lb = net_b.fc(f if part == "head" else net_b.feats(x)).float()
                    ce_b = F.cross_entropy(lb, y, reduction="none")
                    gce = (1 - torch.exp(-0.7 * ce_b)) / 0.7  # GCE(q=0.7): 쉬운 표본에 더 끌린다
                    w = ce_b.detach() / (ce_b.detach() + ce.detach() + 1e-8)
                    loss = (w * ce).mean() + gce.mean()
                    w_conf.append(w[sb != y])
                    w_alig.append(w[sb == y])
                elif method == "kd":  # alpha=1이면 편향된 정답 라벨을 전혀 쓰지 않는다
                    soft = -(teacher[idx] * F.log_softmax(logits, 1)).sum(1)
                    loss = (c["alpha"] * soft + (1 - c["alpha"]) * ce).mean()
                else:
                    loss = (ce * wt[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            t += 1
            tl += ce.detach().sum()
            tc += (logits.detach().argmax(1) == y).sum()
        pv = predict(net, xv, sv_t, cue).argmax(1)
        pm, pw = predict(net, data.x_va[:nt], ty, cue).argmax(1), predict(net, data.x_va[:nt], tw, cue).argmax(1)
        row = dict(epoch=ep, train_loss=tl.item() / n, train_acc=tc.item() / n,
                   val_acc=(pv == yv_t).float().mean().item(), trk_match=(pm == ty).float().mean().item(),
                   trk_wrong=(pw == ty).float().mean().item(), trk_follow=(pw == tw).float().mean().item(),
                   sec=round(time.time() - t0, 1))
        if method == "lff":
            row["w_conflict"] = torch.cat(w_conf).mean().item() if sum(map(len, w_conf)) else None
            row["w_aligned"] = torch.cat(w_alig).mean().item()
        log.append(row)
        if row["val_acc"] >= best:
            best, best_ep = row["val_acc"], ep
            torch.save(state_of(net, c), out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
    done = dict(best_val_acc=best, best_epoch=best_ep, epochs=c["epochs"],
                total_sec=round(time.time() - t_start, 1), finished=now(), **info)
    (out / "done.json").write_text(json.dumps(done, indent=1))
    del net, opt
    torch.cuda.empty_cache()
    return done


# ---------------------------------------------------------------- 평가
def subsets(y_te):
    """고정 부분집합. s1000·s200은 팀원 ig.py와 같은 추첨이고, s2000은 거기에 클래스마다 100장을 더한 것."""
    rng = np.random.default_rng([TEST_SEED, 99])
    per = [rng.choice(np.flatnonzero(y_te == k), 100, replace=False) for k in range(10)]
    rng2 = np.random.default_rng([TEST_SEED, 98])
    ext = [rng2.choice(np.setdiff1d(np.flatnonzero(y_te == k), per[k]), 100, replace=False) for k in range(10)]
    s1000 = np.sort(np.concatenate(per))
    return dict(s200=np.sort(np.concatenate([a[:20] for a in per])), s1000=s1000,
                s2000=np.concatenate([s1000, np.sort(np.concatenate(ext))]))


def evaluate(name, data, limit=None):
    d = RUNS / name
    if (d / "eval_done.json").exists():
        return
    net, c = load(name)
    evaluate_net(net.to(memory_format=CL), c["cue"], d, data, limit)
    del net
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_net(net, cue, d, data, limit=None):
    """logit 저장 (fp32, TF32 끔). 전체 테스트: match / wrong / none. s2000: 단서 10가지 전부(colors)와
    패치 단서일 때의 '없앰' 정의들(gray / mean / blur, L06 p.16-18)과 자리를 왼쪽 위로 옮긴 패치.
    s1000: 마지막 층 특징(맞는 단서 / 틀린 단서 / 없음, fp32)과 head 가중치.  s200: 10가지 단서 전부의 특징(fp16)."""
    t0 = time.time()
    sub = subsets(data.y_te)
    if limit:
        sub = {k: v[:limit] for k, v in sub.items()}
    y_all, w_all = torch.from_numpy(data.y_te).to(DEV), torch.from_numpy(data.w_te).to(DEV)

    def run(idx, fn, feats=False):
        out = []
        for i in range(0, len(idx), 500):
            ii = torch.as_tensor(idx[i:i + 500], device=DEV)
            x = fn(upsample(data.x_te[ii].float() / 255.0), y_all[ii], w_all[ii])
            out.append((net.feats(x) if feats else net(x)).float().cpu())
        return torch.cat(out).numpy()

    def colour(k):
        return lambda x, y, w: apply_cue(x, torch.full_like(y, k), cue)

    def fill(kind):  # 패치 자리를 '정보 없음'으로 채우는 세 가지 방법
        def fn(x, y, w):
            v = {"gray": torch.full_like(x, 0.5), "mean": x.mean((2, 3), keepdim=True).expand_as(x),
                 "blur": blur224(x, 16)}[kind]
            m = C.patch_mask(device=x.device)
            return torch.where(m, v, x)
        return fn

    with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False, allow_tf32=False):
        full = np.arange(limit or len(data.y_te))
        res = dict(match=run(full, lambda x, y, w: apply_cue(x, y, cue)),
                   wrong=run(full, lambda x, y, w: apply_cue(x, w, cue)), none=run(full, lambda x, y, w: x),
                   colors=np.stack([run(sub["s2000"], colour(k)) for k in range(10)], 1))
        if cue == "patch":
            for kind in ("gray", "mean", "blur"):
                res[kind] = run(sub["s2000"], fill(kind))
            res["tl_match"] = run(sub["s2000"], lambda x, y, w: paste(x, y, corner="tl"))  # 자리를 옮긴 패치
            res["tl_wrong"] = run(sub["s2000"], lambda x, y, w: paste(x, w, corner="tl"))
        res["feat_match"] = run(sub["s1000"], lambda x, y, w: apply_cue(x, y, cue), True)
        res["feat_wrong"] = run(sub["s1000"], lambda x, y, w: apply_cue(x, w, cue), True)
        res["feat_none"] = run(sub["s1000"], lambda x, y, w: x, True)
        res["feat_colors"] = np.stack([run(sub["s200"], colour(k), True) for k in range(10)], 1).clip(-6e4, 6e4) \
            .astype(np.float16)
    np.savez_compressed(d / "test_logits.npz", W=net.fc.weight.float().cpu().numpy(),
                        b=net.fc.bias.float().cpu().numpy(), y=data.y_te, w=data.w_te,  # 라벨은 늘 테스트 전체
                        **{f"idx_{k}": v for k, v in sub.items()}, **res)
    (d / "eval_done.json").write_text(json.dumps(dict(n=len(full), sec=round(time.time() - t0, 1), finished=now())))
