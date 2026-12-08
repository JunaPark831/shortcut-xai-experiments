"""fit()의 틀에 들어가지 않는 고치기 방법: 마지막 층 재학습(DFR, L13 p.55)과
라벨 없는 대조 학습으로 backbone을 새로 만드는 SimCLR 이어 학습(L13 p.2 pretraining, 요청 3)."""
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import xp
from common import CLASSES, DEV, IMG, now, upsample
from xp import CL, amp, apply_cue


# ---------------------------------------------------------------- DFR
def logreg(f, y, lam):
    """다항 로지스틱 회귀 (L-BFGS, ℓ2). ponytail: DFR 원문은 ℓ1. 희소성이 필요해지면 바꾼다."""
    W = torch.zeros(10, f.shape[1], device=f.device, requires_grad=True)
    b = torch.zeros(10, device=f.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(f @ W.T + b, y) + lam * W.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def dfr(name, src, n_per_class, p_rule, seed, data, limit=None):
    """src 실행의 backbone을 얼린 채 head만 다시 맞춘다. 재료는 검증 4,000장 가운데 클래스마다 n장이고
    단서는 p_rule로 붙인다 (0.10 = 단서와 라벨이 독립 = 그룹 균형, 그 밖 = 같은 사진·편향된 단서의 대조군).
    규제 세기는 선택용 1,000장(같은 규칙)으로 고른다."""
    out = xp.RUNS / name
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    net, cs = xp.load(src)
    tr, se = xp.val_parts(data.y_va)
    tr, se = np.sort(np.concatenate([tr[data.y_va[tr] == k][:n_per_class] for k in range(10)])), se[:limit]
    s_all = torch.from_numpy(data.val_patches(p_rule, seed)).to(DEV)
    y_all = torch.from_numpy(data.y_va).to(DEV)
    tr_t, se_t = torch.from_numpy(tr).to(DEV), torch.from_numpy(se).to(DEV)
    f, fs = (xp.features(net, data.x_va[i], s_all[i], cs["cue"]) for i in (tr_t, se_t))
    mu, sd = f.mean(0), f.std(0) + 1e-6
    best = (-1.0, None, None, None)
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        W, b = logreg((f - mu) / sd, y_all[tr_t], lam)
        acc = ((((fs - mu) / sd) @ W.T + b).argmax(1) == y_all[se_t]).float().mean().item()
        if acc >= best[0]:
            best = (acc, lam, W, b)
    acc, lam, W, b = best
    c = dict(name=name, arch=cs["arch"], init=f"run:{src}", reset_head=True, part="head", cue=cs["cue"], p=p_rule,
             seed=seed, method="dfr", n_per_class=n_per_class, lam=lam, src_p=cs["p"], started=now())
    (out / "config.json").write_text(json.dumps(c, indent=1))
    # 표준화를 head 가중치에 접어 넣는다: W((f-mu)/sd)+b = (W/sd)f + (b - W(mu/sd))
    torch.save({"fc.weight": (W / sd).cpu(), "fc.bias": (b - (W * (mu / sd)).sum(1)).cpu()}, out / "best.pt")
    (out / "done.json").write_text(json.dumps(dict(best_val_acc=acc, lam=lam, n_train=len(tr),
                                                   total_sec=round(time.time() - t0, 1), finished=now())))
    del net
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- SimCLR 이어 학습
_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def jitter(x, gen):
    """SimCLR의 색 증강을 표본마다 따로 건다: 80%에 밝기·대비·채도(±0.8)와 색상(±0.2바퀴), 20%는 흑백."""
    b, dev = x.shape[0], x.device

    def r(lo, hi):
        return torch.rand(b, 1, 1, 1, device=dev, generator=gen) * (hi - lo) + lo
    lum = torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)
    z = x * r(0.2, 1.8)
    m = z.mean((1, 2, 3), keepdim=True)
    z = (z - m) * r(0.2, 1.8) + m
    g = (z * lum).sum(1, keepdim=True)
    z = (z - g) * r(0.2, 1.8) + g
    th = r(-0.2, 0.2).view(b) * 2 * math.pi
    rot = torch.zeros(b, 3, 3, device=dev)
    rot[:, 0, 0] = 1
    rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = th.cos(), -th.sin(), th.sin(), th.cos()
    t = _YIQ.to(dev)
    z = torch.einsum("bij,bjhw->bihw", torch.linalg.inv(t) @ rot @ t, z).clamp(0, 1)
    z = torch.where(r(0, 1) < 0.8, z, x)
    return torch.where(r(0, 1) < 0.2, (z * lum).sum(1, keepdim=True).expand_as(z), z)


def rrc(x32, gen):
    """random resized crop(넓이 25~100%) + 좌우 뒤집기를 하면서 224로 키운다."""
    b, dev = x32.shape[0], x32.device
    u = torch.rand(b, 4, device=dev, generator=gen)
    sc = (0.25 + 0.75 * u[:, 0]).sqrt()
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = sc * torch.where(u[:, 3] < 0.5, -1.0, 1.0)
    theta[:, 1, 1] = sc
    theta[:, 0, 2] = (2 * u[:, 1] - 1) * (1 - sc)
    theta[:, 1, 2] = (2 * u[:, 2] - 1) * (1 - sc)
    return F.grid_sample(x32, F.affine_grid(theta, (b, 3, IMG, IMG), align_corners=False), mode="bilinear",
                         padding_mode="reflection", align_corners=False)


def simclr(name, jit, seed, data, p=0.99, epochs=20, lr=0.03, wd=5e-4, batch=256, limit=None):
    """ImageNet ResNet-18에서 시작해 편향된 학습 사진(p 규칙의 패치 포함)으로 라벨 없이 대조 학습한다.
    jit=True면 패치까지 색 증강이 걸려 '색에 무관한 특징' 쪽으로 밀린다. 뒤에 LP를 붙여 다시 잰다."""
    out = xp.RUNS / name
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    c = {**xp.DEFAULT, "name": name, "p": p, "seed": seed, "lr": lr, "wd": wd, "epochs": epochs,
         "method": f"simclr-jit{int(jit)}", "limit": limit}
    batch = min(batch, len(data.x_tr[:limit] if limit else data.x_tr) // 2 * 2)
    (out / "config.json").write_text(json.dumps({**c, "started": now(), "gpu": xp.gpu_name()}, indent=1))
    torch.manual_seed(seed)
    X = data.x_tr[:limit] if limit else data.x_tr
    n = len(X)
    s_t = torch.from_numpy(data.train_patches(p, seed)[:n]).to(DEV)
    net = xp.Net("resnet18", "imagenet", seed).to(DEV).to(memory_format=CL)
    proj = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)).to(DEV)
    opt = torch.optim.SGD(list(net.body.parameters()) + list(proj.parameters()), lr=lr, momentum=0.9,
                          nesterov=True, weight_decay=wd)
    steps = math.ceil(n / batch)
    total, warm = epochs * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                              0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    log, t_start = [], time.time()
    net.train()
    for ep in range(1, epochs + 1):
        perm, tot = torch.randperm(n, device=DEV, generator=gen), 0.0
        for i in range(0, n - 1, batch):
            idx = perm[i:i + batch]
            x0 = X[idx].float() / 255.0
            v = torch.cat([apply_cue(rrc(x0, gen), s_t[idx], "patch") for _ in range(2)])
            if jit:
                v = jitter(v, gen)
            with amp():
                z = F.normalize(proj(net.feats(v)).float(), dim=1)
            sim = z @ z.T / 0.2
            sim.fill_diagonal_(-1e9)
            k = len(idx)
            loss = F.cross_entropy(sim, torch.cat([torch.arange(k, 2 * k), torch.arange(k)]).to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * k
        log.append(dict(epoch=ep, loss=tot / n))
        (out / "log.json").write_text(json.dumps(log, indent=1))
    torch.save({k_: v_.detach().cpu() for k_, v_ in net.state_dict().items()}, out / "best.pt")
    (out / "done.json").write_text(json.dumps(dict(final_loss=log[-1]["loss"], epochs=epochs,
                                                   total_sec=round(time.time() - t_start, 1), finished=now())))
    del net, opt
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- CLIP zero-shot (L12)
class ZeroShot(nn.Module):
    """CLIP ViT-B/32를 학습 없이 쓴다. feats = 정규화한 이미지 임베딩, fc = (logit scale) x 텍스트 임베딩.
    우리 데이터의 편향된 라벨을 한 번도 보지 않은 모델이라, 패치를 따라가는지의 기준선이자 증류의 선생이 된다."""

    def __init__(self):
        super().__init__()
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
        with torch.no_grad():
            t = F.normalize(m.encode_text(tok([f"a photo of a {k}." for k in CLASSES])).float(), dim=1)
        self.visual, self.fc = m.visual, nn.Linear(t.shape[1], 10)
        self.fc.weight.data, self.fc.bias.data = m.logit_scale.exp().item() * t, torch.zeros(10)
        self.register_buffer("mean", torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1))

    def feats(self, x):
        return F.normalize(self.visual((x - self.mean) / self.std).float(), dim=1)

    def forward(self, x):
        return self.fc(self.feats(x))


@torch.no_grad()
def clip_zeroshot(data, limit=None):
    """① 테스트 평가를 다른 실행과 같은 형식으로 저장 ② 패치 없는 학습 사진의 logit을 선생으로 저장."""
    out = xp.RUNS / "clip_zs"
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    t0, net = time.time(), ZeroShot().to(DEV).eval()
    (out / "config.json").write_text(json.dumps(dict(name="clip_zs", arch="clip_b32_zs", cue="patch", p=None, seed=0,
                                                     method="zeroshot", started=now())))
    xp.evaluate_net(net, "patch", out, data, limit)
    X = data.x_tr[:limit] if limit else data.x_tr
    logits = []
    for i in range(0, len(X), 500):
        with amp():
            logits.append(net(upsample(X[i:i + 500].float() / 255.0)).float().cpu())
    logits = torch.cat(logits)
    torch.save(logits, out / "teacher_train.pt")
    acc = (logits.argmax(1).numpy() == data.y_tr[:len(X)]).mean()
    (out / "done.json").write_text(json.dumps(dict(teacher_train_acc=float(acc), total_sec=round(time.time() - t0, 1),
                                                   finished=now())))
    del net
    torch.cuda.empty_cache()
