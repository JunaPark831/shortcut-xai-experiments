"""학습이 끝난 모델 하나를 놓고 하는 작은 측정들. 결과는 runs/<이름>/<측정>.npz, 끝난 표시는 <측정>_done.json.
dissect(채널이 패치를 보는가, L09) · adv(공격자가 본 패치, L14) · dose(반사실 용량-반응, L11)
· knn(학습 없이 쓰기, L13) · detect(bias 라벨 없이 충돌 표본 찾기, L13)"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import xp
from common import DEV, PATCH, corner_origin, now, palette, paste, patch_mask, upsample
from xp import amp, apply_cue


def _open(name, tag):
    d = xp.RUNS / name
    if (d / f"{tag}_done.json").exists():
        return None
    net, c = xp.load(name)
    for q in net.parameters():
        q.requires_grad_(False)
    return d, net, c, time.time()


def _close(d, tag, t0, **arrays):
    np.savez_compressed(d / f"{tag}.npz", **{k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in arrays.items()})
    (d / f"{tag}_done.json").write_text(json.dumps(dict(sec=round(time.time() - t0, 1), finished=now())))
    torch.cuda.empty_cache()


def _subset(data, n, key="s1000"):
    idx = torch.as_tensor(xp.subsets(data.y_te)[key][:n], device=DEV)
    return idx, torch.from_numpy(data.y_te).to(DEV)[idx], torch.from_numpy(data.w_te).to(DEV)[idx]


@torch.no_grad()
def dissect(name, data, n=1000):
    """Network Dissection (L09 p.8-13)을 '패치'라는 개념 하나에 적용한다 (ResNet만).
    채널마다 활성 상위 q인 영역과 패치 자리의 IoU. q는 원문의 0.5%와 패치 넓이(1.15%) 두 가지, 격자는 56x56
    (패치 = 정확히 6x6칸). 입력은 틀린 색 패치를 붙인 사진. 함께 저장: 패치 자리 / 그 밖의 평균 활성을
    패치가 있을 때(wrong)와 없을 때(none) 각각 - 채널이 '자리'가 아니라 '패치'에 반응하는지 가르기 위해서다."""
    o = _open(name, "dissect")
    if o is None or o[2]["arch"] != "resnet18":
        return
    d, net, c, t0 = o
    idx, _, w = _subset(data, n)
    pm = F.avg_pool2d(patch_mask(device=DEV).float()[None, None], 4)[0, 0] > 0.5
    out = {}
    for layer in ("layer1", "layer2", "layer3", "layer4"):
        store = {}
        h = getattr(net.body, layer).register_forward_hook(lambda m, i, o_: store.__setitem__("a", o_))
        acts = {}
        for cond in ("wrong", "none"):
            a = []
            for i in range(0, len(idx), 100):
                x = upsample(data.x_te[idx[i:i + 100]].float() / 255.0)
                with amp():
                    net(apply_cue(x, w[i:i + 100], c["cue"]) if cond == "wrong" else x)
                a.append(store["a"].float())
            acts[cond] = torch.cat(a)
        h.remove()
        up = lambda t: F.interpolate(t, size=(56, 56), mode="bilinear", align_corners=False)
        for cond, a in acts.items():
            tot, ins = torch.zeros(a.shape[1], device=DEV), torch.zeros(a.shape[1], device=DEV)
            for i in range(0, len(a), 100):
                u = up(a[i:i + 100])
                tot += u.sum((0, 2, 3))
                ins += (u * pm).sum((0, 2, 3))
            out[f"{layer}_in_{cond}"] = ins / (len(a) * pm.sum())
            out[f"{layer}_out_{cond}"] = (tot - ins) / (len(a) * (~pm).sum())
        a = acts["wrong"]
        flat = a.transpose(0, 1).flatten(1)
        for q in (0.005, 0.0115):
            thr = flat.topk(max(1, int(q * flat.shape[1])), dim=1).values[:, -1]
            inter, union = torch.zeros(a.shape[1], device=DEV), torch.zeros(a.shape[1], device=DEV)
            for i in range(0, len(a), 100):
                on = up(a[i:i + 100]) > thr[None, :, None, None]
                inter += (on & pm).sum((0, 2, 3))
                union += (on | pm).sum((0, 2, 3))
            out[f"{layer}_iou_q{q}"] = inter / union
        del acts, a, flat
    _close(d, "dissect", t0, **out)


def adv(name, data, n=1000):
    """공격자의 눈으로 본 패치 (L14). 출발 입력은 맞는 색 패치를 붙인 사진, 손실은 정답에 대한 cross-entropy.
    ① 사진 전체 L∞: FGSM과 PGD-10 (eps 1, 2, 4, 8 / 255)
    ② 패치 자리 24x24 안만 마음대로 바꾸는 PGD-50  ③ 대조: 같은 넓이의 왼쪽 위 구석만 바꾸는 PGD-50.
    저장: 공격 뒤의 예측 (n,)."""
    o = _open(name, "adv")
    if o is None:
        return
    d, net, c, t0 = o
    idx, y, w = _subset(data, n)
    out = {k: [] for k in ["clean", "patch", "corner"] + [f"{a}_e{e}" for a in ("fgsm", "pgd") for e in (1, 2, 4, 8)]}
    masks = {k: patch_mask(corner=cn, device=DEV).float()[None, None] for k, cn in (("patch", "br"), ("corner", "tl"))}
    for i in range(0, len(idx), 250):
        yb = y[i:i + 250]
        x = apply_cue(upsample(data.x_te[idx[i:i + 250]].float() / 255.0), yb, c["cue"])
        with amp():
            adv_x = {"clean": x}
            for e in (1, 2, 4, 8):
                xg = x.clone().requires_grad_(True)
                (g,) = torch.autograd.grad(F.cross_entropy(net(xg).float(), yb), xg)
                adv_x[f"fgsm_e{e}"] = (x + e / 255 * g.sign()).clamp(0, 1)
                adv_x[f"pgd_e{e}"] = xp.pgd(net, x, yb, e / 255, e / 255 / 4, 10)
            for k, m in masks.items():
                adv_x[k] = xp.pgd(net, x, yb, None, 0.05, 50, mask=m)
            with torch.no_grad():
                for k, xa in adv_x.items():
                    out[k].append(net(xa).float().argmax(1))
    _close(d, "adv", t0, idx=idx, y=y, w=w, **{k: torch.cat(v) for k, v in out.items()})


SIZES = (4, 8, 12, 16, 24, 32, 48, 64)


@torch.no_grad()
def dose(name, data, n=1000):
    """반사실 입력의 용량-반응 (L11 p.8-11, 패치 단서만). ① 패치 색을 맞는 색에서 틀린 색으로 11단계로 섞는다
    ② 패치 한 변을 4~64px로 바꾼다 (맞는 색 / 틀린 색). 저장: logit - mix (n,11,10), size (n,8,2,10)."""
    o = _open(name, "dose")
    if o is None or o[2]["cue"] != "patch":
        return
    d, net, c, t0 = o
    idx, y, w = _subset(data, n)
    pal, (r0, c0) = palette(DEV), corner_origin("br", PATCH)
    mix, size = [], []
    for i in range(0, len(idx), 250):
        x = upsample(data.x_te[idx[i:i + 250]].float() / 255.0)
        yb, wb = y[i:i + 250], w[i:i + 250]
        row = []
        for t in np.linspace(0, 1, 11):
            xt = x.clone()
            xt[:, :, r0:, c0:] = ((1 - t) * pal[yb] + t * pal[wb])[:, :, None, None]
            with amp():
                row.append(net(xt).float())
        mix.append(torch.stack(row, 1))
        with amp():
            size.append(torch.stack([torch.stack([net(paste(x, s, size=sz)).float() for s in (yb, wb)], 1)
                                     for sz in SIZES], 1))
    _close(d, "dose", t0, idx=idx, y=y, w=w, mix=torch.cat(mix), size=torch.cat(size), sizes=np.array(SIZES))


@torch.no_grad()
def knn(name, data, k=20, limit=None):
    """학습 없이 쓰기 (L13 p.12): 그 실행의 backbone 특징에서 cosine kNN(유사도 가중 투표).
    이웃 후보는 학습 사진이고 단서는 그 실행의 p 규칙대로 붙어 있다. 저장: 테스트 예측 match / wrong / none."""
    o = _open(name, "knn")
    if o is None:
        return
    d, net, c, t0 = o
    n = limit or len(data.y_tr)
    s_tr = torch.from_numpy(data.train_patches(c["p"], c["seed"])[:n]).to(DEV)
    y_tr = torch.from_numpy(data.y_tr[:n]).to(DEV)
    bank = F.normalize(xp.features(net, data.x_tr[:n], s_tr, c["cue"]), dim=1)
    m = limit or len(data.y_te)
    y, w = torch.from_numpy(data.y_te[:m]).to(DEV), torch.from_numpy(data.w_te[:m]).to(DEV)
    out = {}
    for cond, s in (("match", y), ("wrong", w), ("none", None)):
        pred = []
        for i in range(0, m, 500):
            x = upsample(data.x_te[i:min(i + 500, m)].float() / 255.0)
            with amp():
                f = net.feats(apply_cue(x, s[i:i + 500], c["cue"]) if s is not None else x).float()
            sim, nb = (F.normalize(f, dim=1) @ bank.T).topk(min(k, n), dim=1)
            vote = torch.zeros(len(f), 10, device=DEV).scatter_add_(1, y_tr[nb], (sim / 0.07).exp())
            pred.append(vote.argmax(1))
        out[cond] = torch.cat(pred)
    _close(d, "knn", t0, y=y, w=w, **out)


@torch.no_grad()
def detect(name, data, limit=None):
    """bias 라벨 없이 '단서와 어긋난 표본' 찾기 (L13 p.56-59). 그 실행의 학습 사진(학습 때 단서 그대로)의
    표본별 손실을 저장한다. 손실이 큰 표본이 충돌 표본인지는 AUROC로 본다 (analyze에서)."""
    o = _open(name, "detect")
    if o is None:
        return
    d, net, c, t0 = o
    n = limit or len(data.y_tr)
    s = torch.from_numpy(data.train_patches(c["p"], c["seed"])[:n]).to(DEV)
    y = torch.from_numpy(data.y_tr[:n]).to(DEV)
    loss = F.cross_entropy(xp.predict(net, data.x_tr[:n], s, c["cue"]), y, reduction="none")
    _close(d, "detect", t0, loss=loss.half(), conflict=(s != y))
