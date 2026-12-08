"""LP 종합 제거기.   python lp_remove.py [--quick]
얼린 ImageNet ResNet-18 특징(512개)에서, 단서(색 네모 / 흑백 무늬 네모 / 전체 색조 / 전체 줄무늬)가 바뀔 때
특징이 함께 움직이는 방향을 찾아 빼고, 마지막 층만 다시 학습해 '틀린 단서를 따라가는 비율'이 사라지는지 본다.
몸통을 학습하지 않으므로 특징은 한 번만 뽑아 runs_lp_remove/feats.pt 에 두고(있으면 건너뜀) 조건마다 head만 학습한다.

head 학습은 LP 설정(SGD nesterov, lr 0.1, wd 5e-4, 15에폭, batch 256, warmup 1에폭 + cosine)을 저장한 특징 위에서 돌린다.
원래 LP와 다른 점: 증강(random crop, flip)이 없고, 검증으로 에폭을 고르지 않고 마지막 에폭을 쓴다.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import common as C
import xp

QUICK = "--quick" in sys.argv
OUT = Path(__file__).resolve().parent / ("runs_lp_remove_quick" if QUICK else "runs_lp_remove")
DEV = torch.device("mps" if torch.backends.mps.is_available() else C.DEV)
CUES = ("patch", "pattern", "tint", "grating")
P, SEEDS, K = 0.99, (0, 1, 2), 9          # K: 단서 10가지를 가르는 데 필요한 방향은 사진마다 최대 9개
N = dict(tr=2000, te=500, dir=100) if QUICK else dict(tr=None, te=None, dir=2000)


# ---------------------------------------------------------------- 특징 뽑기
@torch.no_grad()
def feats(net, X, s=None, cue=None, batch=250):
    """X: uint8 (N,3,32,32) cpu, s: (N,) 단서 번호 또는 None(단서 없음). 512차원 특징 (cpu, fp32)."""
    out = []
    for i in range(0, len(X), batch):
        x = C.upsample(X[i:i + batch].to(DEV).float() / 255.0)
        if cue:
            x = xp.apply_cue(x, s[i:i + batch].to(DEV), cue)
        out.append(net.feats(x).float().cpu())
    return torch.cat(out)


def extract():
    f = OUT / "feats.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    data = C.Splits(device="cpu")
    net = xp.Net("resnet18", "imagenet").to(DEV).eval()
    Xtr, Xte = data.x_tr[:N["tr"]], data.x_te[:N["te"]]
    ytr, yte = torch.from_numpy(data.y_tr)[:len(Xtr)], torch.from_numpy(data.y_te)[:len(Xte)]
    wte = torch.from_numpy(data.w_te)[:len(Xte)]
    idx_dir = torch.from_numpy(np.random.default_rng(0).choice(len(Xtr), N["dir"], replace=False))
    t0 = time.time()
    d = dict(ytr=ytr, yte=yte, wte=wte, none_tr=feats(net, Xtr), none_te=feats(net, Xte))
    print(f"단서 없음: {len(Xtr) + len(Xte)}장 {time.time() - t0:.0f}초 "
          f"({(len(Xtr) + len(Xte)) / (time.time() - t0):.0f}장/초, {DEV.type})", flush=True)
    for cue in CUES:
        t0 = time.time()
        c = dict(tr_match=feats(net, Xtr, ytr, cue), te_match=feats(net, Xte, yte, cue),
                 te_wrong=feats(net, Xte, wte, cue),
                 # 방향 찾기용: 같은 학습 사진에 단서 10가지를 다 넣는다 -> (n, 10, 512)
                 dir=torch.stack([feats(net, Xtr[idx_dir], torch.full((len(idx_dir),), k), cue) for k in range(10)], 1))
        for seed in SEEDS:  # 학습 단서 배정에서 라벨과 다른 단서를 받은 사진만 따로 뽑는다 (p=.99면 약 1%)
            s = torch.from_numpy(data.train_patches(P, seed))[:len(Xtr)]
            mis = (s != ytr).nonzero()[:, 0]
            c[f"mis{seed}"] = (mis, feats(net, Xtr[mis], s[mis], cue))
        d[cue] = c
        print(f"{cue}: {time.time() - t0:.0f}초", flush=True)
    OUT.mkdir(exist_ok=True)
    torch.save(d, f)
    return d


# ---------------------------------------------------------------- 방향 찾기와 빼기
def gram(Fd):
    """Fd: (n, 10, d). 사진마다 10가지 평균을 빼면 물체 정보는 지워지고 단서 때문에 달라진 부분만 남는다. 그 차이의 GᵀG."""
    D = (Fd - Fd.mean(1, keepdim=True)).reshape(-1, Fd.shape[-1]).double()
    return D.T @ D


def top_dirs(G, k):
    """단서가 바뀔 때 특징이 가장 많이 움직이는 방향 k개 (d, k)."""
    return torch.linalg.eigh(G).eigenvectors.flip(1)[:, :k]


def orth(*U):
    return torch.linalg.qr(torch.cat(U, 1)).Q


def captured(G, U):
    """단서로 인한 움직임 중 부분공간 U가 담는 비율."""
    return float(torch.trace(U.T @ G @ U) / torch.trace(G))


def remove(F, U, mu):
    """U 방향 성분을 0이 아니라 학습 특징의 평균값 mu로 맞춘다. 0으로 두면 이미 학습된 head가 본 적 없는 값이 되어
    정확도가 무너진다(처음에 그렇게 짰다가 '시험 때만 뺌' 조건의 정확도가 .3으로 나와서 고침)."""
    return F if U is None else F - (((F - mu).double() @ U) @ U.T).float()


# ---------------------------------------------------------------- head 학습과 채점
def fit_head(F, y, seed, epochs=15, lr=0.1, wd=5e-4, batch=256):
    torch.manual_seed(seed)
    fc = nn.Linear(F.shape[1], 10)
    opt = torch.optim.SGD(fc.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    steps = math.ceil(len(F) / batch)
    total, warm = epochs * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                              0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(F), generator=g)
        for i in range(0, len(F), batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            nn.functional.cross_entropy(fc(F[j]), y[j]).backward()
            opt.step()
            sched.step()
    return fc


@torch.no_grad()
def score(fc, m, w, n, y, wr):
    pm, pw, pn = (fc(x).argmax(1) for x in (m, w, n))
    f = lambda t: float(t.float().mean())
    return dict(follow=f(pw == wr) - f(pn == wr), acc_none=f(pn == y), acc_wrong=f(pw == y), acc_match=f(pm == y))


def demo():
    """답을 아는 가짜 특징: 내용 + 단서 벡터. 찾은 방향 9개가 단서 움직임을 전부 담고, 빼면 단서 차이가 0이 되어야 한다."""
    g = torch.Generator().manual_seed(0)
    cue_vec = torch.randn(10, 64, generator=g)
    Fd = torch.randn(50, 1, 64, generator=g) + cue_vec[None]
    G = gram(Fd)
    U = top_dirs(G, 9)
    assert captured(G, U) > 0.9999, captured(G, U)
    F2 = Fd.reshape(-1, 64)
    R = remove(F2, U, F2.mean(0)).reshape(50, 10, 64)
    assert (R - R.mean(1, keepdim=True)).abs().max() < 1e-4
    assert torch.allclose(R.reshape(-1, 64).mean(0), F2.mean(0), atol=1e-4)  # 평균은 그대로여야 한다
    assert captured(G, orth(torch.randn(64, 9, generator=g).double())) < 0.5


def main():
    demo()
    d = extract()
    y, yte, wte = d["ytr"], d["yte"], d["wte"]
    G = {c: gram(d[c]["dir"]) for c in CUES}
    own = {c: top_dirs(G[c], K) for c in CUES}
    allU = orth(*own.values())
    rnd = lambda k, seed: orth(torch.randn(512, k, generator=torch.Generator().manual_seed(100 + seed)).double())
    info = {c: dict(dh_rel=float(((d[c]["te_wrong"] - d[c]["te_match"]).norm(dim=1) / d[c]["te_match"].norm(dim=1)).mean()),
                    cap_own9=captured(G[c], own[c]), cap_own36=captured(G[c], top_dirs(G[c], 4 * K)),
                    cap_all36=captured(G[c], allU),
                    cap_others27=captured(G[c], orth(*(own[o] for o in CUES if o != c)))) for c in CUES}
    rows = []
    for c in CUES:
        f = d[c]
        others = orth(*(own[o] for o in CUES if o != c))
        for seed in SEEDS:
            Ftr = f["tr_match"].clone()
            Ftr[f[f"mis{seed}"][0]] = f[f"mis{seed}"][1]
            base, mu = fit_head(Ftr, y, seed), Ftr.mean(0)
            conds = [("그대로", None, False), ("이 단서 9개 (시험 때만 뺌)", own[c], False), ("네 단서 36개 (시험 때만 뺌)", allU, False),
                     ("이 단서 9개", own[c], True), ("이 단서 36개", top_dirs(G[c], 4 * K), True), ("네 단서 36개", allU, True),
                     ("다른 세 단서 27개", others, True), ("무작위 36개", rnd(4 * K, seed), True)]
            for name, U, refit in conds:
                fc = fit_head(remove(Ftr, U, mu), y, seed) if refit else base
                rows.append(dict(cue=c, cond=name, seed=seed, **score(
                    fc, *(remove(x, U, mu) for x in (f["te_match"], f["te_wrong"], d["none_te"])), yte, wte)))
        print(f"{c} 끝", flush=True)
    for seed in SEEDS:  # 단서가 아예 없는 자료: 방향을 빼는 것 자체가 물체 인식을 얼마나 깎는가
        for name, U in (("그대로", None), ("네 단서 36개", allU), ("무작위 36개", rnd(4 * K, seed))):
            mu = d["none_tr"].mean(0)
            fc = fit_head(remove(d["none_tr"], U, mu), y, seed)
            acc = float((fc(remove(d["none_te"], U, mu)).argmax(1) == yte).float().mean())
            rows.append(dict(cue="단서 없음", cond=name, seed=seed, acc_none=acc))
    (OUT / "results.json").write_text(json.dumps(dict(info=info, rows=rows, n_train=len(y), n_test=len(yte)),
                                                 ensure_ascii=False, indent=1))
    print("\n단서별 특징 이동과 방향이 담는 비율")
    for c, v in info.items():
        print(f"  {c:8s} " + "  ".join(f"{k}={x:.3f}" for k, x in v.items()))
    T = 4.303  # t(0.975, 자유도 2): seed 3개의 95% 신뢰구간
    print(f"\n{'단서':10s} {'조건':28s} {'따라가기':>16s} {'단서 없음':>9s} {'틀린 단서':>9s} {'맞는 단서':>9s}")
    for c in CUES + ("단서 없음",):
        for name in dict.fromkeys(r["cond"] for r in rows if r["cue"] == c):
            g = [r for r in rows if r["cue"] == c and r["cond"] == name]
            m = lambda k: np.mean([r[k] for r in g]) if k in g[0] else float("nan")
            ci = T * np.std([r["follow"] for r in g], ddof=1) / math.sqrt(len(g)) if "follow" in g[0] else float("nan")
            print(f"{c:10s} {name:28s} {m('follow'):8.3f} ±{ci:5.3f} {m('acc_none'):9.3f} {m('acc_wrong'):9.3f} {m('acc_match'):9.3f}")


if __name__ == "__main__":
    main()
