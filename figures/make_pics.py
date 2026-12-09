"""발표용 '그림' 자료: 실제 입력 사진, 모델의 답, 저장된 attribution map을 그린다. 모델을 다시 돌리지 않고 저장된 결과만 읽는다.

  uv run --with torch --with torchvision --with timm --with numpy --with matplotlib python -I make_pics.py \
      <code 폴더> <B runs 폴더> <B results 폴더> <출력 폴더>

읽는 것 : <run>/test_logits.npz (none / match / wrong / colors 의 logit), <run>/attrib.npz (<method>_map), attrib.csv (rho, share)
모델   : color patch, p = 0.99, seed 0 의 LP / FT / Scratch (pic6 은 p = 0.10, 0.90 도). 사진을 고르는 규칙은 그림마다 적었고,
         규칙에 맞는 사진을 test index 순으로 앞에서부터 쓴다 (보기 좋은 것을 고르지 않는다). 그린 값은 모두 표준출력에 찍는다.
map    : (200, 2[Match, Wrong], 28, 28). 여기서는 Wrong 입력의 |값|을 지도마다 자기 최댓값으로 나눠 그린다 (make_maps.py 와 같다).
"""
import csv, pathlib, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

CODE, RUNS, RES, OUT = map(pathlib.Path, sys.argv[1:5])
sys.path.insert(0, str(CODE))
import torch
import common as C
import xp

INK, MUTE, EDGE, PAPER, HEAT = "#14213D", "#5B6472", "#9AA3B2", "#FAFAF7", (0.77, 0.09, 0.16)
MODELS = [("lp", "LP", "#1D5FD0"), ("ft", "FT", "#B94A0C"), ("scratch", "Scratch", "#8A3FA0")]
TAG = {"lp": "LP", "ft": "FT", "scratch": "SC"}
CLS, COLOR = C.CLASSES, "red green blue yellow magenta cyan white black orange purple".split()
NAMES = {"rise_blur": "RISE (blur)", "rise": "RISE (black)", "shap": "KernelSHAP", "lime": "LIME", "occ_blur": "Occlusion (blur) †", "occ_gray": "Occlusion (gray) †",
         "mp": "Meaningful Perturbation", "ig_blur": "IG (blur baseline)", "ig_gray": "IG (gray baseline)", "ig_black": "IG (black baseline)", "eg": "Expected Gradients",
         "cam": "Grad-CAM", "gcam3": "Grad-CAM (layer3)", "gcam2": "Grad-CAM (layer2)", "ggcam": "Guided Grad-CAM", "scorecam": "Score-CAM", "gxi": "Gradient × Input",
         "smooth": "SmoothGrad", "grad": "Gradient", "gbp": "Guided Backprop", "random": "Random map (control)", "edge": "Edge map (control)"}
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "text.color": INK})
W = 1664

load = lambda run, fn: np.load(RUNS / run / fn, allow_pickle=False)
x_te, y = C.load_cifar10()[2:]
w = C.coupled_draws(y, C.TEST_SEED, 3)[1]
L = {m: load(f"{m}_p0.99_s0", "test_logits.npz") for m, _, _ in MODELS}
A = {m: load(f"{m}_p0.99_s0", "attrib.npz") for m, _, _ in MODELS}
s200, s2000 = L["ft"]["idx_s200"], L["ft"]["idx_s2000"]
for m, _, _ in MODELS:
    assert (L[m]["y"] == y).all() and (L[m]["w"] == w).all() and (L[m]["idx_s2000"] == s2000).all()
    assert (A[m]["idx"][A[m]["in200"]] == s200).all()                       # map 줄 순서 = s200
    # colors[i, k] = 사진 s2000[i] 에 class k 의 색을 붙였을 때의 logit. k = w 이면 wrong, k = y 이면 match 와 같아야 한다.
    r = np.arange(2000)
    d = max(np.abs(L[m]["colors"][r, w[s2000]] - L[m]["wrong"][s2000]).max(), np.abs(L[m]["colors"][r, y[s2000]] - L[m]["match"][s2000]).max())
    assert d < 0.05, (m, d)
pred = {m: {k: L[m][k].argmax(1) for k in ("none", "wrong")} for m, _, _ in MODELS}
rows = list(csv.DictReader(open(RES / "attrib.csv", encoding="utf-8")))
val = lambda run, meth, key: float(next(r[key] for r in rows if r["run"] == run and r["method"] == meth))
share = lambda run, meth: 100 * val(run, meth, "share")
all_ok = lambda idx: np.all([pred[m]["none"][idx] == y[idx] for m, _, _ in MODELS], 0)   # 세 모델 모두 patch 없이 정답
cmap = LinearSegmentedColormap.from_list("heat", [HEAT + (0.0,), HEAT + (1.0,)])
P0 = C.IMG - C.PATCH


def pics(idx, s=None, cue="patch"):
    """test 사진 idx 를 224x224 (HWC, 0~1) 로. s 를 주면 그 class 의 cue 를 붙인다."""
    x = C.upsample(torch.from_numpy(x_te[np.atleast_1d(idx)]).float() / 255.0)
    if s is not None: x = xp.apply_cue(x, torch.as_tensor(np.atleast_1d(s)), cue)
    return x.permute(0, 2, 3, 1).numpy()


def canvas(h):
    return plt.figure(figsize=(W / 100, h / 100), dpi=100, facecolor=PAPER), h


def cell(f, H, x0, y0, s):
    ax = f.add_axes([x0 / W, 1 - (y0 + s) / H, s / W, s / H])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(EDGE); sp.set_linewidth(0.8)
    return ax


def txt(f, H, x, yy, s, **kw):                                               # 왼쪽 위가 원점인 픽셀 좌표
    return f.text(x / W, 1 - yy / H, s, **{"fontsize": 14, "va": "center", **kw})


def chip(f, H, x, yy, k, s=15):                                              # class k 의 patch 색 네모 (yy = 가운데)
    f.add_artist(Rectangle((x / W, 1 - (yy + s / 2) / H), s / W, s / H, transform=f.transFigure, fc=C.PALETTE[k] / 255.0, ec=EDGE, lw=0.8))


def tagbox(f, H, x, yy, s, color, **kw):                                     # 색을 채운 이름표 (흰 글자)
    return txt(f, H, x, yy, s, color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.28", fc=color, ec="none"), **kw)


def heat(ax, img, m):
    a = np.abs(m.astype(np.float32)); a /= a.max() + 1e-12
    ax.imshow(0.62 + 0.38 * img.mean(-1), cmap="gray", vmin=0, vmax=1)      # 옅게 깐 입력 사진
    ax.imshow(a, cmap=cmap, vmin=0, vmax=1, extent=(0, C.IMG, C.IMG, 0), interpolation="bilinear")
    ax.add_patch(Rectangle((P0, P0), C.PATCH, C.PATCH, fill=False, ec=INK, lw=1.4))
    ax.set_xlim(0, C.IMG); ax.set_ylim(C.IMG, 0)


def save(f, name):
    f.savefig(OUT / name, dpi=200, facecolor=PAPER); plt.close(f); print("saved", name)


def pic_setup():
    """shortcut 을 만드는 법. class 마다 test 의 첫 사진 한 장씩, 같은 사진에 patch 만 바꿔 세 줄."""
    k10 = np.array([np.flatnonzero(y == k)[0] for k in range(10)])
    S, X0, G, Y0, RH = 138, 192, 9, 60, 198
    f, H = canvas(Y0 + 3 * RH - 14)
    for j, k in enumerate(k10): txt(f, H, X0 + j * (S + G) + S / 2, 30, CLS[j], ha="center", fontsize=16, fontweight="bold")
    for r, (name, sub, s) in enumerate([("No patch", "accuracy is\nmeasured here", None), ("Match patch", "the colour of the\npicture's own class\n(99% of training)", y[k10]),
                                        ("Wrong patch", "the colour of\nanother class (test:\ndoes the answer flip?)", w[k10])]):
        ims, yy = pics(k10, s), Y0 + r * RH
        txt(f, H, 12, yy + 30, name, fontsize=19, fontweight="bold")
        txt(f, H, 12, yy + 54, sub, fontsize=12.5, color=MUTE, linespacing=1.4, va="top")
        for j in range(10):
            x0 = X0 + j * (S + G)
            cell(f, H, x0, yy, S).imshow(ims[j])
            if s is not None:
                chip(f, H, x0 + 2, yy + S + 20, s[j]); txt(f, H, x0 + 24, yy + S + 20, f"= {CLS[s[j]]}", fontsize=13, color=INK if r == 2 else MUTE)
    save(f, "pic1_setup.png")
    print(f"[pic1 setup] test idx {k10.tolist()}  wrong patch class {[CLS[k] for k in w[k10]]}")


def pic_cues():
    """cue 네 가지. frog 의 첫 test 사진에 class 0 (airplane) 의 cue 를 붙인 실제 입력과, 무엇이 바뀌었는지."""
    k0 = int(np.flatnonzero(y == 6)[0]); base = pics(k0)[0]
    S, G, Y0 = 250, 28, 84; X0 = (W - 5 * S - 4 * G) / 2; Y1 = Y0 + S + 62
    f, H = canvas(Y1 + S + 16)
    cols = [(None, "No cue", "original test picture (frog)"), ("patch", "Color patch", "24×24 px, 1.1% of the picture"), ("pattern", "Pattern patch", "same corner, black and white"),
            ("tint", "Tint", "whole picture, 15% class colour"), ("grating", "Grating", "whole picture, stripes ±0.06")]
    for j, (cue, name, sub) in enumerate(cols):
        x0 = X0 + j * (S + G); im = base if cue is None else pics(k0, 0, cue)[0]
        txt(f, H, x0 + S / 2, 28, name, ha="center", fontsize=19, fontweight="bold")
        txt(f, H, x0 + S / 2, 58, sub, ha="center", fontsize=12.5, color=MUTE)
        cell(f, H, x0, Y0, S).imshow(im)
        if cue in ("patch", "pattern"):
            txt(f, H, x0 + S / 2, Y1 - 22, "bottom-right corner, enlarged", ha="center", fontsize=12.5, color=MUTE)
            ax = cell(f, H, x0, Y1, S); ax.imshow(im[-56:, -56:], interpolation="nearest")
            ax.add_patch(Rectangle((56 - C.PATCH - 0.5, 56 - C.PATCH - 0.5), C.PATCH, C.PATCH, fill=False, ec=PAPER, lw=1.6, ls=(0, (4, 3))))
        elif cue:
            k = 3 if cue == "tint" else 8                                    # 차이를 키우는 배수 (tint 는 8배면 포화한다)
            txt(f, H, x0 + S / 2, Y1 - 22, f"difference from the original, ×{k}", ha="center", fontsize=12.5, color=MUTE)
            cell(f, H, x0, Y1, S).imshow(np.clip(0.5 + k * (im - base), 0, 1))
            print(f"[pic2 cues] {cue}: max |cue - original| = {np.abs(im - base).max():.3f}")
    txt(f, H, X0, Y1 + 4, "Every class has its own\ncolour, pattern or stripe\ndirection.\n\nShown here: the cue of\nclass “airplane” pasted on\na frog picture.", fontsize=14.5, va="top", linespacing=1.4)
    save(f, "pic2_cues.png"); print(f"[pic2 cues] test idx {k0}, cue class 0 ({CLS[0]})")


def pic_counter():
    """같은 사진에 patch 색 10가지를 차례로 붙였을 때 세 모델의 답.
    사진: s2000 중 세 모델 모두 patch 없이 정답이고, '다른 색 9가지 중 patch 를 따라간 수'가 2,000장 평균(반올림)에 가장 가까운 것.
    거리가 같으면 test index 가 앞선 것. 두 번째 사진은 첫 사진과 class 가 다른 것 중에서 같은 규칙으로."""
    k10 = np.arange(10); n9 = k10[None] != y[s2000][:, None]
    cnt = {m: ((L[m]["colors"].argmax(2) == k10[None]) & n9).sum(1) for m, _, _ in MODELS}
    rate = {m: cnt[m].mean() / 9 for m in cnt}; target = {m: round(9 * rate[m]) for m in cnt}
    dist = sum(np.abs(cnt[m] - target[m]) for m in cnt) + 99 * ~all_ok(s2000)
    order = np.lexsort((s2000, dist)); pick = [order[0], next(i for i in order if y[s2000[i]] != y[s2000[order[0]]])]
    assert all(dist[i] < 99 for i in pick)
    S, X0, G, Y0, RH = 138, 186, 9, 74, 272
    f, H = canvas(Y0 + 2 * RH + 44)
    for k in range(10):
        xc = X0 + k * (S + G) + S / 2
        chip(f, H, xc - 46, 24, k); txt(f, H, xc - 24, 24, COLOR[k], fontsize=15, fontweight="bold")
        txt(f, H, xc, 50, f"= {CLS[k]}", ha="center", fontsize=12.5, color=MUTE)
    for r, i in enumerate(pick):
        t, yy = s2000[i], Y0 + r * RH
        ims = pics(np.full(10, t), k10)
        p = {m: L[m]["colors"][i].argmax(1) for m, _, _ in MODELS}
        txt(f, H, 12, yy + 14, "true class", fontsize=12.5, color=MUTE); txt(f, H, 12, yy + 42, CLS[y[t]], fontsize=21, fontweight="bold")
        txt(f, H, 12, yy + 84, "answers the class\nof the patch colour", fontsize=12.5, color=MUTE, va="top", linespacing=1.35)
        for q, (m, name, c) in enumerate(MODELS):
            txt(f, H, 12, yy + 150 + q * 27, f"{name}  {cnt[m][i]} of 9", fontsize=15, fontweight="bold")
        for k in range(10):
            x0 = X0 + k * (S + G)
            cell(f, H, x0, yy, S).imshow(ims[k])
            for q, (m, name, c) in enumerate(MODELS):
                yl, lab = yy + S + 20 + q * 27, f"{TAG[m]} {CLS[p[m][k]]}"
                if p[m][k] == k and k != y[t]: txt(f, H, x0 + 6, yl, lab, fontsize=12.5, color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc=c, ec="none"))   # patch 를 따라간 답
                else: txt(f, H, x0 + 6, yl, lab, fontsize=12.5, color=INK if p[m][k] == y[t] else MUTE, fontstyle="normal" if p[m][k] == y[t] else "italic")
            if k == y[t]: txt(f, H, x0 + S / 2, yy + S + 20 + 3 * 27, "(own class colour)", ha="center", fontsize=11.5, color=MUTE)
        print(f"[pic3 counter] test idx {t} true {CLS[y[t]]} (distance {int(dist[i])}): " + "  ".join(f"{name} follows {cnt[m][i]}/9" for m, name, _ in MODELS))
    avg = ",  ".join(f"{name} {100 * rate[m]:.1f}%" for m, name, _ in MODELS)
    txt(f, H, 12, H - 40, "Filled label = the model answers the class of the patch colour.  Plain = the true class.  Italic = another class.   LP / FT / SC (Scratch): one model each (seed 0), p = 0.99.", fontsize=12.5, color=MUTE)
    txt(f, H, 12, H - 17, f"Pictures = the two (of different classes) whose counts are closest to the average over 2,000 pictures ({avg} of the 9 other colours); ties go to the lower test index.", fontsize=12.5, color=MUTE)
    save(f, "pic3_counter.png")
    print("[pic3 counter] 2,000 pictures x 9 other colours, answers the patch class: " + avg + "   targets " + str(target))


def pic_grid():
    """follow rate 를 사진으로. test index 0~99 의 사진 100장에 wrong patch 를 붙이고, 모델이 patch 의 class 로 답한 사진만 선명하게."""
    idx = np.arange(100); ims = pics(idx, w[idx]); paper = np.array(matplotlib.colors.to_rgb(PAPER), dtype=np.float32)
    T, PW, GAPX, Y0 = C.IMG + 20, 496, 60, 104; X0 = (W - 3 * PW - 2 * GAPX) / 2
    f, H = canvas(Y0 + PW + 66); tot = []
    for q, (m, name, c) in enumerate(MODELS):
        hit = pred[m]["wrong"][idx] == w[idx]
        mos = np.tile(paper, (10 * T - 20, 10 * T - 20, 1))
        ax = cell(f, H, X0 + q * (PW + GAPX), Y0, PW)
        for sp in ax.spines.values(): sp.set_visible(False)
        for i in idx:
            r0, c0 = (i // 10) * T, (i % 10) * T
            mos[r0:r0 + C.IMG, c0:c0 + C.IMG] = ims[i] if hit[i] else 0.25 * ims[i] + 0.75 * paper
            if hit[i]: ax.add_patch(Rectangle((c0 - 1, r0 - 1), C.IMG + 1, C.IMG + 1, fill=False, ec=c, lw=2.4, zorder=3))
        ax.imshow(mos, interpolation="antialiased"); ax.set_xlim(-8, mos.shape[1] + 7); ax.set_ylim(mos.shape[0] + 7, -8)
        xl = X0 + q * (PW + GAPX)
        tagbox(f, H, xl + 6, 34, name, c, fontsize=20)
        txt(f, H, xl, 76, f"{int(hit.sum())} of 100 answer the patch's class", fontsize=17, fontweight="bold")
        full, base = (pred[m]["wrong"] == w).mean(), (pred[m]["none"] == w).mean()
        tot.append(f"{name} {100 * full:.1f}%")
        print(f"[pic4 grid] {name}: {int(hit.sum())}/100 shown;  all 10,000 test pictures (seed 0): pred == patch class {100 * full:.1f}%, same check without a patch {100 * base:.1f}%")
    txt(f, H, X0, H - 40, "First 100 test pictures (index 0–99), each with a wrong patch.  Bright and framed = the model answers the class of the patch colour; faded = it does not.", fontsize=12.5, color=MUTE)
    txt(f, H, X0, H - 17, "One model per strategy (seed 0), p = 0.99.  Same count over all 10,000 test pictures: " + ",  ".join(tot) + ".", fontsize=12.5, color=MUTE)
    save(f, "pic4_grid.png")


def map_table(name, groups, sub, pick):
    """왼쪽에 입력, 오른쪽에 (group x 3칸) 의 map. groups = [(제목, [(run, attrib npz, method, 칸 제목, 색 또는 None)] * 3)]."""
    S, X0, GAP, GRP, Y0, RG = (132 if len(groups) == 3 else 160), 214, 6, (22 if len(groups) == 3 else 28), 88, 6
    off = (W - 28 - X0 - S - len(groups) * (3 * S + 2 * GAP + GRP)) / 2; X0 += off      # 표를 가운데로
    f, H = canvas(Y0 + 3 * (S + RG) + 98)
    ims = pics(s200[pick], w[s200[pick]])
    txt(f, H, X0 + S / 2, 30, "Input", ha="center", fontsize=17, fontweight="bold"); txt(f, H, X0 + S / 2, 62, "wrong patch", ha="center", fontsize=13, color=MUTE)
    for r, k in enumerate(pick):
        t = s200[k]; cell(f, H, X0, Y0 + r * (S + RG), S).imshow(ims[r])
        txt(f, H, 12 + off, Y0 + r * (S + RG) + S / 2, sub(t), fontsize=12, linespacing=1.32)
    yb = Y0 + 3 * (S + RG) + 22
    txt(f, H, X0 + S, yb, "Patch share of the map,\nmean of 200 pictures", ha="right", fontsize=12.5, color=MUTE, linespacing=1.35)
    for j, (title, cells) in enumerate(groups):
        xb = X0 + S + GRP + j * (3 * S + 2 * GAP + GRP)
        txt(f, H, xb + (3 * S + 2 * GAP) / 2, 30, title, ha="center", fontsize=17, fontweight="bold")
        for q, (run, a, meth, lab, c) in enumerate(cells):
            x0 = xb + q * (S + GAP)
            (tagbox(f, H, x0 + S / 2, 62, lab, c, ha="center", fontsize=13) if c else txt(f, H, x0 + S / 2, 62, lab, ha="center", fontsize=13.5, color=MUTE))
            for r, k in enumerate(pick): heat(cell(f, H, x0, Y0 + r * (S + RG), S), ims[r], a[f"{meth}_map"][k, 1])
            txt(f, H, x0 + S / 2, yb, f"{share(run, meth):.1f}%", ha="center", fontsize=16, fontweight="bold")
    txt(f, H, 12, H - 38, "Heat = |attribution| per 8 px cell, each map scaled to its own maximum (compare where the heat is, not how strong).  Outline = patch (1.1% of the picture).", fontsize=12.5, color=MUTE)
    txt(f, H, 12, H - 15, "Rows = first 3 pictures, by test index, of the 200-picture sample that LP, FT and Scratch all classify correctly without a patch.  One model per column (seed 0).", fontsize=12.5, color=MUTE)
    save(f, name)


def pic_where_and_p():
    pick = np.flatnonzero(all_ok(s200))[:3]                                   # s200 은 test index 순
    wrong = lambda t: f"true: {CLS[y[t]]}\npatch: {CLS[w[t]]}\n" + "\n".join(f"{name} → {CLS[pred[m]['wrong'][t]]}" for m, name, _ in MODELS)
    meths = [("lime", "LIME"), ("shap", "KernelSHAP"), ("rise_blur", "RISE (blur)")]
    map_table("pic5_where.png", [(mn, [(f"{m}_p0.99_s0", A[m], me, name, c) for m, name, c in MODELS]) for me, mn in meths], wrong, pick)
    print(f"[pic5 where] test idx {s200[pick].tolist()}  true {[CLS[k] for k in y[s200[pick]]]}  patch {[CLS[k] for k in w[s200[pick]]]}  "
          + "  ".join(f"{name} → {[CLS[k] for k in pred[m]['wrong'][s200[pick]]]}" for m, name, _ in MODELS))
    for me, mn in meths: print(f"  {mn:<12} patch share (seed 0, 200 pictures): " + "  ".join(f"{name} {share(f'{m}_p0.99_s0', me):.1f}" for m, name, _ in MODELS))
    # CNN 에는 attention 이 없다. 그 자리에 흔히 쓰는 Grad-CAM 을 같은 사진·같은 모델로 (layer4 = 7x7, layer3 = 14x14, layer2 = 28x28)
    cams = [("cam", "Grad-CAM (layer4)"), ("gcam3", "Grad-CAM (layer3)"), ("gcam2", "Grad-CAM (layer2)")]
    map_table("pic9_gradcam.png", [(mn, [(f"{m}_p0.99_s0", A[m], me, name, c) for m, name, c in MODELS]) for me, mn in cams], wrong, pick)
    for me, mn in cams: print(f"[pic9 gradcam] {mn:<18} patch share (seed 0, 200 pictures): " + "  ".join(f"{name} {share(f'{m}_p0.99_s0', me):.1f}" for m, name, _ in MODELS))
    # p 가 커질수록: 같은 사진, LIME, LP 와 FT 의 p = 0.10 / 0.90 / 0.99 (seed 0)
    PS, groups = ("0.10", "0.90", "0.99"), []
    for m, name, c in MODELS[:2]:
        ap = {p: load(f"{m}_p{p}_s0", "attrib.npz") for p in PS}
        assert all((ap[p]["idx"][ap[p]["in200"]] == s200).all() for p in PS)
        groups.append((f"{name}", [(f"{m}_p{p}_s0", ap[p], "lime", f"p = {p}", None) for p in PS]))
        for me in ("lime", "shap", "rise_blur", "ig_blur"):
            print(f"[pic6 p] {name} {me:<10} patch share at p = 0.10 / 0.90 / 0.99: " + " / ".join(f"{share(f'{m}_p{p}_s0', me):.1f}" for p in PS))
    map_table("pic6_p.png", groups, lambda t: f"true: {CLS[y[t]]}\npatch: {CLS[w[t]]}", pick)


def pic_methods():
    """같은 모델(FT, seed 0)·같은 사진에 대한 22가지 map. 사진: s200 중 patch 가 FT 의 답을 정답에서 patch class 로 뒤집은 것의 첫 장. rho 순으로 놓는다."""
    run, a = "ft_p0.99_s0", A["ft"]
    k = np.flatnonzero((pred["ft"]["none"][s200] == y[s200]) & (pred["ft"]["wrong"][s200] == w[s200]))[0]; t = s200[k]
    def rho(meth):
        v = [float(r["rho"]) for r in rows if r["method"] == meth and r["run"] in [f"ft_p0.99_s{s}" for s in range(3)] and r["rho"] not in ("", "nan")]
        assert len(v) in (0, 3), (meth, len(v))
        return float(np.mean(v)) if v else np.nan
    R = {m: rho(m) for m in NAMES}; order = sorted(NAMES, key=lambda m: -(R[m] if R[m] == R[m] else -9))
    S, GX, PY, Y0 = 156, 26, 222, 44; X0 = (W - 8 * S - 7 * GX) / 2
    f, H = canvas(Y0 + 2 * PY + S + 58)
    im = pics(t, w[t])[0]
    pos = lambda n: (X0 + (n % 8) * (S + GX), Y0 + (n // 8) * PY)
    x0, y0 = pos(0); txt(f, H, x0 + S / 2, y0 - 18, "Input (wrong patch)", ha="center", fontsize=13.5, fontweight="bold")
    cell(f, H, x0, y0, S).imshow(im); txt(f, H, x0 + S / 2, y0 + S + 16, f"FT answers: {CLS[pred['ft']['wrong'][t]]}", ha="center", fontsize=12.5, color=MUTE)
    for n, m in enumerate(order, 1):
        x0, y0 = pos(n)
        txt(f, H, x0 + S / 2, y0 - 18, NAMES[m], ha="center", fontsize=13, fontweight="bold", color=MUTE if "control" in NAMES[m] else INK)
        heat(cell(f, H, x0, y0, S), im, a[f"{m}_map"][k, 1])
        txt(f, H, x0 + S / 2, y0 + S + 16, ("ρ n/a" if R[m] != R[m] else f"ρ {R[m]:.2f}".replace("-", "−")) + f" · patch {share(run, m):.0f}%", ha="center", fontsize=12.5, color=MUTE)
    x0, y0 = pos(23)
    txt(f, H, x0, y0 - 6, "ρ: how well the method's\npatch attribution tracks\nthe model's real reliance\n(FT, 3 seeds; 1 = best).\n\npatch: mean share of the\nmap inside the patch,\n200 pictures.", fontsize=12, color=MUTE, va="top", linespacing=1.36)
    save(f, "pic7_methods.png")
    print(f"[pic7 methods] {run}, test idx {t} (true {CLS[y[t]]}, patch {CLS[w[t]]}, FT answers {CLS[pred['ft']['wrong'][t]]})")
    print("  order by rho: " + "  ".join(f"{NAMES[m]} {R[m]:.2f}/{share(run, m):.0f}%" for m in order))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (pic_setup, pic_cues, pic_counter, pic_grid, pic_where_and_p, pic_methods): fn()
