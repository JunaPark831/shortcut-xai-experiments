"""수정 전후의 attribution map을 실제로 그린다 (pattern patch: FT seed 0, 그리고 같은 모델의 head만 balanced data로 다시 맞춘 것).

  uv run --with torch --with torchvision --with timm --with numpy --with matplotlib python -I make_maps.py \
      <code 폴더> <A runs 폴더(npz를 푼 곳)> <A results 폴더> <출력 폴더>

map       : attrib.npz 의 <method>_map (200, 2[Match, Wrong], 28, 28). margin = logit(cue class) - logit(true class)
            에 대한 부호 지도를 8px 칸마다 더한 것. 여기서는 Wrong 입력의 |값|을 지도마다 자기 최댓값으로 나눠 그린다.
사진 규칙 : s200 중 patch가 FT의 예측을 뒤집은 사진(patch 없으면 정답, wrong patch를 붙이면 patch class)을
            test index 순으로 앞에서 3장. head refit 뒤의 결과는 고르는 데 쓰지 않는다.
patch share: attrib.csv 의 share (200장 평균). 그림 속 숫자는 전부 여기서 읽는다."""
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

BEFORE, AFTER = "ft-pattern_p0.99_s0", "dfr-ft-pattern-n400-r0.10_p0.99_s0"
METHODS = [("rise_blur", "RISE (blur)"), ("shap", "KernelSHAP"), ("lime", "LIME"), ("ig_blur", "IG (blur)"), ("gbp", "Guided Backprop")]
CLS = "airplane automobile bird cat deer dog frog horse ship truck".split()
INK, MUTE, EDGE, PAPER, HEAT = "#14213D", "#5B6472", "#9AA3B2", "#FAFAF7", (0.77, 0.09, 0.16)
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "text.color": INK})

load = lambda run, fn: np.load(RUNS / run / fn, allow_pickle=False)
ab, aa, lb, la = load(BEFORE, "attrib.npz"), load(AFTER, "attrib.npz"), load(BEFORE, "test_logits.npz"), load(AFTER, "test_logits.npz")
ids = ab["idx"][ab["in200"]]                               # map 줄 순서 = s200 의 test index 순
x_te, y_te = C.load_cifar10()[2:]
y, w = lb["y"], lb["w"]
assert (ids == aa["idx"][aa["in200"]]).all() and (ids == lb["idx_s200"]).all()
assert (y == y_te).all() and (w == C.coupled_draws(y_te, C.TEST_SEED, 3)[1]).all() and (w == la["w"]).all()
pb, pa = lb["wrong"].argmax(1)[ids], la["wrong"].argmax(1)[ids]
follow = np.flatnonzero((pb == w[ids]) & (lb["none"].argmax(1)[ids] == y[ids]))   # patch가 FT의 예측을 정답에서 patch class로 뒤집은 사진
pick = follow[:3]
imgs = xp.apply_cue(C.upsample(torch.from_numpy(x_te[ids[pick]]).float() / 255.0), torch.from_numpy(w[ids[pick]]), "pattern").permute(0, 2, 3, 1).numpy()
rows = list(csv.DictReader(open(RES / "attrib.csv", encoding="utf-8")))
share = lambda run, m: 100 * float(next(r["share"] for r in rows if r["run"] == run and r["method"] == m))

W, H, S, X0, Y0, GAP, GRP, RG = 1664, 540, 117, 206, 88, 6, 18, 6
f = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=PAPER)
cmap = LinearSegmentedColormap.from_list("heat", [HEAT + (0.0,), HEAT + (1.0,)])
p0 = C.IMG - C.PATCH


def cell(x0, r):
    ax = f.add_axes([x0 / W, 1 - (Y0 + r * (S + RG) + S) / H, S / W, S / H])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(EDGE); s.set_linewidth(0.8)
    return ax


def heat(ax, img, m):
    a = np.abs(m.astype(np.float32)); a /= a.max() + 1e-12
    ax.imshow(0.62 + 0.38 * img.mean(-1), cmap="gray", vmin=0, vmax=1)      # 옅게 깐 입력 사진
    ax.imshow(a, cmap=cmap, vmin=0, vmax=1, extent=(0, C.IMG, C.IMG, 0), interpolation="bilinear")
    ax.add_patch(Rectangle((p0, p0), C.PATCH, C.PATCH, fill=False, ec=INK, lw=1.4))
    ax.set_xlim(0, C.IMG); ax.set_ylim(C.IMG, 0)
    return a[-3:, -3:].sum() / a.sum()                                        # 이 그림에서 patch 칸(3x3)에 든 몫


f.text((X0 + S / 2) / W, 1 - 40 / H, "Input", ha="center", fontsize=17, fontweight="bold")
f.text((X0 + S / 2) / W, 1 - 70 / H, "wrong patch", ha="center", fontsize=13, color=MUTE)
shown = {}
for j, (m, name) in enumerate(METHODS):
    xb = X0 + S + GRP + j * (2 * S + GAP + GRP); xa = xb + S + GAP; mid = (xb + S + GAP / 2) / W
    f.text(mid, 1 - 40 / H, name, ha="center", fontsize=17, fontweight="bold")
    f.text((xb + S / 2) / W, 1 - 70 / H, "FT as trained", ha="center", fontsize=13, color=MUTE)
    f.text((xa + S / 2) / W, 1 - 70 / H, "after head refit", ha="center", fontsize=13, color=MUTE)
    f.text(mid, 1 - (Y0 + 3 * S + 2 * RG + 30) / H, f"{share(BEFORE, m):.1f}% → {share(AFTER, m):.1f}%", ha="center", fontsize=16, fontweight="bold")
    shown[name] = [(heat(cell(xb, r), imgs[r], ab[f"{m}_map"][k, 1]), heat(cell(xa, r), imgs[r], aa[f"{m}_map"][k, 1])) for r, k in enumerate(pick)]
for r, k in enumerate(pick):
    ax = cell(X0, r); ax.imshow(imgs[r]); i = ids[k]
    f.text(12 / W, 1 - (Y0 + r * (S + RG) + S / 2) / H, f"true: {CLS[y[i]]}\npatch: {CLS[w[i]]}\nFT → {CLS[pb[k]]}, refit → {CLS[pa[k]]}",
           va="center", fontsize=12.5, linespacing=1.5)
f.text((X0 + S) / W, 1 - (Y0 + 3 * S + 2 * RG + 30) / H, "Patch share, mean of 200 images", ha="right", fontsize=13, color=MUTE)
f.text(12 / W, 10 / H, "Heat = |attribution| per 8 px cell, each map scaled to its own maximum.  Outline = patch (1.1% of the image).  "
       f"Rows = first 3, by test index, of the {len(follow)} of 200 images where the patch flips FT's prediction.", fontsize=12, color=MUTE)
f.savefig(OUT / "fig8_verify.png", dpi=200, facecolor=PAPER); print("saved fig8_verify.png")

print(f"\n[fig8 verify] {BEFORE} vs {AFTER}")
print(f"  patch flips FT (true -> patch class): {len(follow)}/200;  of those, refit predicts the true class: {(pa[follow] == y[ids[follow]]).sum()}, still the patch class: {(pa[follow] == w[ids[follow]]).sum()}")
print(f"  shown test idx {ids[pick].tolist()}  true {[CLS[t] for t in y[ids[pick]]]}  patch {[CLS[t] for t in w[ids[pick]]]}  FT {[CLS[t] for t in pb[pick]]}  refit {[CLS[t] for t in pa[pick]]}")
for m, name in METHODS:
    print(f"  {name:<16} patch share (200 imgs, csv) {share(BEFORE, m):5.1f} -> {share(AFTER, m):5.1f}   in the 3 shown maps: " + "  ".join(f"{100 * b:4.0f}->{100 * a:3.0f}" for b, a in shown[name]))

# cue 예시 (make_figs.py 의 fig4가 막대 아래에 넣는다): test 사진 한 장(frog 중 첫 장)에 airplane(class 0)의 cue를 종류별로 붙인 실제 입력.
# grating은 세기 0.06이라 눈에 거의 안 보여서, 원본과의 차이를 8배 키운 것도 함께 저장한다.
k0 = int(np.flatnonzero(y_te == 6)[0])
x0 = C.upsample(torch.from_numpy(x_te[[k0]]).float() / 255.0); s0 = torch.zeros(1, dtype=torch.long)
ex = {c: xp.apply_cue(x0, s0, c)[0].permute(1, 2, 0).numpy() for c in ("patch", "pattern", "tint", "grating")}
base0 = x0[0].permute(1, 2, 0).numpy()
np.savez(OUT / "cue_examples.npz", none=base0, **ex, grating_x8=np.clip(0.5 + 8 * (ex["grating"] - base0), 0, 1))
print("saved cue_examples.npz  test idx", k0, " max |grating - original| =", float(np.abs(ex["grating"] - base0).max()).__round__(3), " max |tint - original| =", float(np.abs(ex["tint"] - base0).max()).__round__(3))
