"""발표 슬라이드용 그래프를 결과 파일에서 직접 그린다. 숫자를 손으로 옮기지 않는다.

uv run --with matplotlib --with numpy python -I make_figs.py <B results 폴더> <발표자료_xai/3_숫자 폴더> <runs_unit_ablate/results.json> <출력 폴더> <A a_share/results 폴더> <B runs 폴더> <runs_lp_remove/results.json> <cifar-10-batches-bin 폴더>

  B results 폴더  : groups.csv, runs.csv, attrib.csv (B 몫, hyukddddu/gpu-b-result 릴리스)
  3_숫자 폴더      : freeze_depth.json (원래 checkpoint의 LP·FT)
  B runs 폴더     : <run>/test_logits.npz 의 feat_colors (사진 200장 x patch 색 10가지의 head 앞 feature, cue direction 그림)
  lp_remove json  : LP에서 네 cue의 direction을 합쳐 뺀 결과 (code/lp_remove.py 가 만든 것)
  A results 폴더  : groups.csv, runs.csv, attrib.csv (A 몫, H-Jae/frozen-features-shortcut 의 a_share/results, 커밋 b68259d)
그림 크기는 슬라이드(1920x1080) 픽셀 기준이고 2배 해상도로 저장한다. 그린 값은 모두 표준출력에 찍는다.
"""
import csv, json, pathlib, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

B, A, U_JSON, OUT, AS, BR, LR, CIFAR = map(pathlib.Path, sys.argv[1:9])
INK, MUTE, GRID, PAPER, EDGE = "#14213D", "#5B6472", "#DDE1E8", "#FAFAF7", "#9AA3B2"
# LP, FT, Scratch, mitigated: dataviz validate_palette.js 통과(light, all pairs). PART는 FT의 밝은 단계.
LP, FT, SC, FIX, PART = "#1D5FD0", "#B94A0C", "#8A3FA0", "#2E8F5B", "#D98A55"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 16,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9AA3B2", "xtick.color": INK, "ytick.color": MUTE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": PAPER, "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 14, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
})

rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
RB, RA = rd(B / "runs.csv"), rd(AS / "runs.csv")
DEPTH = json.load(open(A / "freeze_depth.json", encoding="utf-8"))


def seeds(rows, tag, p, key="follow_excess"):
    """한 설정의 seed별 값(%). seed 3개가 아니면 멈춘다."""
    v = [100 * float(r[key]) for r in rows if r["tag"] == tag and abs(float(r["p"]) - p) < 1e-9 and r[key] != ""]
    assert len(v) == 3, (tag, p, key, len(v))
    return v


def orig(name, key="follow_corrected", part="beh"):
    """원래 checkpoint(팀원 코드)의 LP·FT, p=.99, seed 3개."""
    return [100 * DEPTH[f"{name}_p0.99_s{s}"][part][key] for s in range(3)]


def fig(w, h, **kw):
    return plt.subplots(figsize=(w / 100, h / 100), dpi=100, constrained_layout=True, **kw)


def save(f, name):
    f.savefig(OUT / name, dpi=200)
    plt.close(f)
    print("saved", name)


def bar(ax, x, v, color, width=0.26, horizontal=False, label=True, name=None):
    """평균 막대 + seed 점 + 평균 숫자."""
    m, hi = float(np.mean(v)), max(v)
    jit = np.linspace(-width * 0.22, width * 0.22, len(v))
    if horizontal:
        ax.barh(x, m, height=width, color=color, zorder=2)
        ax.scatter(v, x + jit, s=26, color=INK, edgecolor="white", linewidth=1, zorder=3)
        if label: ax.annotate(f"{m:.1f}", (hi, x), (8, 0), textcoords="offset points", va="center", fontsize=16, fontweight="bold")
    else:
        ax.bar(x, m, width=width, color=color, zorder=2)
        ax.scatter(x + jit, v, s=26, color=INK, edgecolor="white", linewidth=1, zorder=3)
        if label: ax.annotate(f"{m:.1f}", (x, hi), (0, 5), textcoords="offset points", ha="center", fontsize=15, fontweight="bold")
        if name: ax.annotate(name, (x, hi), (0, 27), textcoords="offset points", ha="center", fontsize=13, color=MUTE)
    return m


def report(title, d):
    print(f"\n[{title}]")
    for k, v in d.items(): print(f"  {k:<34}{v}")


# ---------------------------------------------------------------- 1. LP vs FT vs Scratch, backbone 4종
def fig_base():
    f, (a, b) = fig(1664, 520, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    out = {}
    strat = [("lp", "LP · frozen backbone", LP), ("ft", "FT · full fine-tuning", FT), ("scratch", "Scratch · no pretraining", SC)]
    ps = [0.1, 0.9, 0.99, 1.0]
    for g, p in enumerate(ps):
        for i, (tag, _, c) in enumerate(strat):
            out[f"{tag} p={p} follow / acc_none"] = f"{bar(a, g + (i - 1) * 0.28, seeds(RB, tag, p), c):.1f} / {np.mean(seeds(RB, tag, p, 'acc_none')):.1f}"
    a.set_xticks(range(4), ["p = 0.10\n(control)", "p = 0.90", "p = 0.99", "p = 1.00"])
    a.set_title("ResNet-18: follow rate by cue–label agreement p")
    a.set_ylabel("Follow rate (%)"); a.set_ylim(0, 105); a.set_yticks(range(0, 101, 20))
    a.legend(handles=[Patch(color=c, label=l) for _, l, c in strat], loc="upper left", fontsize=15)
    arch = [("ResNet-18", ""), ("DeiT-S/16", "deit_s-"), ("DINO ViT-S", "dino_s-"), ("CLIP ViT-B/32", "clip_b32-")]
    for g, (name, pre) in enumerate(arch):
        for i, (s, c) in enumerate((("lp", LP), ("ft", FT))):
            out[f"{name} {s} p=0.99 follow"] = f"{bar(b, g + (i - 0.5) * 0.34, seeds(RB, pre + s, 0.99), c, width=0.32):.1f}"
    b.set_xticks(range(4), [n for n, _ in arch])
    b.set_title("p = 0.99: four pretrained backbones")
    b.legend(handles=[Patch(color=LP, label="LP"), Patch(color=FT, label="FT")], loc="upper right", ncols=2, fontsize=15)
    save(f, "fig1_base.png"); report("fig1 base", out)


# ---------------------------------------------------------------- 2. pretraining x freezing
def fig_2x2():
    f, axes = fig(1060, 580, ncols=2)
    cell = [(0, -0.2, "lp", LP, "LP"), (0, 0.2, "ft", FT, "FT"), (1, -0.2, "rlp", LP, "Random +\nfrozen"), (1, 0.2, "scratch", FT, "Scratch")]
    out = {}
    for ax, key, title in zip(axes, ("follow_excess", "acc_none"), ("Follow rate (%)", "No-patch accuracy (%)")):
        for g, dx, tag, c, name in cell:
            out[f"{tag} {key}"] = f"{bar(ax, g + dx, seeds(RB, tag, 0.99, key), c, width=0.36, name=name):.1f}"
        ax.set_xticks([0, 1], ["ImageNet\npretrained", "Random\ninit"]); ax.set_xlim(-0.6, 1.6)
        ax.set_title(title); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    axes[0].legend(handles=[Patch(color=LP, label="Frozen backbone"), Patch(color=FT, label="Trained backbone")], loc="upper left", fontsize=15)
    save(f, "fig2_2x2.png"); report("fig2 2x2 (p=0.99)", out)


# ---------------------------------------------------------------- 3. unfreeze one block
def fig_depth():
    # 학습한 backbone parameter 수: torchvision resnet18 의 conv1+bn1, layer1..4 (make 전에 torchvision 으로 확인한 값). head 5,130개는 모든 모델이 학습한다.
    NP = {"conv1": 9_536, "layer1": 147_968, "layer2": 525_568, "layer3": 2_099_712, "layer4": 8_393_728}
    pts = [("Head only (LP)", 0, orig("lp"), LP, (16, 0, "left"))] + [
        (b, NP[b], seeds(RA, f"part-{b}", 0.99), PART, o) for b, o in zip(NP, ((0, 22, "center"), (0, 22, "center"), (0, -24, "center"), (0, -24, "center"), (0, -24, "center")))] + [
        ("Full FT", sum(NP.values()), orig("ft"), FT, (6, 22, "center"))]
    f = plt.figure(figsize=(16.64, 4.8), dpi=100, constrained_layout=True)
    gs = f.add_gridspec(1, 2, width_ratios=[1.08, 1])
    ax, a3 = f.add_subplot(gs[0]), f.add_subplot(gs[1], projection="3d", computed_zorder=False)
    out = {}
    ft_mean = float(np.mean(pts[-1][2]) * 1)
    ax.axhline(ft_mean, color=FT, lw=1.5, ls=(0, (4, 4)), zorder=1)
    for name, n, v, c, (dx, dy, ha) in pts:
        m = float(np.mean(v))
        ax.scatter([n] * len(v), v, s=26, color=INK, edgecolor="white", linewidth=1, zorder=4)
        ax.scatter(n, m, s=330, color=c, edgecolor=PAPER, linewidth=2, zorder=3)
        ax.annotate(f"{name}  {m:.1f}", (n, m), (dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=15, fontweight="bold" if c != PART else "normal")
        out[name] = f"{n:>10,} backbone params  follow {m:.1f}"
    ax.set_xscale("symlog", linthresh=3000, linscale=0.55); ax.set_xlim(-1800, 4.5e7); ax.set_ylim(0, 48)
    ax.set_xticks([0, 1e4, 1e5, 1e6, 1e7], ["0\n(head only)", "10K", "100K", "1M", "10M"]); ax.minorticks_off(); ax.grid(axis="x", visible=True)
    ax.set_xlabel("Backbone parameters trained (log scale)"); ax.set_ylabel("Follow rate (%)")
    ax.set_title("Follow rate when only one block (+ head) is trained, p = 0.99")
    ax.annotate("9,536 parameters\n= 0.09% of the backbone", (NP["conv1"], 36.0), (0, -62), textcoords="offset points", ha="center", va="center", fontsize=14, color=MUTE,
                arrowprops=dict(arrowstyle="-", color=MUTE, lw=1.2, shrinkB=12))

    # 오른쪽: 해석을 그린 개념도 (측정한 것이 아니다). 11.2M 차원인 parameter space 를 3차원으로 줄여 그렸다.
    # 바닥(주황) = block 하나를 풀었을 때 움직일 수 있는 subspace, 벽(파랑) = head만 학습할 때의 subspace, 보라 선 = shortcut solution 들.
    # 선은 바닥을 뚫지만 벽과는 평행해서 만나지 않는다: head의 subspace 는 차원이 작아서가 아니라 놓인 방향 때문에 닿지 못한다.
    a3.set_axis_off(); a3.view_init(elev=21, azim=-56); a3.set_proj_type("persp", focal_length=0.5); a3.set_box_aspect((1.5, 1.6, 1.05), zoom=1.95)
    X1, Y0, Y1, Z1 = 1.4, -0.75, 0.85, 1.05
    a3.set_xlim(0, X1); a3.set_ylim(Y0, Y1); a3.set_zlim(-0.42, Z1 + 0.12)
    star, top, wall_end = np.array([0.92, 0.12, 0.0]), np.array([0.92, 0.12, 0.66]), np.array([0.0, -0.42, 0.84])
    a3.plot([star[0]] * 2, [star[1]] * 2, [-0.42, 0], color=SC, lw=6, alpha=0.35, solid_capstyle="round", zorder=1)          # 바닥 아래로 이어지는 부분
    quad = lambda a, b, c, d, col, al, z: a3.add_collection3d(Poly3DCollection([[a, b, c, d]], facecolor=col, alpha=al, edgecolor=col, linewidth=1.8, zorder=z))
    quad((0, Y0, 0), (0, Y1, 0), (0, Y1, Z1), (0, Y0, Z1), LP, 0.20, 2)
    for z in np.linspace(0, Z1, 5)[1:-1]: a3.plot([0, 0], [Y0, Y1], [z, z], color=LP, lw=0.8, alpha=0.45, zorder=3)
    for y in np.linspace(Y0, Y1, 7)[1:-1]: a3.plot([0, 0], [y, y], [0, Z1], color=LP, lw=0.8, alpha=0.45, zorder=3)
    quad((0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (0, Y1, 0), PART, 0.32, 4)
    for x in np.linspace(0, X1, 6)[1:-1]: a3.plot([x, x], [Y0, Y1], [0, 0], color=PART, lw=0.9, alpha=0.7, zorder=5)
    for y in np.linspace(Y0, Y1, 7)[1:-1]: a3.plot([0, X1], [y, y], [0, 0], color=PART, lw=0.9, alpha=0.7, zorder=5)
    a3.plot([star[0]] * 2, [star[1]] * 2, [0, Z1 - 0.06], color=SC, lw=6, solid_capstyle="round", zorder=6)
    for end, c, mk in ((wall_end, LP, "X"), (star, PART, "o"), (top, FT, "o")):
        a3.plot([0, end[0]], [0, end[1]], [0, end[2]], color=c, lw=4.2, zorder=7)
        a3.scatter(*end, s=260, marker=mk, color=c, edgecolor=PAPER, linewidth=2, zorder=8, depthshade=False)
    a3.scatter(0, 0, 0, s=280, color=INK, edgecolor=PAPER, linewidth=2, zorder=9, depthshade=False)
    def lab(p3, text, dx, dy, ha="left", va="center", **kw):                                  # 3차원 점 옆에 화면 기준 offset 으로 글자를 놓는다
        x2, y2, _ = proj3d.proj_transform(*p3, a3.get_proj())
        a3.annotate(text, (x2, y2), (dx, dy), textcoords="offset points", ha=ha, va=va, annotation_clip=False, zorder=12, **{"fontsize": 15, **kw})
    lab((star[0], star[1], Z1 - 0.06), "Shortcut solutions", 0, 10, ha="center", va="bottom", fontweight="bold")
    lab(top, "Full FT\nmoves freely", 18, 6)
    lab(star, "One block + head\nreaches a shortcut solution", 18, -22)
    lab(wall_end, "Head only (LP)\nnever meets them", 20, 16)
    lab((0, 0, 0), "Pretrained\nweights", -14, -30, ha="right", fontsize=14)
    lab((0, 0.52, 0.93), "head's subspace", 0, 0, ha="center", color=MUTE, fontsize=13, fontstyle="italic")
    lab((1.16, -0.50, 0), "one block's subspace", 0, 0, ha="center", color=MUTE, fontsize=13, fontstyle="italic")
    for art in list(a3.collections) + list(a3.lines) + list(a3.texts): art.set_clip_on(False); art.set_in_layout(False)
    a3.set_title("Interpretation (schematic, not measured)")
    save(f, "fig3_depth.png"); report("fig3 depth (p=0.99)", out)


def fig_cues():
    GA, GB = rd(AS / "groups.csv"), rd(B / "groups.csv")
    dh = lambda rows, tag: next(float(r["dh_rel"]) for r in rows if r["tag"] == tag and abs(float(r["p"]) - 0.99) < 1e-9)
    f, (a, b) = fig(1664, 540, ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
    cues = [("Color patch", orig("lp"), orig("ft"), dh(GB, "lp"))] + [
        (n, seeds(RA, f"lp-{t}", 0.99), seeds(RA, f"ft-{t}", 0.99), dh(GA, f"lp-{t}"))
        for n, t in (("Pattern patch", "pattern"), ("Tint (whole image)", "tint"), ("Grating (whole image)", "grating"))]
    out = {}
    for g, (name, lp, ft, s) in enumerate(cues):
        out[name] = f"LP {bar(a, g - 0.17, lp, LP, width=0.32):.1f}  FT {bar(a, g + 0.17, ft, FT, width=0.32):.1f}  shift {s:.3f}"
    a.set_xticks(range(4), [c[0].split(" (")[0] for c in cues[:3]] + ["Grating  (right: difference ×8)"]); a.set_ylim(0, 100); a.set_ylabel("Follow rate (%)")
    # 막대 아래: 그 cue를 붙인 실제 입력 (make_maps.py 가 저장한 cue_examples.npz). grating은 옅어서 차이를 8배 키운 것도 옆에 둔다.
    ex = np.load(OUT / "cue_examples.npz", allow_pickle=False)
    a.tick_params(axis="x", pad=96)
    for g, keys in enumerate((("patch",), ("pattern",), ("tint",), ("grating", "grating_x8"))):
        for j, key in enumerate(keys):
            ia = a.inset_axes([g - 0.26 + (j - (len(keys) - 1) / 2) * 0.56, -0.345, 0.52, 0.30], transform=a.get_xaxis_transform())
            ia.imshow(ex[key], interpolation="bilinear"); ia.set_xticks([]); ia.set_yticks([]); ia.set_aspect("equal")
            for sp in ia.spines.values(): sp.set_visible(True); sp.set_color("#9AA3B2")
    a.set_title("Follow rate by cue type (ResNet-18, p = 0.99)")
    a.legend(handles=[Patch(color=LP, label="LP · frozen backbone"), Patch(color=FT, label="FT · full fine-tuning")], loc="upper left", fontsize=15)
    # 얼린 ResNet-18 backbone 7가지: ImageNet x cue 4종 + random init + SimCLR 2종. 라벨 위치는 (dx, dy, ha) 포인트.
    pts = [(c[3], c[1], c[0].split(" (")[0], True, o) for c, o in zip(cues, ((-12, -12, "right"), (-12, 10, "right"), (10, -18, "left"), (-12, -6, "right")))] + [
        (dh(GB, "rlp"), seeds(RB, "rlp", 0.99), "Random init", False, (0, 18, "center")),
        (dh(GB, "lp-simclr1"), seeds(RB, "lp-simclr1", 0.99), "SimCLR, color jitter", False, (-4, 16, "center")),
        (dh(GB, "lp-simclr0"), seeds(RB, "lp-simclr0", 0.99), "SimCLR, no color jitter", False, (-12, 0, "right"))]
    xs, ys = np.array([p[0] for p in pts]), np.array([np.mean(p[1]) for p in pts])
    rank = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rank(xs), rank(ys))[0, 1])
    for (x, v, name, imnet, (dx, dy, ha)), y in zip(pts, ys):
        b.errorbar(x, y, yerr=[[y - min(v)], [max(v) - y]], color=LP, lw=2, capsize=0, zorder=2)
        b.scatter(x, y, s=150, color=LP if imnet else PAPER, edgecolor=LP, linewidth=2.5, zorder=3)
        b.annotate(name, (x, y), (dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=15)
        out[f"scatter {name}"] = f"shift {x:.3f}  LP follow {y:.1f}"
    b.set_xscale("log"); b.set_xlim(0.003, 1.3); b.set_ylim(0, 100); b.grid(axis="x", visible=True)
    b.set_xticks([0.01, 0.03, 0.1, 0.3, 1.0], ["0.01", "0.03", "0.1", "0.3", "1.0"]); b.minorticks_off()
    b.set_xlabel("Frozen feature shift when only the cue changes, |Δh| / |h| (log)"); b.set_ylabel("LP follow rate (%)")
    b.set_title(f"7 frozen backbones: Spearman ρ = {rho:.2f}")
    b.legend(handles=[Line2D([], [], marker="o", ls="", ms=12, color=LP, label="ImageNet backbone"),
                      Line2D([], [], marker="o", ls="", ms=12, mfc=PAPER, mec=LP, mew=2.5, label="Other init")], loc="upper left", fontsize=15)
    out["Spearman rho (n=7)"] = f"{rho:.3f}"
    save(f, "fig4_cues.png"); report("fig4 cues (p=0.99)", out)


# ---------------------------------------------------------------- 5. unit ablation vs direction removal
PATCH_RGB = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255],
                      [255, 255, 255], [0, 0, 0], [255, 128, 0], [128, 0, 255]]) / 255   # common.PALETTE 와 같은 값 (class k의 patch 색)


def cue_dirs(run):
    """unit_ablate.cue_dirs 와 같은 계산: 같은 사진에 patch 색 10가지를 붙인 feature에서 사진별 평균을 빼고(object 정보 제거)
    남은 움직임의 주성분을 구한다. 돌려주는 것: 방향 (d, d), 고윳값, 움직임 D (2000, d), 평균 |h|."""
    Fc = np.load(BR / run / "test_logits.npz", allow_pickle=False)["feat_colors"].astype(np.float64)
    D = (Fc - Fc.mean(1, keepdims=True)).reshape(-1, Fc.shape[-1])
    w, v = np.linalg.eigh(D.T @ D)
    return v[:, ::-1], w[::-1], D, np.linalg.norm(Fc.reshape(-1, Fc.shape[-1]), axis=1).mean()


def fig_where():
    f, axes = fig(1664, 470, ncols=3, gridspec_kw={"width_ratios": [1, 1, 1.3]})
    out, lim = {}, None
    for ax, run, name in zip(axes[:2], ("ft_p0.99_s0", "lp_p0.99_s0"), ("FT: feature h on cue directions", "LP (frozen): same scale")):
        U, w, D, hn = cue_dirs(run)
        P = D @ U[:, :2] / hn                                   # cue direction 1, 2 위의 좌표 (평균 |h| 단위)
        lim = lim or 1.12 * np.abs(P).max()                      # 두 그림을 FT의 scale로 맞춘다
        col = PATCH_RGB[np.tile(np.arange(10), len(P) // 10)]    # D의 줄 순서 = 사진마다 색 0..9
        ax.scatter(P[:, 0], P[:, 1], s=14, c=col, edgecolor=INK, linewidth=0.25, alpha=0.55, zorder=2)
        cen = P.reshape(-1, 10, 2).mean(0)                       # patch 색별 평균 = 그 색이 feature를 미는 방향
        for k in range(10): ax.plot([0, cen[k, 0]], [0, cen[k, 1]], color=INK, lw=1.2, zorder=3)
        ax.scatter(cen[:, 0], cen[:, 1], s=150, c=PATCH_RGB, edgecolor=INK, linewidth=1.6, zorder=4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.grid(axis="x", visible=True)
        ax.set_xlabel("Cue direction 1"); ax.set_title(name)
        ax.text(0.03, 0.04, f"9 directions = {100 * w[:9].sum() / w.sum():.0f}% of the\ncue-induced movement", transform=ax.transAxes, fontsize=13, color=MUTE, va="bottom")
        out[f"{run} |dh|/|h|, captured by 2 / 9 dirs"] = f"{np.linalg.norm(D, axis=1).mean() / hn:.3f}   {w[:2].sum() / w.sum():.3f} / {w[:9].sum() / w.sum():.3f}"
    axes[0].set_ylabel("Cue direction 2  (units of mean |h|)")
    for s_ in (1, 2):
        _, w, D, hn = cue_dirs(f"ft_p0.99_s{s_}"); out[f"ft_p0.99_s{s_} captured by 9 dirs"] = f"{w[:9].sum() / w.sum():.3f}"

    d = json.load(open(U_JSON, encoding="utf-8"))["ft_p0.99"]
    rows, n = d["rows"], len(d["info"])
    per = len(rows) // n
    runs = [rows[i * per:(i + 1) * per] for i in range(n)]  # results.json은 seed 순서대로 같은 길이로 이어 붙어 있다
    assert all(r[0]["k"] == 0 for r in runs) and len(rows) == per * n
    ks = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
    get = lambda how, k, key: np.array([100 * next(r[key] for r in run if r["how"] == how and r["k"] == k) for run in runs])
    ax = axes[2]
    for how, c, ls in (("random", MUTE, "--"), ("mean", FT, "-")):
        v = np.array([get(how, k, "follow") for k in ks])
        if how == "mean":  # 가는 선 = seed별 값
            for s_ in range(n): ax.plot(range(len(ks)), v[:, s_], color=c, lw=1.2, alpha=0.45, zorder=2)
        ax.plot(range(len(ks)), v.mean(1), ls, color=c, lw=2.5, marker="o", ms=7, mec=PAPER, mew=1.5, zorder=3)
        out[f"follow {how} k=0/8/64/256"] = "  ".join(f"{v[ks.index(k)].mean():.1f}" for k in (0, 8, 64, 256))
    ax.axhline(get("dirs", 9, "follow").mean(), color=FIX, lw=3, zorder=2)
    for key in ("follow", "acc_none"): out[f"{key} 9 directions removed"] = f"{get('dirs', 9, key).mean():.1f}"
    out["acc_none top-k k=0/256"] = f"{get('mean', 0, 'acc_none').mean():.1f} / {get('mean', 256, 'acc_none').mean():.1f}"
    ax.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=14); ax.set_xlabel("Units ablated (of 512)"); ax.set_ylim(-2, 42)
    ax.set_title("FT: follow rate (%) after removal")
    ax.legend(handles=[Line2D([], [], color=FT, lw=2.5, marker="o", label="Top-k shortcut units ablated"), Line2D([], [], color=MUTE, lw=2.5, ls="--", marker="o", label="Random k units ablated"),
                       Line2D([], [], color=FIX, lw=3, label="9 cue directions removed")], loc="lower left", bbox_to_anchor=(0.0, 0.06), fontsize=14)
    out["units for 50% / 90% of wrong-class logit"] = f"{np.mean([i['n50'] for i in d['info']]):.0f} / {np.mean([i['n90'] for i in d['info']]):.0f}"
    save(f, "fig5_where.png"); report("fig5 where (p=0.99; scatter: seed 0, 200 test images x 10 patch colors; removal: 800 test images, 3 seeds)", out)


# ---------------------------------------------------------------- 5b. LP: 네 cue의 direction을 합쳐서 제거
def fig_lpremove():
    rows = json.load(open(LR, encoding="utf-8"))["rows"]
    cues = [("patch", "Color patch"), ("pattern", "Pattern patch"), ("tint", "Tint"), ("grating", "Grating")]
    conds = [("그대로", "LP as trained", LP), ("네 단서 36개", "All four cues' 36 directions removed, head retrained", FIX), ("다른 세 단서 27개", "Control: only the other three cues' 27 directions removed", EDGE)]
    f, axes = fig(1664, 450, ncols=2)
    out = {}
    for ax, key, title in zip(axes, ("follow", "acc_none"), ("LP: follow rate (%)", "LP: no-cue accuracy (%)")):
        for x, (cue, _) in enumerate(cues):
            for dx, (cond, _, c) in zip((-0.28, 0, 0.28), conds):
                v = [100 * r[key] for r in rows if r["cue"] == cue and r["cond"] == cond]
                assert len(v) == 3, (cue, cond)
                out[f"{key} {cue} {cond}"] = f"{bar(ax, x + dx, v, c):.1f}"
        ax.set_xticks(range(len(cues)), [n for _, n in cues]); ax.set_title(title)
    axes[0].set_ylim(0, 88); axes[1].set_ylim(0, 100)
    f.legend(handles=[Patch(color=c, label=lab) for _, lab, c in conds], loc="outside lower center", ncols=3, fontsize=14)
    for cue, _ in cues:
        v = [100 * r["follow"] for r in rows if r["cue"] == cue and r["cond"] == "이 단서 9개"]; out[f"follow {cue} 이 단서 9개 (그림에는 없음)"] = f"{np.mean(v):.1f}"
    save(f, "fig9_lpremove.png"); report("fig9 LP combined removal (p=0.99, 3 seeds, 10,000 test images)", out)


# ---------------------------------------------------------------- 0. model architecture (자료가 아니라 구조도)
CLS = "airplane automobile bird cat deer dog frog horse ship truck".split()


def fig_arch():
    W_, H_ = 1664, 330
    f = plt.figure(figsize=(W_ / 100, H_ / 100), dpi=100)
    ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_); ax.set_ylim(H_, 0); ax.axis("off")
    y0, bh = 74, 104
    # 입력 예시: 실제 CIFAR-10 test 사진(frog 중 첫 장)에 airplane의 patch 색(빨강)을 붙인 것. 한 줄 = label 1바이트 + RGB 3072바이트 (common.load_cifar10 과 같은 형식)
    raw = np.fromfile(CIFAR / "test_batch.bin", dtype=np.uint8).reshape(-1, 3073)
    k = int(np.flatnonzero(raw[:, 0] == 6)[0]); true, cue = 6, 0
    ia = f.add_axes([24 / W_, 1 - (y0 + bh) / H_, bh / W_, bh / H_]); ia.imshow(raw[k, 1:].reshape(3, 32, 32).transpose(1, 2, 0), interpolation="bilinear")
    ps = 32 * 24 / 224                                    # 224x224 에서 24px patch = 32px 사진에서 3.4px
    ia.add_patch(plt.Rectangle((31.5 - ps, 31.5 - ps), ps, ps, fc=PATCH_RGB[cue], ec="white", lw=0.8)); ia.set_xticks([]); ia.set_yticks([])
    for sp in ia.spines.values(): sp.set_visible(True); sp.set_color(EDGE)
    ax.text(24, 16, f"Input: {CLS[true]} image", fontsize=12.5, va="center")
    ax.text(24, 38, f"+ {CLS[cue]}'s patch", fontsize=12.5, va="center")
    # 파라미터 수는 torchvision resnet18 의 값 (conv1+bn1 9,536 / layer1 147,968 / layer2 525,568 / layer3 2,099,712 / layer4 8,393,728 / fc 5,130)
    boxes = [(160, 144, "conv1 + pool", "64 ch · 56×56", "9.5K params"), (332, 144, "layer1", "64 ch · 56×56", "148K"), (504, 144, "layer2", "128 ch · 28×28", "526K"),
             (676, 144, "layer3", "256 ch · 14×14", "2.10M"), (848, 144, "layer4", "512 ch · 7×7", "8.39M"),
             (1024, 160, "avg pool → h", "512-d feature", ""), (1216, 160, "head", "Linear 512 → 10", "5.1K params")]
    arrow = lambda x0, x1: ax.annotate("", (x1 - 3, y0 + bh / 2), (x0 + 3, y0 + bh / 2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=15))
    arrow(24 + bh, boxes[0][0])
    for i, (x, w, a, b_, c) in enumerate(boxes):
        hl = a.startswith("avg")
        ax.add_patch(FancyBboxPatch((x, y0), w, bh, boxstyle="round,pad=0,rounding_size=10", fc="#E3F1E9" if hl else "#EEF1F6", ec=FIX if hl else EDGE, lw=2.2 if hl else 1.2))
        ax.text(x + w / 2, y0 + 30, a, ha="center", va="center", fontsize=15.5, fontweight="bold")
        ax.text(x + w / 2, y0 + 60, b_, ha="center", va="center", fontsize=13)
        ax.text(x + w / 2, y0 + 84, c, ha="center", va="center", fontsize=12.5, color=MUTE)
        if i: arrow(boxes[i - 1][0] + boxes[i - 1][1], x)
    hx0, hx1 = boxes[6][0], boxes[6][0] + boxes[6][1]
    arrow(hx1, hx1 + 34)
    ax.text(hx1 + 40, y0 + 24, "Prediction", fontsize=15.5, fontweight="bold", va="center")
    ax.text(hx1 + 40, y0 + 56, f"{CLS[true]} → ignores the patch", fontsize=12.5, va="center")
    ax.text(hx1 + 40, y0 + 82, f"{CLS[cue]} → follows the patch", fontsize=12.5, va="center", fontweight="bold")
    bx0, bx1 = boxes[0][0], boxes[4][0] + boxes[4][1]
    ax.plot([bx0, bx0, bx1, bx1], [58, 50, 50, 58], color=EDGE, lw=1.4)
    ax.text((bx0 + bx1) / 2, 28, "Backbone: ResNet-18, ImageNet pretrained, 11.2M parameters", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(boxes[5][0] + 80, 30, "cue directions are\nmeasured here (Result 5)", ha="center", va="center", fontsize=12.5, color="#1F6B45", fontweight="bold", linespacing=1.25)
    for r, (name, segs) in enumerate([("LP", [(bx0, bx1, "#D5DAE3", INK, "frozen at the ImageNet weights"), (hx0, hx1, LP, "white", "trained")]),
                                      ("FT", [(bx0, bx1, FT, "white", "trained, starting from the ImageNet weights"), (hx0, hx1, FT, "white", "trained")]),
                                      ("Scratch", [(bx0, bx1, SC, "white", "trained, starting from random weights"), (hx0, hx1, SC, "white", "trained")])]):
        y = 206 + r * 40
        ax.text(bx0 - 16, y + 15, name, ha="right", va="center", fontsize=16, fontweight="bold")
        for x0, x1, fc, tc, lab in segs:
            ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, 30, boxstyle="round,pad=0,rounding_size=6", fc=fc, ec="none"))
            ax.text((x0 + x1) / 2, y + 15, lab, ha="center", va="center", fontsize=13.5, color=tc, fontweight="bold")
    ax.text(hx1 + 40, 206 + 15, "what each training", fontsize=12.5, color=MUTE, va="center"); ax.text(hx1 + 40, 206 + 40, "strategy updates", fontsize=12.5, color=MUTE, va="center")
    save(f, "fig0_arch.png"); report("fig0 arch", {"example test index / true / patch": f"{k} / {CLS[true]} / {CLS[cue]}"})


# ---------------------------------------------------------------- 6. head refit (DFR)
def fig_repair():
    f, axes = fig(1664, 450, ncols=3, gridspec_kw={"width_ratios": [1, 1, 1.4]})
    cond = [("none", "ft", FT), ("10", "dfr-ft-n10-r0.10", FIX), ("50", "dfr-ft-n50-r0.10", FIX), ("400", "dfr-ft-n400-r0.10", FIX), ("400\nbiased", "dfr-ft-n400-r0.99", PART)]
    out = {}
    for ax, key, title in zip(axes, ("follow_excess", "acc_wrong"), ("Color patch, FT: follow rate (%)", "Color patch, FT: wrong-patch acc. (%)")):
        for x, (name, tag, c) in enumerate(cond):
            out[f"{tag} {key}"] = f"{bar(ax, x, seeds(RB, tag, 0.99, key), c, width=0.62):.1f}"
        ax.set_xticks(range(len(cond)), [c[0] for c in cond]); ax.set_xlabel("Images per class for head refit")
        ax.set_title(title)
    axes[0].set_ylim(0, 55); axes[1].set_ylim(0, 105); axes[1].set_yticks(range(0, 101, 20))
    # cue 4종 x (FT, LP): head refit(400 balanced / class) 전후. color patch는 B 몫, 나머지는 A 몫(fixcues).
    c, y, ticks = axes[2], 0.0, []
    for cue, tag, src in (("Color patch", "", RB), ("Pattern patch", "-pattern", RA), ("Tint", "-tint", RA), ("Grating", "-grating", RA)):
        for st, col in (("ft", FT), ("lp", LP)):
            b, a = seeds(src, f"{st}{tag}", 0.99), seeds(src, f"dfr-{st}{tag}-n400-r0.10", 0.99)
            aw = np.mean(seeds(src, f"dfr-{st}{tag}-n400-r0.10", 0.99, "acc_wrong"))
            mb, ma = float(np.mean(b)), float(np.mean(a))
            c.plot([ma, mb], [y, y], color="#9AA3B2", lw=2.5, zorder=1)
            c.scatter(b, [y] * 3, s=18, color=col, alpha=0.5, zorder=2); c.scatter(a, [y] * 3, s=18, color=FIX, alpha=0.5, zorder=2)
            c.scatter(mb, y, s=150, color=col, edgecolor=PAPER, linewidth=2, zorder=3); c.scatter(ma, y, s=150, color=FIX, edgecolor=PAPER, linewidth=2, zorder=4)
            c.text(124, y, f"{mb:.1f} → {abs(round(ma, 1)):.1f}", ha="right", va="center", fontsize=15, fontweight="bold")
            ticks.append((y, f"{cue} · {st.upper()}")); out[f"{cue} {st} before -> after (acc_wrong after)"] = f"{mb:.1f} -> {ma:.1f}  ({aw:.1f})"
            y += 1
        y += 0.45
    c.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); c.invert_yaxis(); c.tick_params(axis="y", colors=INK)
    c.set_xlim(-4, 126); c.set_xticks(range(0, 81, 20)); c.grid(axis="y", visible=False); c.grid(axis="x", visible=True)
    c.set_xlabel("Follow rate (%), before → after"); c.set_title("All four cues: head refit, 400 balanced / class")
    f.legend(handles=[Patch(color=FT, label="FT as trained"), Patch(color=LP, label="LP as trained"), Patch(color=FIX, label="Head refit on balanced data"),
                      Patch(color=PART, label="Head refit on biased data")], loc="outside lower center", ncols=4, fontsize=15)
    save(f, "fig6_repair.png"); report("fig6 repair (p=0.99)", out)


# ---------------------------------------------------------------- 7. attribution methods
NAMES = {"rise_blur": "RISE (blur)", "rise": "RISE (black)", "shap": "KernelSHAP", "lime": "LIME", "occ_blur": "Occlusion (blur) †", "occ_gray": "Occlusion (gray) †",
         "mp": "Meaningful Perturbation", "ig_blur": "IG (blur baseline)", "ig_gray": "IG (gray baseline)", "ig_black": "IG (black baseline)", "eg": "Expected Gradients",
         "cam": "Grad-CAM", "gcam3": "Grad-CAM (layer3)", "gcam2": "Grad-CAM (layer2)", "ggcam": "Guided Grad-CAM", "scorecam": "Score-CAM", "gxi": "Gradient × Input",
         "smooth": "SmoothGrad", "grad": "Gradient", "gbp": "Guided Backprop", "random": "Random map (control)", "edge": "Edge map (control)"}


def fig_attrib():
    rows = rd(B / "attrib.csv")
    cols = [("ResNet\nLP", "lp"), ("ResNet\nFT", "ft"), ("ResNet\nScratch", "scratch"), ("DeiT\nLP", "deit_s-lp"), ("DeiT\nFT", "deit_s-ft")]
    def cell(method, run):
        v = [float(r["rho"]) for r in rows if r["method"] == method and r["run"] in [f"{run}_p0.99_s{s}" for s in range(3)] and r["rho"] not in ("", "nan")]
        assert len(v) in (0, 3), (method, run, len(v))
        return float(np.mean(v)) if v else np.nan
    assert set(NAMES) == {r["method"] for r in rows}
    M = {m: [cell(m, run) for _, run in cols] for m in NAMES}
    order = sorted(NAMES, key=lambda m: -np.nanmean(M[m]))
    cmap = LinearSegmentedColormap.from_list("div", [FT, "#F1F1EC", LP]); cmap.set_bad("#E9EBEF")
    f, axes = fig(1664, 540, ncols=2, gridspec_kw={"wspace": 0.06})
    for ax, part in zip(axes, (order[:11], order[11:])):
        Z = np.array([M[m] for m in part])
        ax.imshow(np.ma.masked_invalid(Z), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for (i, j), z in np.ndenumerate(Z):
            ax.text(j, i, "n/a" if np.isnan(z) else f"{z:.2f}".replace("-", "−"), ha="center", va="center", fontsize=15,
                    color=MUTE if np.isnan(z) else ("white" if abs(z) > 0.6 else INK))
        ax.set_xticks(range(len(cols)), [c[0] for c in cols], fontsize=14); ax.xaxis.tick_top()
        ax.set_yticks(range(len(part)), [NAMES[m] for m in part], fontsize=15)
        for t, m in zip(ax.get_yticklabels(), part): t.set_color(MUTE if "control" in NAMES[m] or "†" in NAMES[m] else INK)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True); ax.set_yticks(np.arange(-0.5, len(part)), minor=True)
        ax.grid(False); ax.grid(which="minor", color=PAPER, linewidth=2); ax.tick_params(which="minor", length=0)
        for s in ax.spines.values(): s.set_visible(False)
    save(f, "fig7_attrib.png")
    report("fig7 attrib: Spearman rho (p=0.99, mean of 3 models) LP / FT / Scratch / DeiT LP / DeiT FT",
           {NAMES[m]: "  ".join("  n/a" if np.isnan(z) else f"{z:5.2f}" for z in M[m]) for m in order})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (fig_arch, fig_base, fig_2x2, fig_depth, fig_cues, fig_where, fig_lpremove, fig_repair, fig_attrib): fn()  # fig8(수정 전후 map)은 make_maps.py
