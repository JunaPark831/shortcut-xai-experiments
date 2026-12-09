"""Frozen DeiT-S 의 CLS attention map (LP 모델이 쓰는 backbone = timm 의 공개 pretrained weight 그대로).

  uv run --with torch --with torchvision --with timm --with numpy --with matplotlib python -I make_attn.py \
      <code 폴더> <B runs 폴더> <B results 폴더> <출력 폴더>          (make_pics.py 와 같은 인자. 그 도우미를 그대로 쓴다)

왜 LP 만인가 : 받은 자료에는 결과(npz)만 있고 학습된 모델 가중치가 없다. FT 는 backbone 이 바뀌므로 그 가중치 없이는 attention 을 그릴 수 없다.
               LP 는 backbone 을 freeze 했으므로 공개 pretrained DeiT-S 가 곧 그 backbone 이다. 아래에서 저장된 LP feature 와 대조해 확인한다.
attention    : block 마다 softmax 뒤의 attention (head 평균). last = 마지막 block 에서 CLS 가 각 16px token 에 준 attention.
               rollout = 0.5 A + 0.5 I 를 행 정규화해 12개 block 을 곱한 것의 CLS 행 (Abnar & Zuidema 2020). 둘 다 token 196개의 합이 1 이 되게 나눈다.
patch token  : patch 는 픽셀 200~223 이므로 token 격자(14x14)의 오른쪽 아래 2x2 = 4개 (전체의 2.0%).
"""
import pathlib, sys

import numpy as np
import timm
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))             # -I 로 실행하면 스크립트 폴더가 경로에 없다
import make_pics as P

C, xp, s200, y, w, CLS, W = P.C, P.xp, P.s200, P.y, P.w, P.CLS, P.W
RUN = "deit_s-lp_p0.99_s0"
Lg = P.load(RUN, "test_logits.npz")
assert (Lg["idx_s200"] == s200).all() and (Lg["y"] == y).all() and (Lg["w"] == w).all()

body = timm.create_model(xp.ARCH["deit_s"], pretrained=True, num_classes=0).eval()
mean, std = (torch.tensor(body.pretrained_cfg[k]).view(1, 3, 1, 1) for k in ("mean", "std"))
att = []
for b in body.blocks:
    b.attn.fused_attn = False                                              # softmax 뒤의 attention 을 꺼내려면 fused 경로를 꺼야 한다
    b.attn.attn_drop.register_forward_hook(lambda mod, inp, out: att.append(inp[0]))


@torch.no_grad()
def attend(x):
    """x: (B,3,224,224) [0,1] -> feature (B,384), last-layer CLS attention (B,14,14), rollout (B,14,14), block 마다 patch token 4개의 몫 (B,12)."""
    att.clear(); f = body((x - mean) / std)
    A = [a.mean(1) for a in att]; assert len(A) == 12 and A[0].shape[1:] == (197, 197)
    eye = torch.eye(197); R = eye.expand(len(x), -1, -1)
    for a in A:
        a = 0.5 * a + 0.5 * eye; R = (a / a.sum(-1, keepdim=True)) @ R
    grid = lambda v: (v / v.sum(1, keepdim=True)).reshape(-1, 14, 14).numpy()
    by_block = np.stack([grid(a[:, 0, 1:])[:, 12:, 12:].sum((1, 2)) for a in A], 1)   # block 마다 CLS attention 중 patch token 4개의 몫
    return f.numpy(), grid(A[-1][:, 0, 1:]), grid(R[:, 0, 1:]), by_block


def batched(x):
    out = [attend(x[i:i + 50]) for i in range(0, len(x), 50)]
    return [np.concatenate(o) for o in zip(*out)]


x0 = C.upsample(torch.from_numpy(P.x_te[s200]).float() / 255.0)
res = {"none": batched(x0), "wrong": batched(xp.apply_cue(x0, torch.from_numpy(w[s200]), "patch"))}
# 확인: 이 backbone 의 feature 가 팀원이 저장한 LP 모델의 feature 와 같은가 (같으면 같은 backbone, 같은 전처리)
pos = np.searchsorted(Lg["idx_s1000"], s200); assert (Lg["idx_s1000"][pos] == s200).all()
for k in res:
    a, b = res[k][0], Lg[f"feat_{k}"][pos].astype(np.float32)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"[attn] feature check vs stored LP features ({k}): min cosine {cos.min():.5f}, max |diff| {np.abs(a - b).max():.4f}")
    assert cos.min() > 0.999, cos.min()
tok = np.zeros((14, 14), bool); tok[12:, 12:] = True
mass = {(k, j): 100 * res[k][j][:, tok].sum(1) for k in res for j in (1, 2)}
for j, name in ((1, "last layer"), (2, "rollout")):
    print(f"[attn] CLS attention on the 4 patch tokens ({name}), mean of 200: no patch {mass['none', j].mean():.1f}%  ->  wrong patch {mass['wrong', j].mean():.1f}%"
          f"   (rises in {int((mass['wrong', j] > mass['none', j]).sum())}/200 pictures)")
assert all(np.allclose(100 * res[k][3][:, -1], mass[k, 1], atol=1e-3) for k in res)       # 마지막 block 의 값은 위의 last 와 같아야 한다
pred = {k: Lg[k].argmax(1) for k in ("none", "wrong")}
print(f"[attn] {RUN} on these 200: answers the patch class {100 * (pred['wrong'][s200] == w[s200]).mean():.1f}%, accuracy without a patch {100 * (pred['none'][s200] == y[s200]).mean():.1f}%")

pick = np.flatnonzero(P.all_ok(s200))[:3]                                   # pic5·pic6 과 같은 사진 3장
S, GAP, GRP, Y0, RG = 170, 6, 44, 88, 6
X0 = 214 + (W - 28 - 214 - 2 * (3 * S + 2 * GAP) - GRP) / 2
f, H = P.canvas(Y0 + 3 * (S + RG) + 98)
ims = {"none": P.pics(s200[pick]), "wrong": P.pics(s200[pick], w[s200[pick]])}
for r, k in enumerate(pick):
    t = s200[k]
    P.txt(f, H, X0 - 202, Y0 + r * (S + RG) + S / 2, f"true: {CLS[y[t]]}\npatch: {CLS[w[t]]}\nDeiT LP → {CLS[pred['wrong'][t]]}", fontsize=12, linespacing=1.4)
yb = Y0 + 3 * (S + RG) + 22
P.txt(f, H, X0 + S, yb, "CLS attention on the patch's\n4 tokens, mean of 200 pictures", ha="right", fontsize=12.5, color=P.MUTE, linespacing=1.35)
for g, (k, title) in enumerate((("none", "No patch"), ("wrong", "Wrong patch"))):
    xb = X0 + g * (3 * S + 2 * GAP + GRP)
    P.txt(f, H, xb + (3 * S + 2 * GAP) / 2, 30, title, ha="center", fontsize=17, fontweight="bold")
    for q, lab in enumerate(("input", "CLS attention, last layer", "attention rollout")):
        x0c = xb + q * (S + GAP)
        P.txt(f, H, x0c + S / 2, 62, lab, ha="center", fontsize=13, color=P.MUTE)
        for r, kk in enumerate(pick):
            ax = P.cell(f, H, x0c, Y0 + r * (S + RG), S)
            ax.imshow(ims[k][r]) if q == 0 else P.heat(ax, ims[k][r], res[k][q][kk])
        if q: P.txt(f, H, x0c + S / 2, yb, f"{mass[k, q].mean():.1f}%", ha="center", fontsize=16, fontweight="bold")
P.txt(f, H, 12, H - 38, "Frozen DeiT-S/16 (ImageNet pretrained) = the backbone of the LP model; its features match the stored LP features.  Heat = attention from the CLS token to each 16 px token, heads averaged.",
      fontsize=12.5, color=P.MUTE)
P.txt(f, H, 12, H - 15, "Each map scaled to its own maximum.  Rollout = attention multiplied through all 12 blocks (Abnar & Zuidema 2020).  Outline = patch (4 of 196 tokens, 2.0%).  Rows = same 3 pictures as the attribution maps.",
      fontsize=12.5, color=P.MUTE)
P.save(f, "pic8_attention.png")
print(f"[attn] shown test idx {s200[pick].tolist()}: " + "  ".join(f"last {mass['none', 1][k]:.1f}->{mass['wrong', 1][k]:.1f}, rollout {mass['none', 2][k]:.1f}->{mass['wrong', 2][k]:.1f}" for k in pick))


# ---------------------------------------------------------------- attention score 그래프
# ViT 에는 time step 이 없다. 여기서 step 은 (왼쪽) 깊이 방향의 block 12개, (오른쪽) token 위치 196개 (왼쪽 위에서 오른쪽 아래로).
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 16, "axes.labelcolor": P.INK, "axes.edgecolor": P.EDGE, "xtick.color": P.INK, "ytick.color": P.MUTE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.facecolor": P.PAPER, "figure.facecolor": P.PAPER, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#DDE1E8", "grid.linewidth": 1, "axes.axisbelow": True,
                     "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})
BLUE, GREEN = "#1D5FD0", "#2E8F5B"                                           # 파랑 = LP 의 색. 조건 둘은 색 + 선 모양(실선/점선) + 이름표로 구분한다 (validate_palette 통과)
STY = {"none": ("No patch", GREEN, (0, (5, 3)), P.PAPER), "wrong": ("Wrong patch", BLUE, "-", BLUE)}
f, (a1, a2) = plt.subplots(1, 2, figsize=(W / 100, 5.5), dpi=100, constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.3]})
blocks, posn, pidx = np.arange(1, 13), np.arange(1, 197), np.flatnonzero(tok.ravel())
for k, (lab, c, ls, mfc) in STY.items():
    v = 100 * res[k][3]; m = v.mean(0); lo, hi = np.percentile(v, [25, 75], axis=0)
    a1.fill_between(blocks, lo, hi, color=c, alpha=0.14, lw=0)
    a1.plot(blocks, m, color=c, ls=ls, lw=2.4, marker="o", ms=8, mfc=mfc, mec=c, mew=2)
    a1.annotate(f"{lab}  {m[-1]:.1f}%", (12, m[-1]), (12, 0), textcoords="offset points", va="center", fontsize=15, fontweight="bold")
    print(f"[attn score] {lab:<12} by block 1..12: " + " ".join(f"{x:.1f}" for x in m) + f"   (block 12 middle 50%: {lo[-1]:.1f}..{hi[-1]:.1f})")
    prof = 100 * res[k][1].reshape(len(s200), 196).mean(0)
    a2.plot(posn, prof, color=c, ls=ls, lw=2, label=lab)
    if k == "wrong":
        a2.scatter(posn[pidx], prof[pidx], s=70, color=c, edgecolor=P.PAPER, linewidth=1.5, zorder=3)
        a2.annotate("the patch's 4 tokens\n(positions 181, 182, 195, 196)", (posn[pidx[3]], prof[pidx[3]]), (-34, -4), textcoords="offset points", ha="right", va="center", fontsize=14,
                    arrowprops=dict(arrowstyle="-", color=P.MUTE, lw=1.2, shrinkB=8))
    print(f"[attn score] {lab:<12} last block, per token: patch tokens {[round(float(x), 2) for x in prof[pidx]]}  largest other token {np.delete(prof, pidx).max():.2f}  (uniform {100 / 196:.2f})")
    profs = dict(globals().get("profs", {}), **{k: prof})
dp = profs["wrong"] - profs["none"]
print(f"[attn score] last block, wrong - none per token: patch tokens {[round(float(x), 2) for x in dp[pidx]]} (sum {dp[pidx].sum():+.1f})   other 192 tokens: largest |change| {np.abs(np.delete(dp, pidx)).max():.2f}, sum {np.delete(dp, pidx).sum():+.1f}")
a1.axhline(100 * 4 / 196, color=P.EDGE, lw=1.2, ls=(0, (2, 3)))
a1.annotate("even spread 2.0%", (16.3, 100 * 4 / 196), (0, -7), textcoords="offset points", ha="right", va="top", fontsize=13, color=P.MUTE)
a1.set_xticks(blocks); a1.set_xlim(0.5, 16.4); a1.set_ylim(0, None)
a1.set_xlabel("Block (step through the network's depth)"); a1.set_ylabel("Attention score on the patch (%)")
a1.set_title("Attention on the patch, block by block")
a2.axhline(100 / 196, color=P.EDGE, lw=1.2, ls=(0, (2, 3)))
a2.set_xticks([1, 29, 57, 85, 113, 141, 169, 196]); a2.set_xlim(-2, 199); a2.set_ylim(0, None)
a2.set_xlabel("Token position (16 px tokens, left to right, top to bottom)"); a2.set_ylabel("Mean attention score (%)")
a2.set_title("Attention at each token position, last block"); a2.legend(loc="upper left", fontsize=14, handlelength=2.4)
f.supxlabel("Frozen DeiT-S/16 = the LP backbone.  Score = share of the CLS token's attention (heads averaged).  Lines = mean of 200 pictures, band = middle 50%.  Dotted = even spread.\n"
            "A ViT has no time steps: the steps here are its 12 blocks (left) and its 196 token positions (right).", fontsize=12.5, color=P.MUTE, x=0.008, ha="left", linespacing=1.5)
f.savefig(P.OUT / "pic10_attn_score.png", dpi=200, facecolor=P.PAPER); plt.close(f); print("saved pic10_attn_score.png")
