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
    """x: (B,3,224,224) [0,1] -> feature (B,384), last-layer CLS attention (B,14,14), rollout (B,14,14)."""
    att.clear(); f = body((x - mean) / std)
    A = [a.mean(1) for a in att]; assert len(A) == 12 and A[0].shape[1:] == (197, 197)
    eye = torch.eye(197); R = eye.expand(len(x), -1, -1)
    for a in A:
        a = 0.5 * a + 0.5 * eye; R = (a / a.sum(-1, keepdim=True)) @ R
    grid = lambda v: (v / v.sum(1, keepdim=True)).reshape(-1, 14, 14).numpy()
    return f.numpy(), grid(A[-1][:, 0, 1:]), grid(R[:, 0, 1:])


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
