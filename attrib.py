"""강의 L04~L07의 설명 방법을 '정답 영역이 있는' 우리 설정에서 한꺼번에 잰다 (L07 p.27 attribution with ground truth).
짝 설계(팀원 ig_paired와 같은 정의): 같은 사진에 맞는 색(Match)·틀린 색(Wrong) 패치를 붙이고,
목표 함수는 둘 다 m = logit(틀린 색 클래스) - logit(정답). 실제 변화 dM = m(Wrong) - m(Match).
방법마다 패치 안 기여(부호 합, +합, -합, |합|), 전체 합, 최댓값이 패치 안인지, deletion/insertion을 저장한다."""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import xp
from common import DEV, IMG, PATCH, blur224, now, patch_mask, upsample
from xp import amp, apply_cue

CHUNK = int(os.environ.get("CHUNK", 256))  # 한 번에 모델에 넣는 사진 수. 메모리가 모자라면 CHUNK=96 처럼 줄인다
G = 28               # deletion/insertion과 저장용 격자 (8px 칸, 패치 = 정확히 3x3칸)
DEL_STEPS = [0, 1, 2, 3, 5, 9, 14, 20, 28, 40, 56, 80, 112, 160, 224, 320, 448, 640, 784]
N = dict(ig=64, smooth=32, eg=32, rise=1000, lime=500, shap=250, mp=100)  # 방법별 표본·단계 수


def margin(net, x, y, w):
    o = net(x).float()
    return o.gather(1, w[:, None])[:, 0] - o.gather(1, y[:, None])[:, 0]


@torch.no_grad()
def margin_ng(net, x, y, w):
    """gradient가 필요 없는 대량 forward (bf16)."""
    out = []
    for i in range(0, len(x), CHUNK):
        with amp():
            out.append(margin(net, x[i:i + CHUNK], y[i:i + CHUNK], w[i:i + CHUNK]))
    return torch.cat(out)


def grad_of(net, x, y, w):
    x = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(margin(net, x, y, w).sum(), x)
    return g


# ---------------------------------------------------------------- 칸 (occlusion·LIME·SHAP의 feature)
def _cells():
    """패치가 정확히 한 칸이 되도록 오른쪽 아래에서부터 24px씩 자른 10x10칸 (맨 위·왼쪽 줄만 8px)."""
    edge = torch.tensor([0] + list(range(8, IMG + 1, 24)))
    idx = torch.bucketize(torch.arange(IMG), edge[1:-1], right=True)
    cell = (idx[:, None] * 10 + idx[None, :]).to(DEV)
    return cell, torch.bincount(cell.flatten(), minlength=100).float()


CELL, AREA = None, None


def cells_to_map(v):
    """칸 값 (B,100) -> 픽셀 지도 (B,224,224). 칸 안 픽셀 합이 칸 값이 되게 넓이로 나눈다."""
    return (v / AREA)[:, CELL]


def masked(x, fillv, z):
    """z (n,100) 0/1: 0인 칸을 fillv로 바꾼 사진 n장. x, fillv: (3,H,W)."""
    m = z[:, CELL][:, None]
    return x[None] * m + fillv[None] * (1 - m)


# ---------------------------------------------------------------- gradient 계열 (L04)
def m_grad(net, x, y, w, k):
    return grad_of(net, x, y, w)


def m_gxi(net, x, y, w, k):  # 기준이 평균색인 Gradient x Input
    return grad_of(net, x, y, w) * (x - net.mean)


def m_smooth(net, x, y, w, k, sigma=0.1):
    n = N["smooth"]
    return sum(grad_of(net, (x + sigma * torch.randn_like(x)).clamp(0, 1), y, w) for _ in range(n)) / n


class guided:
    """Guided Backprop: ReLU를 거꾸로 지날 때 음의 gradient를 끊는다 (L04 p.28)."""

    def __init__(self, net):
        self.relus = [m for m in net.modules() if isinstance(m, nn.ReLU)]

    def __enter__(self):
        for m in self.relus:
            m.inplace = False
        self.h = [m.register_full_backward_hook(lambda mod, gi, go: (gi[0].clamp(min=0),)) for m in self.relus]

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def m_gbp(net, x, y, w, k):
    with guided(net):
        return grad_of(net, x, y, w)


def ig(net, x, base, y, w, steps=None):
    """중점 리만 합. 돌려주는 것: 기여 (B,3,H,W)와 completeness 잔차 |합 - (m(x) - m(base))|."""
    steps = steps or N["ig"]
    acc = torch.zeros_like(x)
    alphas = (torch.arange(steps, device=DEV) + 0.5) / steps
    per = max(1, CHUNK // len(x))
    for a0 in range(0, steps, per):
        a = alphas[a0:a0 + per]
        xa = (base[None] + a[:, None, None, None, None] * (x - base)[None]).flatten(0, 1)
        acc += grad_of(net, xa, y.repeat(len(a)), w.repeat(len(a))).view(len(a), *x.shape).sum(0)
    A = (x - base) * acc / steps
    with torch.no_grad():
        res = (A.flatten(1).sum(1) - (margin(net, x, y, w) - margin(net, base, y, w))).abs()
    return A, res


def m_eg(net, x, y, w, k):
    """Expected Gradients: 기준을 학습 분포에서 뽑아 평균 (L04 p.54-57). 기준 = 다른 사진 + 무작위 색 패치."""
    acc, n = torch.zeros_like(x), N["eg"]
    for _ in range(n):
        ref = k["pool"][torch.randint(0, len(k["pool"]), (len(x),), device=DEV)]
        a = torch.rand(len(x), 1, 1, 1, device=DEV)
        acc += (x - ref) * grad_of(net, ref + a * (x - ref), y, w)
    return acc / n


# ---------------------------------------------------------------- CAM 계열 (L05, L07)
def gradcam(net, x, y, w, module):
    """Grad-CAM (L05 p.12-19). 부호를 살리려고 ReLU는 걸지 않는다(양수 부분이 원래의 Grad-CAM)."""
    store = {}
    h = module.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    m = margin(net, x.detach().clone().requires_grad_(True), y, w)
    h.remove()
    a = store["a"]
    (g,) = torch.autograd.grad(m.sum(), a)
    if a.dim() == 3:  # ViT 토큰 (B,T,D): 앞의 cls 토큰을 떼고 격자로
        pre = net.body.num_prefix_tokens
        side = math.isqrt(a.shape[1] - pre)
        a, g = (t[:, pre:].transpose(1, 2).reshape(len(x), -1, side, side) for t in (a, g))
    return (g.mean((2, 3), keepdim=True) * a).sum(1).detach()


def cam_layer(net):
    """마지막 feature map에 해당하는 층. ViT는 cls 토큰으로 읽으므로 마지막 블록의 patch 토큰에는
    gradient가 없다. 그래서 끝에서 둘째 블록의 출력을 쓴다."""
    return net.body.layer4 if hasattr(net.body, "layer4") else net.body.blocks[-2]


def up(a):
    """(B,h,w) -> (B,224,224). 합이 유지되게 넓이 비율로 나눈다."""
    return F.interpolate(a[:, None], size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0] \
        * (a.shape[-1] * a.shape[-2]) / (IMG * IMG)


def m_cam(net, x, y, w, k):  # layer4의 Grad-CAM. GAP+선형 head라 CAM(L05 p.2)과 같은 값이다
    return up(gradcam(net, x, y, w, cam_layer(net)))


def m_gcam3(net, x, y, w, k):
    return up(gradcam(net, x, y, w, net.body.layer3))


def m_gcam2(net, x, y, w, k):
    return up(gradcam(net, x, y, w, net.body.layer2))


def m_ggcam(net, x, y, w, k):  # Guided Grad-CAM = Guided Backprop x Grad-CAM(양수 부분) (L05 p.20)
    c = up(gradcam(net, x, y, w, cam_layer(net)).clamp(min=0))
    return m_gbp(net, x, y, w, k) * (c / (c.flatten(1).max(1)[0][:, None, None] + 1e-12))[:, None]


@torch.no_grad()
def m_scorecam(net, x, y, w, k):
    """Score-CAM (L07 p.2-8): 채널 지도로 입력을 가려 넣은 점수로 채널 가중치를 정한다. gradient를 쓰지 않는다."""
    store = {}
    h = net.body.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    net(x)
    h.remove()
    a, out = store["a"].float(), []
    for b in range(len(x)):
        hm = F.interpolate(a[b][:, None], size=(IMG, IMG), mode="bilinear", align_corners=False)
        lo, hi = hm.flatten(1).min(1)[0][:, None, None, None], hm.flatten(1).max(1)[0][:, None, None, None]
        hm = (hm - lo) / (hi - lo + 1e-12)
        n = len(hm)
        sc = margin_ng(net, x[b][None] * hm, y[b].expand(n), w[b].expand(n))
        out.append((torch.softmax(sc, 0)[:, None, None] * a[b]).sum(0).clamp(min=0))
    return up(torch.stack(out))


# ---------------------------------------------------------------- 가리기 계열 (L06)
@torch.no_grad()
def occlusion(net, x, y, w, fillv):
    """칸 하나를 fillv로 바꿨을 때 margin이 준 만큼이 그 칸의 기여 (L06 p.5)."""
    z = 1 - torch.eye(100, device=DEV)
    out = []
    for b in range(len(x)):
        m = margin_ng(net, torch.cat([x[b][None], masked(x[b], fillv[b], z)]), y[b].expand(101), w[b].expand(101))
        out.append(m[0] - m[1:])
    return cells_to_map(torch.stack(out))


def m_occ_gray(net, x, y, w, k):
    return occlusion(net, x, y, w, torch.full_like(x, 0.5))


def m_occ_blur(net, x, y, w, k):
    return occlusion(net, x, y, w, k["blur"])


@torch.no_grad()
def rise(net, x, y, w, fillv, masks):
    """RISE (L06 p.23-27): 무작위 마스크로 가린 입력의 점수를 마스크로 가중 평균. 점수가 부호를 가지므로
    평균 점수를 빼고 쓴다. fillv=0이면 원문대로 검정으로 가린다(검정은 horse의 패치 색이기도 하다)."""
    out = []
    for b in range(len(x)):
        n = len(masks)
        m = margin_ng(net, x[b][None] * masks + fillv[b][None] * (1 - masks), y[b].expand(n), w[b].expand(n))
        out.append(((m - m.mean())[:, None, None] * masks[:, 0]).mean(0) / 0.5)
    return torch.stack(out)


def rise_masks(n, s=7, gen=None):
    grid = (torch.rand(n, 1, s, s, device=DEV, generator=gen) < 0.5).float()
    cell = math.ceil(IMG / s)
    big = F.interpolate(grid, size=((s + 1) * cell, (s + 1) * cell), mode="bilinear", align_corners=False)
    ox, oy = (torch.randint(0, cell, (n,), device=DEV, generator=gen) for _ in range(2))
    ar = torch.arange(IMG, device=DEV)
    return big[torch.arange(n, device=DEV)[:, None, None], 0, (oy[:, None] + ar)[:, :, None],
               (ox[:, None] + ar)[:, None, :]][:, None]


def m_rise(net, x, y, w, k):
    return rise(net, x, y, w, torch.zeros_like(x), k["masks"])


def m_rise_blur(net, x, y, w, k):
    return rise(net, x, y, w, k["blur"], k["masks"])


@torch.no_grad()
def m_lime(net, x, y, w, k):
    """LIME (L06 p.10-11): 칸을 켜고 끈 표본에 원본과의 가까움으로 가중한 선형 회귀를 맞춘다.
    ponytail: superpixel 대신 10x10 칸. 꺼진 칸은 흐린 사진으로 채운다."""
    out, n = [], N["lime"]
    for b in range(len(x)):
        z = torch.cat([torch.ones(1, 100, device=DEV), (torch.rand(n, 100, device=DEV) < 0.5).float()])
        m = margin_ng(net, masked(x[b], k["blur"][b], z), y[b].expand(n + 1), w[b].expand(n + 1))
        d = 1 - z.mean(1).sqrt()                       # 모두 켠 벡터와의 cosine 거리
        pi = torch.exp(-d ** 2 / 0.25 ** 2)
        zb = torch.cat([z, torch.ones(n + 1, 1, device=DEV)], 1)
        ridge = torch.eye(101, device=DEV)
        ridge[100, 100] = 0  # 절편에는 벌점을 주지 않는다 (절편 = 다 가린 사진의 margin이라 칸 효과보다 훨씬 크다)
        A = zb.T @ (pi[:, None] * zb) + ridge
        out.append(torch.linalg.solve(A, zb.T @ (pi * m))[:100])
    return cells_to_map(torch.stack(out))


@torch.no_grad()
def m_shap(net, x, y, w, k):
    """KernelSHAP (L06 p.12-15): Shapley kernel에 비례해 뽑은 연합(과 그 여집합)에 최소제곱.
    합이 m(전부 켬) - m(전부 끔)이 되도록 마지막 칸을 소거해 푼다. 연합 수 n은 99 이상이어야 한다
    (여집합 쌍은 칸별로 더해지는 모델에서 같은 식이라, 독립인 식은 n개다)."""
    M, out, n = 100, [], N["shap"]
    sizes = torch.arange(1, M, device=DEV).float()
    pk = (M - 1) / (sizes * (M - sizes))
    for b in range(len(x)):
        ks = torch.multinomial(pk, n, replacement=True) + 1
        z = (torch.rand(n, M, device=DEV).argsort(1).argsort(1) < ks[:, None]).float()
        z = torch.cat([z, 1 - z, torch.ones(1, M, device=DEV), torch.zeros(1, M, device=DEV)])
        m = margin_ng(net, masked(x[b], k["blur"][b], z), y[b].expand(len(z)), w[b].expand(len(z)))
        delta, z, m = m[-2] - m[-1], z[:-2], m[:-2] - m[-1]
        X = z[:, :-1] - z[:, -1:]
        phi = torch.linalg.lstsq(X, (m - z[:, -1] * delta)[:, None]).solution[:, 0]
        out.append(torch.cat([phi, (delta - phi.sum())[None]]))
    return cells_to_map(torch.stack(out))


def m_mp(net, x, y, w, k):
    """Meaningful Perturbation (L06 p.19-22): margin을 가장 많이 낮추는 작고 매끈한 마스크를 최적화.
    지운 정도(1 - 마스크)가 기여다."""
    th = torch.full((len(x), 1, G, G), 3.0, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.2)
    for _ in range(N["mp"]):
        mk = torch.sigmoid(th)
        mu = F.interpolate(mk, size=(IMG, IMG), mode="bilinear", align_corners=False)
        tv = (mk[:, :, 1:] - mk[:, :, :-1]).abs().mean() + (mk[:, :, :, 1:] - mk[:, :, :, :-1]).abs().mean()
        loss = margin(net, x * mu + k["blur"] * (1 - mu), y, w).mean() + 10 * (1 - mk).mean() + 2 * tv
        opt.zero_grad()
        loss.backward()
        opt.step()
    mk = 1 - torch.sigmoid(th.detach())
    return F.interpolate(mk, size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0]


# ---------------------------------------------------------------- 모델과 무관한 바닥선 (L04 p.29-32)
def m_edge(net, x, y, w, k):
    g = x.mean(1, keepdim=True)
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEV).view(1, 1, 3, 3)
    return (F.conv2d(g, kx, padding=1) ** 2 + F.conv2d(g, kx.transpose(2, 3), padding=1) ** 2).sqrt()[:, 0]


def m_random(net, x, y, w, k):
    return torch.randn(len(x), IMG, IMG, device=DEV)


CHEAP = dict(grad=m_grad, gxi=m_gxi, gbp=m_gbp, cam=m_cam, gcam3=m_gcam3, gcam2=m_gcam2, ggcam=m_ggcam,
             ig_gray=None, ig_blur=None, ig_black=None, occ_gray=m_occ_gray, occ_blur=m_occ_blur,
             edge=m_edge, random=m_random)
COSTLY = dict(smooth=m_smooth, eg=m_eg, scorecam=m_scorecam, rise=m_rise, rise_blur=m_rise_blur, lime=m_lime,
              shap=m_shap, mp=m_mp)
RESNET_ONLY = {"gbp", "gcam3", "gcam2", "ggcam", "scorecam"}
STATS = ("ps", "pp", "pn", "pa", "ts", "ta", "hit", "hit_abs", "prec", "rec")


def stats(A, pm):
    """A: (B,3,H,W) 또는 (B,H,W). 패치 안 부호 합 / +합 / -합 / |합|, 전체 부호 합 / |합|, 최댓값이 패치 안인가,
    그리고 |기여|의 절반을 담는 가장 작은 픽셀 집합을 '모델이 본 곳'으로 잡았을 때 패치에 대한 precision / recall."""
    s = A.sum(1) if A.dim() == 4 else A
    a = A.abs().sum(1) if A.dim() == 4 else A.abs()
    f = lambda t: t.flatten(1).sum(1)
    hit = pm.flatten()[s.flatten(1).argmax(1)]
    hit_abs = pm.flatten()[a.flatten(1).argmax(1)]
    srt, order = a.flatten(1).sort(1, descending=True)
    n_top = (srt.cumsum(1) < 0.5 * srt.sum(1, keepdim=True)).sum(1).clamp(max=srt.shape[1] - 1) + 1
    tp = pm.flatten()[order].cumsum(1).gather(1, (n_top - 1)[:, None])[:, 0]
    return torch.stack([f(s * pm), f(s.clamp(min=0) * pm), f((-s).clamp(min=0) * pm), f(a * pm), f(s), f(a),
                        hit.float(), hit_abs.float(), tp / n_top, tp / pm.sum()], 1), s


@torch.no_grad()
def del_ins(net, x, base, y, w, s):
    """Wrong 입력에서 기여가 큰 8px 칸부터 지우기(deletion) / 흐린 사진에 넣기(insertion) (L07 p.15-23).
    돌려주는 것: 단계별 margin 곡선 두 개 (B, len(DEL_STEPS))."""
    order = F.avg_pool2d(s[:, None], IMG // G).flatten(1).argsort(1, descending=True)
    rank = order.argsort(1)
    dele, ins = [], []
    for b in range(len(x)):
        keep = torch.stack([(rank[b] >= n).float() for n in DEL_STEPS]).view(-1, 1, G, G)
        keep = F.interpolate(keep, size=(IMG, IMG), mode="nearest")
        dele.append(margin_ng(net, x[b][None] * keep + base[b][None] * (1 - keep),
                              y[b].expand(len(keep)), w[b].expand(len(keep))))
        ins.append(margin_ng(net, x[b][None] * (1 - keep) + base[b][None] * keep,
                             y[b].expand(len(keep)), w[b].expand(len(keep))))
    return torch.stack(dele), torch.stack(ins)


def attribute(name, data, n_cheap=1000, n_costly=200, batch=20, tag="attrib", only=None):
    """한 모델의 모든 방법. 끝난 표시는 <tag>_done.json. 결과 <tag>.npz:
    <방법>: (N, 2[Match, Wrong], 10[STATS]),  <방법>_del / _ins: (n200, 19) margin 곡선,
    <방법>_map: (n200, 2, 28, 28) 부호 지도(8px 칸 합),  m: (N, 2) margin,  ig_*_res: completeness 잔차."""
    global CELL, AREA
    d = xp.RUNS / name
    if (d / f"{tag}_done.json").exists():
        return
    net, c = xp.load(name)
    for q in net.parameters():
        q.requires_grad_(False)
    is_res = c["arch"] == "resnet18"
    if CELL is None:
        CELL, AREA = _cells()
    sub = xp.subsets(data.y_te)
    idx = sub["s1000"][:n_cheap]
    in200 = np.isin(idx, sub["s200"][:n_costly])
    y_all, w_all = torch.from_numpy(data.y_te).to(DEV), torch.from_numpy(data.w_te).to(DEV)
    pm = patch_mask(device=DEV).float()
    gen = torch.Generator(device=DEV)
    gen.manual_seed(0)
    pool_i = torch.randint(0, len(data.x_tr), (256,), device=DEV, generator=gen)
    k = dict(masks=rise_masks(N["rise"], gen=gen),
             pool=apply_cue(upsample(data.x_tr[pool_i].float() / 255.0),
                            torch.randint(0, 10, (256,), device=DEV, generator=gen), c["cue"]))
    methods = [m for m in list(CHEAP) + list(COSTLY) if (is_res or m not in RESNET_ONLY) and (not only or m in only)]
    res = {m: [] for m in methods}
    extra = {f"{m}_{s}": [] for m in methods for s in ("del", "ins", "map")}
    extra.update({f"ig_{b}_res": [] for b in ("gray", "blur", "black")})
    ms, t0, times = [], time.time(), {m: 0.0 for m in methods}
    for i in range(0, len(idx), batch):
        ii = torch.as_tensor(idx[i:i + batch], device=DEV)
        sel = torch.as_tensor(in200[i:i + batch], device=DEV)
        clean = upsample(data.x_te[ii].float() / 255.0)
        y, w = y_all[ii], w_all[ii]
        xs = (apply_cue(clean, y, c["cue"]), apply_cue(clean, w, c["cue"]))
        k["blur"] = blur224(clean, 16)  # 패치를 붙이기 전 사진을 흐린 것 (Match와 Wrong에 같은 기준)
        bases = dict(ig_gray=torch.full_like(clean, 0.5), ig_blur=k["blur"], ig_black=torch.zeros_like(clean))
        with torch.no_grad():
            ms.append(torch.stack([margin(net, x, y, w) for x in xs], 1).cpu())
        for m in methods:
            costly = m in COSTLY
            if costly and not sel.any():
                continue
            t1 = time.time()
            pick = sel if costly else torch.ones_like(sel)
            kk = {**k, "blur": k["blur"][pick]}
            st, maps = [], []
            for x in xs:
                if m.startswith("ig_"):
                    A, r = ig(net, x[pick], bases[m][pick], y[pick], w[pick])
                    if x is xs[1]:
                        extra[f"{m}_res"].append(r.cpu())
                else:
                    A = (CHEAP.get(m) or COSTLY[m])(net, x[pick], y[pick], w[pick], kk)
                a, s = stats(A.detach().float(), pm)
                st.append(a.cpu())
                maps.append(s)
            res[m].append(torch.stack(st, 1))
            keep = sel[pick]
            if keep.any():  # s200 사진: 지도 저장 + deletion/insertion (Wrong 입력)
                extra[f"{m}_map"].append(torch.stack(
                    [F.avg_pool2d(s[keep][:, None], IMG // G)[:, 0] * (IMG // G) ** 2 for s in maps], 1)
                    .to(torch.float16).cpu())
                de, ins = del_ins(net, xs[1][pick][keep], kk["blur"][keep], y[pick][keep], w[pick][keep], maps[1][keep])
                extra[f"{m}_del"].append(de.cpu())
                extra[f"{m}_ins"].append(ins.cpu())
            times[m] += time.time() - t1
    out = {m: torch.cat(v).numpy() for m, v in res.items() if v}
    out.update({kx: torch.cat(v).numpy() for kx, v in extra.items() if v})
    np.savez_compressed(d / f"{tag}.npz", idx=idx, in200=in200, m=torch.cat(ms).numpy(), **out)
    (d / f"{tag}_done.json").write_text(json.dumps(dict(
        n=len(idx), n200=int(in200.sum()), sec=round(time.time() - t0, 1),
        sec_by_method={m: round(v, 1) for m, v in times.items()}, stats=STATS, del_steps=DEL_STEPS, finished=now())))
    del net
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- sanity check (L04 p.29-32, L07 p.29)
def sanity(name, data, n=40, tag="sanity"):
    """위층부터 차례로 가중치를 무작위로 바꾸며(cascading randomization) 지도가 얼마나 달라지는지 잰다.
    저장: <방법>: (단계 수, n) 원래 지도와의 Spearman 순위 상관(8px 칸의 |기여|), <방법>_share: 패치 몫."""
    from scipy.stats import spearmanr
    global CELL, AREA
    d = xp.RUNS / name
    if (d / f"{tag}_done.json").exists():
        return
    if CELL is None:
        CELL, AREA = _cells()
    net, c = xp.load(name)
    for q in net.parameters():
        q.requires_grad_(False)
    idx = torch.as_tensor(xp.subsets(data.y_te)["s200"][:n], device=DEV)
    clean = upsample(data.x_te[idx].float() / 255.0)
    y, w = torch.from_numpy(data.y_te).to(DEV)[idx], torch.from_numpy(data.w_te).to(DEV)[idx]
    x, pm = apply_cue(clean, w, c["cue"]), patch_mask(device=DEV).float()
    blur = blur224(clean, 16)
    methods = dict(grad=m_grad, gxi=m_gxi, gbp=m_gbp, cam=m_cam, gcam3=m_gcam3, ggcam=m_ggcam,
                   ig_blur=lambda nt, xx, yy, ww, kk: ig(nt, xx, kk["blur"], yy, ww, 32)[0], edge=m_edge)
    stages = ["원래 모델", "fc", "layer4", "layer3", "layer2", "layer1", "conv1"]

    def maps():
        out = {}
        for m, fn in methods.items():
            A = torch.cat([fn(net, x[i:i + 20], y[i:i + 20], w[i:i + 20], dict(blur=blur[i:i + 20])).detach()
                           for i in range(0, n, 20)])
            a = A.abs().sum(1) if A.dim() == 4 else A.abs()
            out[m] = (F.avg_pool2d(a[:, None], IMG // G).flatten(1).cpu().numpy(),
                      ((a * pm).flatten(1).sum(1) / (a.flatten(1).sum(1) + 1e-12)).cpu().numpy())
        return out

    ref = maps()
    rho, share = {m: [np.ones(n)] for m in methods}, {m: [ref[m][1]] for m in methods}
    torch.manual_seed(0)
    for st in stages[1:]:
        mod = net.fc if st == "fc" else getattr(net.body, st)
        for sub in mod.modules():
            if isinstance(sub, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(sub.weight, std=sub.weight.std().item())  # 크기는 두고 값만 섞는다
        cur = maps()
        for m in methods:
            rho[m].append(np.array([spearmanr(ref[m][0][j], cur[m][0][j])[0] for j in range(n)]))
            share[m].append(cur[m][1])
    np.savez_compressed(d / f"{tag}.npz", **{m: np.stack(v) for m, v in rho.items()},
                        **{f"{m}_share": np.stack(v) for m, v in share.items()})
    (d / f"{tag}_done.json").write_text(json.dumps(dict(stages=stages, n=n, finished=now())))
    del net
    torch.cuda.empty_cache()


def demo():
    """픽셀에 선형인 가짜 모델에서는 답을 안다. IG는 completeness가 정확히 맞고, IG를 칸별로 합친 값이
    occlusion(흐림)·KernelSHAP과 같아야 하며, 다 지운 뒤의 margin은 흐린 사진의 margin이어야 한다."""
    global CELL, AREA
    CELL, AREA = _cells()
    torch.manual_seed(0)
    old = dict(N)
    N.update(shap=150, lime=400)

    class Lin(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(10, 3 * 14 * 14) * 0.1)
            self.register_buffer("mean", torch.zeros(1, 3, 1, 1))

        def forward(self, x):
            return F.avg_pool2d(x, 16).flatten(1) @ self.w.T

    net, x = Lin().to(DEV), torch.rand(2, 3, IMG, IMG, device=DEV)
    y, w, blur = torch.tensor([1, 2], device=DEV), torch.tensor([3, 4], device=DEV), blur224(x, 16)
    cell_sum = lambda a: torch.zeros(len(a), 100, device=DEV).index_add_(1, CELL.flatten(), a.flatten(1))
    A, res = ig(net, x, blur, y, w, 8)
    truth = cell_sum(A.sum(1))
    assert res.max() < 1e-3, res
    assert torch.allclose(cell_sum(occlusion(net, x, y, w, blur)), truth, atol=1e-3)
    assert torch.allclose(cell_sum(m_shap(net, x, y, w, dict(blur=blur))), truth, atol=1e-2)
    lime = cell_sum(m_lime(net, x, y, w, dict(blur=blur)))
    assert torch.corrcoef(torch.stack([lime.flatten(), truth.flatten()]))[0, 1] > 0.9
    pm = patch_mask(device=DEV).float()
    st, _ = stats(pm[None], pm)
    assert st[0].tolist() == [576, 576, 0, 576, 576, 576, 1, 1, 1, st[0, 9].item()] and 0.49 < st[0, 9] <= 0.51, st
    de, ins = del_ins(net, x, blur, y, w, A.sum(1))
    with torch.no_grad():
        mx, mb = margin(net, x, y, w), margin(net, blur, y, w)
    assert torch.allclose(de[:, 0], mx, atol=1e-4) and torch.allclose(de[:, -1], mb, atol=1e-4)
    assert torch.allclose(ins[:, 0], mb, atol=1e-4) and torch.allclose(ins[:, -1], mx, atol=1e-4)
    assert (de[:, 1] < de[:, 0]).all()  # 기여가 가장 큰 칸을 지우면 margin이 내려간다
    N.update(old)
    print("attrib.demo 통과")
