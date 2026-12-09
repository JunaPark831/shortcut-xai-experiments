"""유닛 단위 끄기 (GPU·학습 없이 numpy만).   python unit_ablate.py <runs 폴더> <실행 이름 앞부분> ...
예: python unit_ablate.py runs ft_p0.99 lp_p0.99 scratch_p0.99      (앞부분 뒤에 _s0, _s1, _s2 를 붙여 읽는다)

마지막 층 앞 특징(ResNet-18이면 layer4 채널 512개의 평균 = 유닛 512개)에서 '단서가 가리키는 클래스의 logit을 올리는'
유닛을 찾아 끄고, head는 그대로 둔 채 따라가기와 정확도를 다시 잰다. 실행마다 test_logits.npz 하나만 읽는다.

유닛 점수: 같은 사진에 단서 10가지를 넣은 특징(feat_colors, 200장)에서, 단서가 k일 때 유닛 j가 클래스 k의 logit에
  보탠 양 W[k, j] * (f[i, k, j] - 사진 i의 10가지 평균)의 평균. head가 선형이라 이 값이 그 유닛의 기여 그 자체다(IG와 같다).
채점: 점수를 낸 200장을 뺀 나머지(s1000 중 800장)에서 한다. 고른 사진으로 채점하지 않기 위해서다.
끄는 방법: zero(0으로 = 가지치기) / mean(단서 없는 사진에서의 그 유닛 평균으로).
비교: 무작위 유닛(20번 평균), 방향 9개 빼기(같은 200장에서 찾은 방향, lp_remove.py와 같은 방법).
"""
import json
import sys
from pathlib import Path

import numpy as np

KS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
SEEDS = (0, 1, 2)


def contrib(W, Fc):
    """(10, d): 단서 k일 때 유닛 j가 클래스 k의 logit에 보탠 평균. Fc: (n, 10, d)."""
    D = Fc - Fc.mean(1, keepdims=True)
    return W * D.mean(0)


def cue_dirs(Fc, k=9):
    """단서가 바뀔 때 특징이 가장 많이 움직이는 방향 k개 (d, k)."""
    D = (Fc - Fc.mean(1, keepdims=True)).reshape(-1, Fc.shape[-1])
    return np.linalg.eigh(D.T @ D)[1][:, ::-1][:, :k]


def score(W, b, Fm, Fw, Fn, y, w):
    pm, pw, pn = ((F @ W.T + b).argmax(1) for F in (Fm, Fw, Fn))
    return dict(follow=float((pw == w).mean() - (pn == w).mean()), acc_none=float((pn == y).mean()),
                acc_wrong=float((pw == y).mean()), acc_match=float((pm == y).mean()))


def one(d):
    z = np.load(d / "test_logits.npz")  # allow_pickle 기본값(False) 그대로
    W, b = z["W"].astype(np.float64), z["b"].astype(np.float64)
    i1000, ev = z["idx_s1000"], ~np.isin(z["idx_s1000"], z["idx_s200"])
    y, w = z["y"][i1000][ev], z["w"][i1000][ev]
    Fc = z["feat_colors"].astype(np.float64)
    F = [z[k].astype(np.float64) for k in ("feat_match", "feat_wrong", "feat_none")]
    mu = F[2][~ev].mean(0)                      # 유닛별 평균 (고르는 쪽 200장, 단서 없음)
    Fe = [f[ev] for f in F]
    C = contrib(W, Fc)
    order = np.argsort(-C.sum(0))               # 단서 쪽 logit을 많이 올리는 유닛부터
    rng = np.random.default_rng(0)

    def off(units, fill):
        out = []
        for f in Fe:
            f = f.copy()
            f[:, units] = fill[units]
            out.append(f)
        return score(W, b, *out, y, w)

    rows = []
    for k in KS:
        rows.append(dict(k=k, how="zero", **off(order[:k], np.zeros_like(mu))))
        rows.append(dict(k=k, how="mean", **off(order[:k], mu)))
        r = [off(rng.permutation(len(mu))[:k], np.zeros_like(mu)) for _ in range(20)]
        rows.append(dict(k=k, how="random", **{m: float(np.mean([x[m] for x in r])) for m in r[0]}))
    U, mu_all = cue_dirs(Fc), Fc.reshape(-1, Fc.shape[-1]).mean(0)
    rows.append(dict(k=9, how="dirs", **score(W, b, *(f - ((f - mu_all) @ U) @ U.T for f in Fe), y, w)))
    pos = np.sort(np.clip(C.sum(0), 0, None))[::-1].cumsum()
    top = np.argsort(-C, axis=1)[:, :10]        # 색마다 기여 상위 10개 유닛
    n_col = np.bincount(np.bincount(top.ravel(), minlength=len(mu)))[1:]   # 색 1개, 2개, ... 에 걸친 유닛 수
    return rows, dict(n50=int(np.searchsorted(pos, 0.5 * pos[-1]) + 1), n90=int(np.searchsorted(pos, 0.9 * pos[-1]) + 1),
                      shared=n_col.tolist(), d=len(mu), n_eval=int(ev.sum()))


def demo():
    """답을 아는 가짜 특징: 유닛 0~9가 단서를 그대로 담고(head도 그걸 읽음) 나머지 30개가 물체를 담는다.
    점수 상위 10개가 정확히 그 유닛이어야 하고, 끄면 단서 쪽 기여가 0이 되어야 한다."""
    rng = np.random.default_rng(0)
    W = np.concatenate([3 * np.eye(10), rng.normal(size=(10, 30))], 1)
    Fc = np.concatenate([np.broadcast_to(np.eye(10), (50, 10, 10)), np.repeat(rng.normal(size=(50, 1, 30)), 10, 1)], 2)
    C = contrib(W, Fc)
    assert set(np.argsort(-C.sum(0))[:10]) == set(range(10)), np.argsort(-C.sum(0))[:10]
    assert abs(C[:, 10:]).max() < 1e-12
    U = cue_dirs(Fc)
    D = Fc - Fc.mean(1, keepdims=True)
    assert abs(D - (D @ U) @ U.T).max() < 1e-9  # 방향 9개가 단서 움직임을 전부 담는다


def main():
    demo()
    runs, out = Path(sys.argv[1]), {}
    for tag in sys.argv[2:]:
        got = [one(runs / f"{tag}_s{s}") for s in SEEDS if (runs / f"{tag}_s{s}" / "test_logits.npz").exists()]
        if not got:
            print(f"{tag}: test_logits.npz 없음")
            continue
        rows = [r for g in got for r in g[0]]
        out[tag] = dict(rows=rows, info=[g[1] for g in got])
        i = got[0][1]
        print(f"\n{tag}  (seed {len(got)}개, 유닛 {i['d']}개, 채점 {i['n_eval']}장)")
        print("  단서 쪽 기여의 50% / 90%를 내는 유닛 수: " + ", ".join(f"{g[1]['n50']} / {g[1]['n90']}" for g in got))
        print("  색별 상위 10개 유닛이 색 1, 2, 3...개에 걸친 개수: " + " | ".join(str(g[1]["shared"]) for g in got))
        print(f"  {'끈 유닛':>7s}  {'zero: 따라가기 / 단서없음 / 틀린단서':^36s}  {'mean':^24s}  {'무작위(zero)':^24s}")
        m = lambda k, how, key: np.mean([r[key] for r in rows if r["k"] == k and r["how"] == how])
        cell = lambda k, how: " / ".join(f"{m(k, how, key):.3f}" for key in ("follow", "acc_none", "acc_wrong"))
        for k in KS:
            print(f"  {k:7d}  {cell(k, 'zero'):^36s}  {cell(k, 'mean'):^24s}  {cell(k, 'random'):^24s}")
        print(f"  방향 9개 빼기: {cell(9, 'dirs')}")
    res = Path(__file__).resolve().parent / "runs_unit_ablate"
    res.mkdir(exist_ok=True)
    (res / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
