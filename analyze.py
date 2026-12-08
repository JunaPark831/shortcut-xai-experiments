"""결과 요약 (GPU 없이, numpy만).   python analyze.py [runs 폴더] [원 저장소의 results/per_model.csv]
만드는 것 (runs 옆 results/): runs.csv(실행마다 한 줄) · groups.csv(seed 평균과 95% CI) · repro.csv(팀원 수치와 대조)
· attrib.csv(설명 방법 x 모델).   지표 정의는 팀원 analyze.py와 같다: psr = 맞는 색↔틀린 색에서 예측이 바뀐 비율,
follow = 틀린 색의 클래스를 고른 비율, follow_excess = 거기서 패치 없을 때 우연히 그 클래스를 고른 비율을 뺀 것."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
RUNS = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "runs"
OUT = RUNS.parent / RUNS.name.replace("runs", "results")
TEAM = Path(sys.argv[2]) if len(sys.argv) > 2 else None  # 주면 다시 학습한 27개를 원 저장소 수치와 대조한다
NAME = re.compile(r"(.+)_p(\d\.\d\d)_s(\d+)$")


def run_metrics(d):
    z = np.load(d / "test_logits.npz")
    yf, wf = z["y"], z["w"]  # 테스트 전체의 정답 / 틀린 색
    y, w = yf[:len(z["match"])], wf[:len(z["match"])]
    ar = np.arange(len(y))
    pm, pw, pn = (z[k].argmax(1) for k in ("match", "wrong", "none"))
    mg = lambda L: L[ar, w] - L[ar, y]  # margin = logit(틀린 색 클래스) - logit(정답)
    r = dict(acc_match=(pm == y).mean(), acc_wrong=(pw == y).mean(), acc_none=(pn == y).mean(), psr=(pm != pw).mean(),
             psr_to_w=((pm != pw) & (pw == w)).mean(), psr_other=((pm != pw) & (pw != w)).mean(),
             follow=(pw == w).mean(), follow_excess=(pw == w).mean() - (pn == w).mean(),
             dM=(mg(z["wrong"]) - mg(z["match"])).mean(), m_match=mg(z["match"]).mean())
    # 10가지 단서 전부 (s2000): 틀린 단서 k를 붙이면 k로 가는가, 어떤 단서를 붙여도 맞히는가, 단서를 평균해 지우면
    i2 = z["idx_s2000"]
    y2, pc = yf[i2], z["colors"].argmax(2)
    off = np.arange(10)[None] != y2[:, None]
    r.update(conv10=(pc == np.arange(10)[None])[off].mean(), acc10_wrong=(pc == y2[:, None])[off].mean(),
             acc_worst=(pc == y2[:, None]).all(1).mean(), acc_marg=(z["colors"].mean(1).argmax(1) == y2).mean())
    for k in ("gray", "mean", "blur"):
        if k in z:
            r[f"acc_{k}"] = (z[k].argmax(1) == y2).mean()
    if "tl_wrong" in z:
        r["tl_follow"] = (z["tl_wrong"].argmax(1) == wf[i2]).mean()
    # 선형 head 분해 (s1000): dM = v·dh = |v||dh|cos,  v = W[w] - W[y],  dh = 특징(틀린 색) - 특징(맞는 색)
    i1 = z["idx_s1000"]
    hm, hw, v = z["feat_match"], z["feat_wrong"], z["W"][wf[i1]] - z["W"][yf[i1]]
    dh = hw - hm
    nv, nd = np.linalg.norm(v, axis=1), np.linalg.norm(dh, axis=1)
    r.update(dM_feat=(v * dh).sum(1).mean(), dh_rel=(nd / np.linalg.norm(hm, axis=1)).mean(), v_norm=nv.mean(),
             cos=((v * dh).sum(1) / (nv * nd + 1e-12)).mean())
    # 확인: 같은 사진의 logit으로 잰 dM과 분해로 잰 dM이 같아야 한다 (s2000의 앞 1,000장 = s1000)
    a1, c1 = np.arange(len(i1)), z["colors"][:len(i1)]
    dm1 = (c1[a1, wf[i1], wf[i1]] - c1[a1, wf[i1], yf[i1]]) - (c1[a1, yf[i1], wf[i1]] - c1[a1, yf[i1], yf[i1]])
    r["decomp_err"] = np.abs(dm1 - (v * dh).sum(1)).max()
    return {k: float(x) for k, x in r.items()}


def attrib_rows(name, d):
    z, meta = np.load(d / "attrib.npz"), json.loads((d / "attrib_done.json").read_text())
    dm, st, steps = z["m"][:, 1] - z["m"][:, 0], meta["stats"], np.array(meta["del_steps"]) / 784
    rows = []
    for m in meta["sec_by_method"]:
        if m not in z:
            continue
        a = z[m]  # (n, 2[Match, Wrong], 통계)
        g = lambda k, j=1: a[:, j, st.index(k)]
        dmm = dm if len(a) == len(dm) else dm[z["in200"]]
        pr, rc = g("prec").mean(), g("rec").mean()
        row = dict(run=name, method=m, n=len(a), sec=meta["sec_by_method"][m],
                   rho=stats.spearmanr(g("ps") - g("ps", 0), dmm)[0] if len(a) > 2 else np.nan,  # 패치 안 기여 차 ↔ dM
                   share=(g("pa") / (g("ta") + 1e-12)).mean(), hit=g("hit").mean(), hit_abs=g("hit_abs").mean(),
                   prec=pr, rec=rc, f1=2 * pr * rc / (pr + rc + 1e-12))
        if f"{m}_del" in z:
            de, ins = z[f"{m}_del"], z[f"{m}_ins"]
            row.update(del_auc=np.trapezoid(de, steps, axis=1).mean(), ins_auc=np.trapezoid(ins, steps, axis=1).mean(),
                       del9=(de[:, 0] - de[:, 5]).mean())  # 8px 칸 9개(= 패치 넓이)를 지웠을 때 margin이 준 양
        rows.append(row)
    return rows


def probe_row(d):
    """probe.py의 측정들을 실행마다 한 줄로."""
    r = {}
    if (d / "dissect.npz").exists():  # 패치 탐지 채널: 원문 기준(상위 0.5% 영역, IoU > 0.04)
        z = np.load(d / "dissect.npz")
        for L in ("layer1", "layer2", "layer3", "layer4"):
            iou = z[f"{L}_iou_q0.005"]
            r.update({f"{L}_ndet": int((iou > 0.04).sum()), f"{L}_maxiou": float(iou.max()),
                      f"{L}_resp": float((z[f"{L}_in_wrong"] - z[f"{L}_in_none"]).mean() / (z[f"{L}_out_none"].mean() + 1e-12))})
    if (d / "adv.npz").exists():  # 공격 뒤 정확도
        z = np.load(d / "adv.npz")
        r.update({f"adv_{k}": float((z[k] == z["y"]).mean()) for k in z.files if k not in ("idx", "y", "w")})
    if (d / "dose.npz").exists():  # 색을 섞어 갈 때 / 패치를 키울 때 틀린 색 클래스를 고르는 비율
        z = np.load(d / "dose.npz")
        fo = (z["mix"].argmax(2) == z["w"][:, None]).mean(0)
        r.update({f"mix{int(t * 10):02d}": float(v) for t, v in zip(np.linspace(0, 1, 11), fo)})
        fs = (z["size"][:, :, 1].argmax(2) == z["w"][:, None]).mean(0)
        r.update({f"size{sz}": float(v) for sz, v in zip(z["sizes"], fs)})
    if (d / "knn.npz").exists():
        z = np.load(d / "knn.npz")
        r.update(knn_match=float((z["match"] == z["y"]).mean()), knn_wrong=float((z["wrong"] == z["y"]).mean()),
                 knn_none=float((z["none"] == z["y"]).mean()), knn_follow=float((z["wrong"] == z["w"]).mean()))
    if (d / "detect.npz").exists():  # 손실로 충돌 표본을 가려내는 AUROC와, 손실 상위 k(= 충돌 표본 수)의 적중률
        z = np.load(d / "detect.npz")
        loss, c = z["loss"].astype(np.float64), z["conflict"]
        if 0 < c.sum() < len(c):
            rk = stats.rankdata(loss)
            r["det_auroc"] = float((rk[c].sum() - c.sum() * (c.sum() + 1) / 2) / (c.sum() * (~c).sum()))
            r["det_prec_at_k"] = float(c[np.argsort(-loss)[:c.sum()]].mean())
    return r


def write(fn, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / fn, "w", newline="") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        wr.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"{fn}: {len(rows)}줄")


def main():
    OUT.mkdir(exist_ok=True)
    runs, att, prb = [], [], []
    for d in sorted(RUNS.iterdir()):
        if not (d / "eval_done.json").exists():
            continue
        c = json.loads((d / "config.json").read_text())
        mt = NAME.match(d.name)
        tag, p, seed = (mt[1], float(mt[2]), int(mt[3])) if mt else (d.name, float("nan"), 0)
        done = json.loads((d / "done.json").read_text())
        runs.append(dict(run=d.name, tag=tag, p=p, seed=seed, arch=c.get("arch"), part=c.get("part"), cue=c.get("cue"),
                         method=c.get("method"), best_val_acc=float(done.get("best_val_acc", np.nan)),
                         best_epoch=done.get("best_epoch"), sec=done.get("total_sec"), **run_metrics(d)))
        if (d / "attrib_done.json").exists():
            att += attrib_rows(d.name, d)
        pr = probe_row(d)
        if pr:
            prb.append(dict(run=d.name, tag=tag, p=p, seed=seed, **pr))
    write("runs.csv", runs)
    keys = list(dict.fromkeys(k for r in runs for k, v in r.items() if isinstance(v, float) and k != "p"))  # 전체 실행의 열 합집합
    groups = []
    for tag, p in sorted({(r["tag"], r["p"]) for r in runs}, key=str):
        g = [r for r in runs if r["tag"] == tag and (r["p"] == p or p != p)]
        row = dict(tag=tag, p=p, n=len(g))
        for k in keys:
            x = np.array([r[k] for r in g if k in r])
            if len(x):
                row[k] = float(x.mean())
                row[k + "_ci"] = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
        groups.append(row)
    write("groups.csv", groups)
    if att:
        write("attrib.csv", att)
    if prb:
        write("probe.csv", prb)
    if TEAM and TEAM.exists():  # 같은 설정으로 다시 학습한 27개가 원 저장소 수치와 맞는가
        mine, rep = {(r["tag"], r["p"], r["seed"]): r for r in runs}, []
        for t in csv.DictReader(open(TEAM)):
            r = mine.get((t["strategy"], float(t["p"]), int(t["seed"])))
            if r:
                pair = dict(best_val_acc="best_val_acc", acc_match="acc_match", acc_wrong="acc_conf", acc_none="acc_none",
                            psr="psr", follow="follow")
                rep.append(dict(run=r["run"], **{f"{a}_d": r[a] - float(t[b]) for a, b in pair.items()},
                                **{f"{a}_team": float(t[b]) for a, b in pair.items()}))
        if rep:
            write("repro.csv", rep)
            for k in ("acc_match_d", "acc_wrong_d", "acc_none_d", "psr_d", "follow_d"):
                x = np.array([r[k] for r in rep])
                print(f"  팀원 대비 {k[:-2]:10s} 차이: 평균 {x.mean() * 100:+.2f}%p, 최대 {np.abs(x).max() * 100:.2f}%p")


if __name__ == "__main__":
    main()
