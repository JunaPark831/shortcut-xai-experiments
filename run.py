"""실행 드라이버.   python run.py <단계 ...> [--smoke] [--no-pretrained]
단계(이 순서로 돈다): base cells analyze fixes depth cues fixcues vit extra      all = 전부
같은 명령을 다시 치면 끝난 작업은 건너뛴다. 작업 하나가 실패해도 runs/_errors.log에 남기고 다음으로 간다
(빌린 시간에 오류 하나로 전체가 서지 않게). --smoke는 수십 장으로 모든 경로를 한 번씩 지나가 본다."""
import json
import sys
import time
import traceback

import torch

import attrib
import fixes
import probe
import xp
from common import DEV, Splits, now

SMOKE = "--smoke" in sys.argv
PS, SEEDS = ((0.10, 0.99), (0,)) if SMOKE else ((0.10, 0.90, 0.99), (0, 1, 2))
P0, PB, PBIASED = PS[0], PS[-1], PS[1:]   # 독립 / 가장 강한 편향 / 편향된 조건 전부
TINY = dict(limit=48, batch=16)
LIM = 6 if SMOKE else None  # 평가·측정에 쓰는 사진 수 제한

# 팀원 results/tuned.json의 값 그대로 (p=.10, 튜닝 전용 seed에서 고른 것)
HP = dict(lp=dict(part="head", lr=0.1, wd=5e-4, epochs=15), ft=dict(part="all", lr=0.03, wd=5e-4, epochs=10),
          scratch=dict(part="all", init="random", lr=0.2, wd=5e-4, epochs=40))
# 팀원 DeiT 보고서의 값: AdamW, head 1e-3, FT backbone 3e-5. 에폭 수와 weight decay는 보고서에 없어 아래처럼 뒀다
VIT = dict(lp=dict(part="head", opt="adamw", lr=1e-3, wd=0.0, epochs=15),
           ft=dict(part="all", opt="adamw", lr=3e-5, lr_head=1e-3, wd=0.05, epochs=10))
DATA = None


def job(kind, name, fn, *a, **kw):  # kind: 로그에 찍는 작업 종류
    t0, status = time.time(), "ok"
    try:
        fn(*a, **kw)
    except Exception:
        status = "error"
        with open(xp.RUNS / "_errors.log", "a") as f:
            f.write(f"\n=== {now()} {kind} {name}\n{traceback.format_exc()}")
        if SMOKE:
            raise
        torch.cuda.empty_cache()
    sec = round(time.time() - t0, 1)
    if sec > 1 or status != "ok":
        with open(xp.RUNS / "_jobs.jsonl", "a") as f:
            f.write(json.dumps(dict(t=now(), tag=kind, name=name, status=status, sec=sec)) + "\n")
        print(f"[{now()}] {kind:8s} {name:36s} {status} {sec:8.1f}s", flush=True)


def cfg(tag, kind, p, seed, rule=None, **kw):
    """이름에는 p를 쓰고, rule이 있으면 실제 단서 규칙은 rule (편향 모델을 균형 자료로 고칠 때)."""
    hp = HP[kind] if kw.get("arch", "resnet18") == "resnet18" else VIT[kind]
    return dict(name=f"{tag}_p{p:.2f}_s{seed}", p=p if rule is None else rule, seed=seed, **{**hp, **kw})


def names(tags, ps, seeds=None):
    return [f"{t}_p{p:.2f}_s{s}" for s in (seeds or SEEDS) for t in tags for p in ps]


def train(cfgs):
    for c in cfgs:
        if SMOKE:
            c = {**c, **TINY, "epochs": 1}
        job("fit", c["name"], xp.fit, c, DATA)
        job("eval", c["name"], xp.evaluate, c["name"], DATA, LIM)


def explain(ns, **kw):
    if SMOKE:
        kw = {**kw, "n_cheap": 4, "n_costly": 2, "batch": 2}
    for n in ns:
        job("attrib", n, attrib.attribute, n, DATA, **kw)


# ---------------------------------------------------------------- 단계
def s_base():
    """팀원 실험 27개를 같은 설정으로 다시 학습 (체크포인트가 팀원 PC에만 있어서). 재현 대조의 기준."""
    train([cfg(k, k, p, s) for s in SEEDS for k in HP for p in PS])


def s_cells():
    """① 빠진 칸: 무작위 초기화 + 얼림(rlp) -> 사전학습 x 얼림의 2x2가 찬다
    ② p = 1.00: 모든 표본이 편향 (L13 Scenario 3, underspecification)."""
    train([cfg("rlp", "lp", p, s, init="random") for s in SEEDS for p in PS] +
          [cfg(k, k, 1.0, s) for s in SEEDS for k in HP])


def s_analyze():
    """base·cells 모델에 대한 측정 전부."""
    for n in names(("lp", "ft", "scratch"), PS + (1.0,)) + names(("rlp",), PS):
        job("dose", n, probe.dose, n, DATA, LIM or 1000)
        job("dissect", n, probe.dissect, n, DATA, LIM or 1000)
    for n in names(("lp", "ft", "scratch"), PS):
        job("adv", n, probe.adv, n, DATA, LIM or 1000)
    for n in names(("lp", "rlp"), PS):
        job("knn", n, probe.knn, n, DATA, limit=LIM and 48)
    for n in names(("lp", "ft", "scratch", "rlp"), PBIASED):
        job("detect", n, probe.detect, n, DATA, limit=LIM and 48)
    explain(names(("lp", "ft", "scratch"), (PB,), (0,)))        # seed 0부터 끝내 두고
    for n in names(("lp", "ft", "scratch"), (PB,), (0,)):
        job("sanity", n, attrib.sanity, n, DATA, 4 if SMOKE else 40)
    explain(names(("lp", "ft", "scratch"), (PB,)) + names(("lp", "ft"), PS[1:-1]) +
            names(("lp", "ft", "rlp"), (P0, PB), (0,)))
    ig_steps(names(("lp", "ft"), (PB,), (0,)), 1000)


def ig_steps(ns, n):
    """팀원 요청: IG를 256단계로 다시 계산해 수렴(completeness 잔차)을 본다."""
    old, attrib.N["ig"] = attrib.N["ig"], 16 if SMOKE else 256
    explain(ns, n_cheap=n, n_costly=0, tag="ig256", only=("ig_gray", "ig_blur"))
    attrib.N["ig"] = old


def s_fixes():
    """고치기. bias 라벨을 아는 경우(L13 Scenario 1) / 모르는 경우(Scenario 2) / 작은 균형 자료로 사후 수리."""
    if xp.PRETRAINED:
        job("clip_zs", "clip_zs", fixes.clip_zeroshot, DATA, LIM and 48)
    else:  # 맥에서 경로만 확인: 무작위 선생
        (xp.RUNS / "clip_zs").mkdir(parents=True, exist_ok=True)
        torch.save(torch.randn(len(DATA.y_tr), 10), xp.RUNS / "clip_zs" / "teacher_train.pt")
    P, cf = PB, []
    for s in SEEDS:
        cf.append(cfg("ft-e2", "ft", P, s, epochs=2))  # 일찍 멈춘 모델 = 일부러 편향시킨 모델 (jtt의 오답 집합용)
        cf += [cfg(f"ft-{m}", "ft", P, s, method=m, select="bal") for m in ("rw", "gdro", "dann", "cuerand", "cueadv")]
        cf += [cfg(f"lp-{m}", "lp", P, s, method=m, select="bal") for m in ("rw", "gdro", "cuerand")]
        cf += [cfg("ft-jtt", "ft", P, s, method="jtt", up_from=f"ft-e2_p{P:.2f}_s{s}"),
               cfg("ft-lff", "ft", P, s, method="lff")]
        cf += [cfg("lpft", "ft", p, s, init=f"run:lp_p{p:.2f}_s{s}") for p in PBIASED]  # LP-FT (Kumar et al.)
        cf += [cfg("ft-kd", "ft", P, s, method="kd", alpha=1.0), cfg("ft-kd0.5", "ft", P, s, method="kd", alpha=0.5)]
        cf += [cfg("ft-pgdat", "ft", P, s, method="pgdat")]
    train(cf)
    for n in names(("ft-e2",), (P,)):
        job("detect", n, probe.detect, n, DATA, limit=LIM and 48)
    # DFR (L13 p.55): backbone은 그대로 두고 head만 균형 자료로. r = 붙이는 단서 규칙 (0.10 = 균형, p = 대조)
    for s in SEEDS:
        for src, p in [(k, P) for k in ("ft", "scratch", "lp", "rlp")] + [("ft", q) for q in PS[1:-1]]:
            for n, rule in ((10, P0), (50, P0), (400, P0), (400, p)):
                nm = f"dfr-{src}-n{n}-r{rule:.2f}_p{p:.2f}_s{s}"
                job("dfr", nm, fixes.dfr, nm, f"{src}_p{p:.2f}_s{s}", 2 if SMOKE else n, rule, s, DATA, LIM)
                job("eval", nm, xp.evaluate, nm, DATA, LIM)
    # 어느 층을 고치는 게 듣는가 (L13 p.13 surgical fine-tuning): 편향된 FT 모델을 균형 자료 4,000장으로
    train([cfg(f"rep-{part}-lr{lr:g}", "ft", P, s, rule=P0, init=f"run:ft_p{P:.2f}_s{s}", part=part, split="val",
               n_per_class=400, lr=lr, epochs=30)
           for s in SEEDS for part in ("head", "conv1", "layer1", "layer2", "layer3", "layer4", "all")
           for lr in (0.01, 0.001)])


def s_depth():
    """편향된 자료에서 얼마나 깊이·세게 건드리는가 (L13 p.8-13): 한 블록만 풀기, FT 학습률."""
    train([cfg(f"part-{part}", "ft", p, s, part=part) for s in SEEDS for p in PBIASED
           for part in ("conv1", "layer1", "layer2", "layer3", "layer4")] +
          [cfg(f"ft-lr{lr:g}", "ft", PB, s, lr=lr) for s in SEEDS for lr in (0.001, 0.003, 0.01, 0.1)])


def s_cues():
    """색 패치 말고 다른 단서: 흑백 무늬 패치 / 사진 전체의 옅은 색조 / 사진 전체의 옅은 줄무늬."""
    train([cfg(f"{k}-{cue}", k, p, s, cue=cue) for s in SEEDS for cue in ("pattern", "tint", "grating")
           for k in ("lp", "ft") for p in (P0, PB)])
    explain(names(("lp-pattern", "ft-pattern"), (PB,), (0,)))


def s_fixcues():
    """고치는 방법이 색 패치 말고 다른 단서에서도 듣는가. cues 단계의 lp-/ft-<단서> 모델이 runs/에 있어야 한다(DFR의 재료).
    사후: head만 균형 자료로 재학습(DFR) / 단서를 아는 방법: Group DRO(FT·LP) / 모르는 방법: JTT.
    끝으로 고친 무늬 패치 모델에 설명 방법을 다시 돌려 지도가 패치를 덜 짚는지 본다(고치기 전 = cues의 ft-pattern)."""
    P, cues = PB, ("pattern", "tint", "grating")
    for s in SEEDS:  # 값싸고 학습이 필요 없는 DFR부터
        for cue in cues:
            for src in ("ft", "lp"):
                for n in (10, 400):
                    nm = f"dfr-{src}-{cue}-n{n}-r{P0:.2f}_p{P:.2f}_s{s}"
                    job("dfr", nm, fixes.dfr, nm, f"{src}-{cue}_p{P:.2f}_s{s}", 2 if SMOKE else n, P0, s, DATA, LIM)
                    job("eval", nm, xp.evaluate, nm, DATA, LIM)
    train([c for s in SEEDS for cue in cues for c in (
        cfg(f"ft-e2-{cue}", "ft", P, s, cue=cue, epochs=2),  # 일찍 멈춘 모델 (jtt의 오답 집합용)
        cfg(f"ft-gdro-{cue}", "ft", P, s, cue=cue, method="gdro", select="bal"),
        cfg(f"lp-gdro-{cue}", "lp", P, s, cue=cue, method="gdro", select="bal"),
        cfg(f"ft-jtt-{cue}", "ft", P, s, cue=cue, method="jtt", up_from=f"ft-e2-{cue}_p{P:.2f}_s{s}"))])
    explain(names(("dfr-ft-pattern-n400-r%.2f" % P0, "ft-gdro-pattern", "ft-jtt-pattern"), (P,), (0,)))


def s_vit():
    """다른 backbone: DeiT-S(지도), DINO ViT-S(자기지도), CLIP ViT-B/32(언어 지도)."""
    train([cfg(f"{a}-{k}", k, p, s, arch=a) for s in SEEDS for a in ("deit_s", "dino_s", "clip_b32")
           for k in ("lp", "ft") for p in (PS if a == "deit_s" else (P0, PB))])
    deit = names(("deit_s-lp", "deit_s-ft"), (PB,))
    for n in names(("deit_s-lp", "deit_s-ft", "dino_s-lp", "dino_s-ft", "clip_b32-lp", "clip_b32-ft"), (P0, PB)):
        job("dose", n, probe.dose, n, DATA, LIM or 1000)
        job("adv", n, probe.adv, n, DATA, LIM or 500)
    explain(deit, n_cheap=500, n_costly=100)
    ig_steps(deit[:2], 300)


def s_extra():
    """라벨 없이 편향된 사진으로 backbone을 더 학습(SimCLR)한 뒤 LP. 색 증강을 켜고 / 끄고."""
    for s in SEEDS:
        for jit in (0, 1):
            nm = f"simclr{jit}_p{PB:.2f}_s{s}"
            job("simclr", nm, fixes.simclr, nm, bool(jit), s, DATA, p=PB,
                **(dict(epochs=1, limit=48, batch=16) if SMOKE else {}))
            train([cfg(f"lp-simclr{jit}", "lp", PB, s, init=f"run:{nm}", reset_head=True)])


STAGES = dict(base=s_base, cells=s_cells, analyze=s_analyze, fixes=s_fixes, depth=s_depth, cues=s_cues,
              fixcues=s_fixcues, vit=s_vit, extra=s_extra)


def smoke_checks():
    """답을 아는 경우로 확인: 선형 모델에서의 설명 방법들, Grad-CAM의 합 = margin - bias 차 (GAP + 선형 head)."""
    attrib.demo()
    net, _ = xp.load(f"ft_p{PB:.2f}_s0")
    x = torch.rand(2, 3, 224, 224, device=DEV)
    y, w = torch.tensor([0, 1], device=DEV), torch.tensor([2, 3], device=DEV)
    cam = attrib.gradcam(net, x, y, w, net.body.layer4).flatten(1).sum(1)
    want = attrib.margin(net, x, y, w) - (net.fc.bias[w] - net.fc.bias[y])
    assert torch.allclose(cam, want, atol=1e-3), (cam, want)
    pat, gr = xp._patterns(DEV).flatten(1), xp._gratings(DEV).flatten(1)
    assert all((pat[i] != pat[j]).any() and (gr[i] - gr[j]).abs().max() > 0.5 for i in range(10) for j in range(i))
    print("smoke_checks 통과")


if __name__ == "__main__":
    todo = [a for a in sys.argv[1:] if not a.startswith("--")]
    todo = list(STAGES) if todo == ["all"] else todo
    assert todo and all(t in STAGES for t in todo), __doc__
    if "--no-pretrained" in sys.argv:
        xp.PRETRAINED = False
    if SMOKE:
        xp.RUNS = xp.ROOT / "runs_smoke"
        attrib.N.update(ig=8, smooth=2, eg=2, rise=40, lime=60, shap=110, mp=3)
        torch.set_num_threads(4)
    xp.RUNS.mkdir(exist_ok=True)
    DATA = Splits()
    print(f"[{now()}] 시작: {todo}  장치={xp.gpu_name()}  smoke={SMOKE}", flush=True)
    for st in todo:
        t0 = time.time()
        STAGES[st]()
        print(f"[{now()}] 단계 {st} 끝: {(time.time() - t0) / 60:.1f}분", flush=True)
        if SMOKE and st == "base":
            smoke_checks()
