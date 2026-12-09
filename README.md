# shortcut-xai-experiments

"Does Freezing Pretrained Features Mitigate Shortcut Learning?" 프로젝트의 추가 실험 코드입니다.
[H-Jae/frozen-features-shortcut](https://github.com/H-Jae/frozen-features-shortcut)(commit 26217cf)의 데이터·분할·패치·학습 설정을 그대로 쓰고, 그 위에 강의 L04~L14의 방법을 얹었습니다. `common.py`는 그 저장소의 파일을 그대로 가져온 것입니다.

## 지금 상태 (2026-12-08 밤)

- 모든 단계를 수십 장짜리 축소판으로 CPU에서 한 번씩 통과시켰습니다(오류 0).
- `depth`와 `cues`는 RTX 5070에서 본 실행이 끝났습니다(4시간 10분, 오류 0). 나머지 단계는 GPU 본 실행 결과를 아직 받지 못했습니다. ViT 가중치와 CLIP 내려받기는 확인 전이니 본 실행 전에 `--smoke`를 먼저 돌려 주세요.
- 아래 시간은 원 저장소의 RTX 5070 실측(LP 104초, FT 177초, Scratch 710초)에서 환산한 추정입니다. `depth`·`cues`는 추정 4.6시간에 실제 4.2시간이었습니다.

## 실행

```bash
bash setup.sh                      # numpy scipy timm open_clip_torch 설치 + CIFAR-10 받기 (torch는 미리 설치)
python run.py all --smoke          # 수십 장으로 전 단계 통과 확인 (GPU에서 몇 분)
python run.py all > run.log 2>&1   # 본 실행. 단계만 고르려면: python run.py base cells
python analyze.py runs <원 저장소>/results/per_model.csv   # 요약 표 (results/*.csv)
```

- 같은 명령을 다시 치면 끝난 작업은 건너뜁니다. 작업 하나가 실패해도 `runs/_errors.log`에 남기고 다음으로 넘어갑니다.
- 메모리가 모자라면 `CHUNK=96 python run.py ...`처럼 줄입니다. 12GB 카드에서는 ViT 단계(전체 FT, IG)가 빠듯할 수 있습니다.
- `remote.sh`는 vast.ai 인스턴스용입니다(끝나면 인스턴스가 스스로 멈춤). 자기 PC에서는 필요 없습니다.

## 단계

| 단계 | 내용 | 강의 | 추정 시간 (5070 / 5090) |
|---|---|---|---|
| `base` | 원 저장소의 27개 모델(LP·FT·Scratch × p × seed)을 같은 설정으로 재학습 | — | 2.8 / 1.2시간 |
| `cells` | 무작위 초기화 + 얼림(사전학습 × 얼림 2×2의 빈 칸), p=1.00 | L13 | 1.3 / 0.6 |
| `analyze` | 설명 방법 20가지 채점, sanity check, deletion·insertion, 채널별 패치 탐지, 패치 안 공격, 색 섞기·크기 반응 곡선, kNN, IG 256단계 | L04~L09, L11, L14 | 7.2 / 3.2 |
| `fixes` | 재가중, Group DRO, 적대적 de-biasing, 색 무작위·최악의 색 증강, JTT, LfF, LP-FT, CLIP zero-shot 증류, 적대 학습, DFR, 층별 재학습 | L12~L14 | 5.6 / 2.5 |
| `depth` | 한 블록만 풀어 학습, FT 학습률 4가지 | L13 | 2.3 / 1.0 |
| `cues` | 흑백 무늬 패치, 전체 색조, 전체 줄무늬 | — | 2.3 / 1.0 |
| `fixcues` | 고치는 방법이 다른 단서(무늬·색조·줄무늬)에서도 듣는가: head 재학습(DFR), Group DRO, JTT. 고친 무늬 모델의 설명 지도 | L13 | 2.7 / 1.2 |
| `vit` | DeiT-S/16, DINO ViT-S/16, CLIP ViT-B/32 (dM 분해용 특징, IG 256단계 포함) | L12 | 8.9 / 4.0 |
| `extra` | SimCLR로 더 학습한 뒤 LP | L13 | 1.4 / 0.6 |

합계는 5070에서 약 35시간, 5090에서 약 15시간으로 추정합니다. 단계는 위 순서로 돌고, `analyze`와 `fixes`는 `base`·`cells`가, `fixcues`는 `cues`가 끝나 있어야 합니다. `depth`·`cues`·`vit`·`extra`는 독립이라 다른 GPU에서 따로 돌려도 됩니다.

## 나눠 돌리기

체크포인트를 주고받지 않아도 되도록, 서로 의존하지 않게 둘로 나눴습니다. 시간은 RTX 5070 기준 추정입니다.

| 담당 | 단계 | 추정 시간 | 비고 |
|---|---|---|---|
| A: RTX 5070 (12GB) | `depth` → `cues` | 약 4.5시간 (오차를 넣어도 6시간 안) | ResNet-18만 씁니다. 둘 다 ImageNet 가중치에서 시작해 `base`가 필요 없습니다. |
| B: 연구실 GPU | `base` → `cells` → `analyze` → `fixes` → `vit` → `extra` | 5070 기준 약 27시간, 4090급이면 약 14시간 | `analyze`와 `fixes`가 `base`·`cells`의 체크포인트를 씁니다. `vit`·`extra`는 독립이라 GPU가 하나 더 있으면 따로 돌려도 됩니다. |

```bash
git clone https://github.com/JunaPark831/shortcut-xai-experiments && cd shortcut-xai-experiments
bash setup.sh

# A (12GB 카드라 CHUNK를 줄입니다)
CHUNK=128 python run.py depth cues --smoke
CHUNK=128 python run.py depth cues > run.log 2>&1

# B
python run.py base cells analyze fixes vit extra --smoke
python run.py base cells analyze fixes vit extra > run.log 2>&1
# B, GPU가 둘이면: 한쪽은 base cells analyze fixes, 다른 쪽은 vit extra
```

### A 추가 몫: `fixcues` (12/8 밤 추가)

`fixes`는 색 패치에서만 고치는 방법을 돌립니다. 그 방법이 색 패치에만 통하는 요령이 아닌지 보려고, `cues`에서 학습한 세 단서 모델(p=.99, seed 3개)에 같은 방법을 적용합니다. RTX 5070에서 약 2시간 40분으로 추정합니다.

| 종류 | 실행 이름 | 내용 |
|---|---|---|
| 사후 수리 | `dfr-{ft,lp}-<단서>-n{10,400}-r0.10` | 몸통은 그대로 두고 head만 균형 검증 자료(클래스당 10장 / 400장)로 다시 맞춤 |
| 단서를 아는 방법 | `ft-gdro-<단서>`, `lp-gdro-<단서>` | Group DRO. checkpoint는 균형 검증으로 고름 |
| 단서를 모르는 방법 | `ft-jtt-<단서>` (재료: `ft-e2-<단서>`) | 2에폭에서 멈춘 모델이 틀린 학습 사진의 가중치를 50배로 |
| 확인 | 위 무늬 모델 3개(seed 0)의 `attrib.npz` | 고친 뒤 설명 지도가 패치를 덜 짚는지. 고치기 전은 `cues`의 `ft-pattern_p0.99_s0` |

```bash
git pull
ls runs/ft-grating_p0.99_s0/best.pt      # cues 단계의 체크포인트가 남아 있어야 합니다. 없으면 python run.py cues 부터
CHUNK=128 python run.py cues fixcues --smoke
CHUNK=128 python run.py fixcues > run_fixcues.log 2>&1
python analyze.py runs
```

고치는 방법의 설정(JTT의 2에폭·50배, Group DRO의 step 0.01)은 색 패치용으로 정한 값 그대로이고 단서별 튜닝은 없습니다.

끝나면 요약 표와 체크포인트를 뺀 결과를 공유합니다.

```bash
python analyze.py runs                               # results/*.csv
tar --exclude='*.pt' -czf runs_결과.tar.gz runs results   # 체크포인트 제외
```

## 결과물

`runs/<이름>/`에 실행마다 저장됩니다. 이름은 `<종류>_p<학습 p>_s<seed>`입니다.

- `config.json`, `log.json`(에폭별 정확도·따라가기), `best.pt`, `done.json`
- `test_logits.npz`: 테스트 전체의 match / wrong / none logit, 2,000장의 10색 전부, 패치를 지우는 방법 3가지, 마지막 층 특징과 head 가중치(dM = v·dh 분해용)
- `attrib.npz`: 방법별 패치 안 기여·precision·recall, deletion·insertion 곡선, 28×28 지도
- `dissect.npz`, `adv.npz`, `dose.npz`, `knn.npz`, `detect.npz`, `sanity.npz`

## 읽을 때 주의할 점

- 고치기 방법은 간단한 구현을 기본 설정 한 벌로만 돌립니다. 방법별 튜닝이 없으므로 같은 조건에서의 비교로만 읽어야 합니다.
- DFR과 층별 재학습은 검증 5,000장을 씁니다(4,000장 학습, 1,000장 선택). 테스트 10,000장은 어떤 선택에도 쓰지 않습니다.
- bias 라벨을 아는 방법은 균형 검증(p=.10 규칙)으로 checkpoint를 고르고, 나머지는 학습과 같은 p의 검증으로 고릅니다.
- ViT 학습은 AdamW, head 1e-3, FT backbone 3e-5입니다. 에폭 수(LP 15 / FT 10)와 weight decay(0.05)는 임의로 둔 값입니다.
- paired IG와 dM 분해는 보고서의 설명을 보고 새로 구현한 것입니다. 원 구현과 정의가 같은지는 아직 대조하지 않았습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `common.py` | 원 저장소의 데이터·분할·패치·증강 (그대로) |
| `xp.py` | 단서 4종, 모델, 학습 1회(`fit`), 평가(`evaluate`) |
| `fixes.py` | DFR, SimCLR, CLIP zero-shot |
| `attrib.py` | 설명 방법들과 채점, sanity check. `attrib.demo()`는 답을 아는 선형 모델로 하는 자기검사 |
| `probe.py` | 채널별 패치 탐지, 공격, 반응 곡선, kNN, 충돌 표본 탐지 |
| `run.py` | 단계 정의와 실행 |
| `lp_remove.py` | 얼린 ImageNet 특징에서 네 단서의 방향을 찾아 빼고 head만 다시 학습 (GPU 없이 맥에서 약 10분). 결과는 `runs_lp_remove/results.json` |
| `unit_ablate.py` | 마지막 층 앞 유닛 512개 중 단서 쪽으로 미는 유닛을 찾아 끄고 다시 채점 (GPU·학습 없이 numpy만). 결과는 `runs_unit_ablate/results.json` |
| `analyze.py` | 결과 요약 표 |
| `figures/make_figs.py` | 발표 그래프를 결과 파일(csv·json·npz)에서 직접 그린다. 인자는 파일 머리말 참고 |
| `figures/make_maps.py` | 수정 전후 모델의 실제 attribution map 그림 (저장된 `attrib.npz`를 읽는다) |
| `figures/make_pics.py` | 발표용 그림 자료: 실제 입력 사진, patch 색을 바꿨을 때 세 모델의 답, LP·FT·Scratch와 method별 attribution map (저장된 결과만 읽는다) |
| `figures/make_attn.py` | Frozen DeiT-S(LP의 backbone)의 CLS attention map과 attention rollout, block별·token 위치별 attention score 그래프. 공개 pretrained weight를 받아 사진 200장을 한 번 통과시킨다 (학습 없음). 학습된 FT 가중치가 없어 LP만 그린다 |
