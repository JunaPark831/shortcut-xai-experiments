# shortcut-xai-experiments

"Does Freezing Pretrained Features Mitigate Shortcut Learning?" 프로젝트의 추가 실험 코드입니다.
[H-Jae/frozen-features-shortcut](https://github.com/H-Jae/frozen-features-shortcut)(commit 26217cf)의 데이터·분할·패치·학습 설정을 그대로 쓰고, 그 위에 강의 L04~L14의 방법을 얹었습니다. `common.py`는 그 저장소의 파일을 그대로 가져온 것입니다.

## 지금 상태 (2026-12-08)

- 모든 단계를 수십 장짜리 축소판으로 CPU에서 한 번씩 통과시켰습니다(오류 0).
- **GPU 본 실행은 아직 한 번도 하지 않았습니다.** bf16·CUDA 경로, 사전학습 가중치와 CLIP 내려받기는 확인 전입니다. 본 실행 전에 반드시 `--smoke`를 먼저 돌려 주세요.
- 아래 시간은 원 저장소의 RTX 5070 실측(LP 104초, FT 177초, Scratch 710초)에서 환산한 추정입니다.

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
| `vit` | DeiT-S/16, DINO ViT-S/16, CLIP ViT-B/32 (dM 분해용 특징, IG 256단계 포함) | L12 | 8.9 / 4.0 |
| `extra` | SimCLR로 더 학습한 뒤 LP | L13 | 1.4 / 0.6 |

합계는 5070에서 약 32시간, 5090에서 약 14시간으로 추정합니다. 단계는 위 순서로 돌고, `fixes`·`depth`·`analyze`는 `base`가 끝나 있어야 합니다. `cues`·`vit`·`extra`는 독립이라 다른 GPU에서 따로 돌려도 됩니다.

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
| `analyze.py` | 결과 요약 표 |
