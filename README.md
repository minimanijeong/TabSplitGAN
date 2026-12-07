# TabSplitGAN

**Decomposed Adversarial Learning for Tabular Data: A Column-wise Progressive Generation Approach**
정형 데이터의 분해된 적대적 학습: 컬럼별 점진적 생성 접근법 (석사 학위논문, 2026)

연속형 변수와 범주형 변수를 하나의 네트워크에서 함께 학습하는 CTGAN의 한계를 보완하기 위해, 두 유형의 생성·판별 경로를 분리한 GAN 모델입니다.

## 핵심 아이디어

- **Type-split 구조**: 연속형(`G_cont`/`D_cont`)과 범주형(`G_disc`/`D_disc`)에 전용 생성기·판별기를 둡니다. 결합분포를 `P(C) · P(D | C)`로 나눠, 연속형을 먼저 생성한 뒤 그 결과를 범주형 생성의 조건으로 넘깁니다.
- **범주형 생성기 사전 학습**: 본 학습 전에 50 epoch 동안 `G_disc`가 범주형 분포만 먼저 학습해, 학습 초기의 의미 없는 연속형 조건에 흔들리지 않게 합니다.
- **WGAN-GP**: 두 경로 모두에 적용하고, gradient penalty를 경로별로 따로 계산합니다.

## 결과 (UCI Adult, 1,000행 · 11개 변수, seed 42)

| 지표 | CTGAN | TabSplitGAN |
|---|---:|---:|
| 평균 Wasserstein 거리 (↓) | 4.9244 | **1.8916** |
| 평균 Total Variation Distance (↓) | 0.0460 | **0.0364** |
| TSTR Macro F1 – Decision Tree (↑) | 0.5183 | **0.6349** |
| TSTR Macro F1 – Random Forest (↑) | 0.4350 | **0.6847** |
| TSTR Macro F1 – LightGBM (↑) | 0.4771 | **0.6821** |
| TSTR Macro F1 – XGBoost (↑) | 0.4846 | **0.6420** |

TSTR: 합성 데이터로 학습하고 실제 데이터(30% hold-out)로 평가.

![KDE 비교](figures/kde_comparison.png)

`age`, `hours-per-week`는 실제 분포에 더 가까워졌지만 `education-num`은 CTGAN이 더 잘 재현했습니다. 후속 연구로 연속형 생성기에 mode-specific normalization을 결합하는 방향을 검토하고 있습니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `run_ctgan.py` | UCI Adult에서 1,000개 샘플 추출 후 CTGAN 베이스라인 학습 (epochs 50, batch 250) |
| `ca_train_proposed.py` | **TabSplitGAN** (연속형 → 범주형 순서, 범주형 사전 학습 50 epoch + 본 학습 300 epoch) |
| `cb_train_proposed.py` | 비교 실험: 생성 순서를 반대로(범주형 → 연속형) 한 변형 |
| `evaluate_results.py` | Wasserstein 거리, TVD, TSTR F1 계산 및 KDE 그림 저장 |

## 실행 방법

```bash
pip install -r requirements.txt
python run_ctgan.py          # UCI Adult 다운로드 → 1,000행 샘플(data/adult_real.csv) + CTGAN 합성 데이터 생성
python ca_train_proposed.py  # TabSplitGAN 학습 및 합성 데이터 생성
python cb_train_proposed.py  # 순서 반대 변형 (비교용)
python evaluate_results.py   # 평가 지표 출력, figures/ 폴더에 KDE 저장
```

## 학습 설정

noise 128 · hidden 256×2 · batch 500 · Adam(lr 1e-4, β=(0.0, 0.9)) · λ_GP 10 · n_critic 5 · CPU 환경

## Author

송민정 · minimani.jeong@gmail.com
