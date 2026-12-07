"""
run_ctgan.py
- UCI Adult 데이터셋 로드 (1,000 샘플, 11개 속성: 연속형 3 + 범주형 8)
- CTGAN 베이스라인 학습 (epochs=50, batch_size=250)
- 결과 저장: data/adult_real.csv, data/adult_synthetic_ctgan.csv
"""

import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

SEED = 42
N_SAMPLES = 1000

np.random.seed(SEED)

CONTINUOUS_COLS = ["age", "education-num", "hours-per-week"]
CATEGORICAL_COLS = ["workclass", "education", "marital-status", "occupation",
                     "relationship", "race", "sex", "class"]

print("[1] UCI Adult 데이터셋 다운로드 중...")
from sklearn.datasets import fetch_openml

adult = fetch_openml(data_id=1590, as_frame=True)  # OpenML "adult" (Census Income)
df = adult.frame.copy()

# 타깃 컬럼명을 'class'로 통일
target_name = adult.target.name if hasattr(adult, "target") and adult.target is not None else None
if "class" not in df.columns and target_name is not None:
    df = df.rename(columns={target_name: "class"})

missing = [c for c in CONTINUOUS_COLS + CATEGORICAL_COLS if c not in df.columns]
if missing:
    raise ValueError(f"다음 컬럼을 데이터셋에서 찾을 수 없습니다: {missing}. "
                      f"실제 컬럼명: {list(df.columns)}")

df = df[CONTINUOUS_COLS + CATEGORICAL_COLS].dropna().reset_index(drop=True)

print(f"    전처리 후 전체 {len(df)}개 중 {N_SAMPLES}개 샘플링 (seed={SEED})")
df = df.sample(n=N_SAMPLES, random_state=SEED).reset_index(drop=True)

for col in CONTINUOUS_COLS:
    df[col] = df[col].astype(float)
for col in CATEGORICAL_COLS:
    df[col] = df[col].astype(str)

df.to_csv("data/adult_real.csv", index=False)
print("    -> data/adult_real.csv 저장 완료 (shape:", df.shape, ")")

print("[2] CTGAN 베이스라인 학습 중 (epochs=50, batch_size=250)...")
from ctgan import CTGAN

ctgan = CTGAN(epochs=50, batch_size=250, verbose=True)
ctgan.fit(df, discrete_columns=CATEGORICAL_COLS)

synthetic = ctgan.sample(N_SAMPLES)
synthetic = synthetic[CONTINUOUS_COLS + CATEGORICAL_COLS]
synthetic.to_csv("data/adult_synthetic_ctgan.csv", index=False)
print("    -> data/adult_synthetic_ctgan.csv 저장 완료 (shape:", synthetic.shape, ")")

print("\n완료. 다음 단계: ca_train_proposed.py 실행")