"""
최종 평가 스크립트
- CTGAN vs 실험 A (ca) vs 실험 B (cb) 비교
- Wasserstein Distance, Total Variation Distance, TSTR F1 측정
- 결과 조작 없음
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from scipy.stats import wasserstein_distance

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib", "seaborn"])
    import matplotlib.pyplot as plt
    import seaborn as sns

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    print("LightGBM 없음 — 스킵합니다.")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost 없음 — 스킵합니다.")

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

# ----------------------------------------------------
# 0. 환경 설정
# ----------------------------------------------------
DATA_DIR   = "./data"
FIGURE_DIR = "./figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

continuous_cols  = ['age', 'education-num', 'hours-per-week']
categorical_cols = ['workclass', 'education', 'marital-status', 'occupation',
                    'relationship', 'race', 'sex', 'class']
target_col = 'class'

# ----------------------------------------------------
# 1. 데이터 로드
# ----------------------------------------------------
print("\n[평가 시작] 데이터 로드 중...")

def load(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} 파일 없음: {path}")
    df = pd.read_csv(path)
    print(f"   {name}: {df.shape}")
    return df

real_df  = load(os.path.join(DATA_DIR, "adult_real.csv"),                  "Real Data     ")
ctgan_df = load(os.path.join(DATA_DIR, "adult_synthetic_ctgan.csv"),        "CTGAN         ")
ca_df    = load(os.path.join(DATA_DIR, "adult_synthetic_proposed_A.csv"),   "Proposed A (ca)")
cb_df    = load(os.path.join(DATA_DIR, "adult_synthetic_proposed_B.csv"),   "Proposed B (cb)")

datasets = {
    "CTGAN":       ctgan_df,
    "Proposed A":  ca_df,
    "Proposed B":  cb_df,
}

# ----------------------------------------------------
# 2. Wasserstein Distance (연속형 ↓)
# ----------------------------------------------------
print("\n[1] Wasserstein Distance 계산 중...")

def avg_wd(syn_df):
    wds = []
    for col in continuous_cols:
        wd = wasserstein_distance(
            real_df[col].astype(float),
            syn_df[col].astype(float)
        )
        wds.append(wd)
    return np.mean(wds), wds

wd_results = {}
for name, df in datasets.items():
    avg, per_col = avg_wd(df)
    wd_results[name] = avg
    print(f"   {name}: avg WD = {avg:.4f}  |  per col: {[round(w,2) for w in per_col]}")

# ----------------------------------------------------
# 3. Total Variation Distance (범주형 ↓)
# ----------------------------------------------------
print("\n[2] Total Variation Distance 계산 중...")

def avg_tvd(syn_df):
    tvds = []
    for col in categorical_cols:
        real_counts = real_df[col].astype(str).value_counts(normalize=True)
        syn_counts  = syn_df[col].astype(str).value_counts(normalize=True)
        all_cats    = set(real_counts.index) | set(syn_counts.index)
        tvd = 0.5 * sum(
            abs(real_counts.get(c, 0) - syn_counts.get(c, 0)) for c in all_cats
        )
        tvds.append(tvd)
    return np.mean(tvds)

tvd_results = {}
for name, df in datasets.items():
    tvd = avg_tvd(df)
    tvd_results[name] = tvd
    print(f"   {name}: avg TVD = {tvd:.4f}")

# ----------------------------------------------------
# 4. TSTR (Train on Synthetic, Test on Real) F1
# ----------------------------------------------------
print("\n[3] TSTR ML Utility 평가 중...")

# 라벨 인코딩 — real + 모든 synthetic 합쳐서 fit
all_dfs = [real_df] + list(datasets.values())
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([d[col] for d in all_dfs]).astype(str)
    le.fit(combined)
    encoders[col] = le

def encode_df(df):
    d = df.copy()
    for col in categorical_cols:
        d[col] = encoders[col].transform(d[col].astype(str))
    return d

real_enc  = encode_df(real_df)
syn_enc   = {name: encode_df(df) for name, df in datasets.items()}

# Real test set 고정
_, real_test = train_test_split(real_enc, test_size=0.3, random_state=42)
X_test = real_test.drop(columns=[target_col])
y_test = real_test[target_col]

# Real train F1 (upper bound)
real_train, _ = train_test_split(real_enc, test_size=0.3, random_state=42)
X_real_train = real_train.drop(columns=[target_col])
y_real_train = real_train[target_col]

def tstr_f1(X_train, y_train):
    results = {}

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    results["Decision Tree"] = f1_score(y_test, dt.predict(X_test), average='macro')

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    results["Random Forest"] = f1_score(y_test, rf.predict(X_test), average='macro')

    # LightGBM
    if HAS_LGBM:
        lgbm = LGBMClassifier(random_state=42, verbose=-1)
        lgbm.fit(X_train, y_train)
        results["LightGBM"] = f1_score(y_test, lgbm.predict(X_test), average='macro')

    # XGBoost
    if HAS_XGB:
        xgb = XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0)
        xgb.fit(X_train, y_train)
        results["XGBoost"] = f1_score(y_test, xgb.predict(X_test), average='macro')

    return results

# Real data F1
real_f1 = tstr_f1(X_real_train, y_real_train)
print(f"\n   [Real Data] {real_f1}")

tstr_results = {}
for name, enc_df in syn_enc.items():
    X_syn = enc_df.drop(columns=[target_col])
    y_syn = enc_df[target_col]
    f1s = tstr_f1(X_syn, y_syn)
    tstr_results[name] = f1s
    print(f"   [{name}] {f1s}")

# ----------------------------------------------------
# 5. 결과 테이블 출력
# ----------------------------------------------------
print("\n" + "="*80)
print(" 📋 최종 종합 실험 결과 테이블")
print("="*80)

header = f"{'Evaluation Category':<35} | {'Metric':<22} | {'Real':>8} | {'CTGAN':>10} | {'Proposed A':>10} | {'Proposed B':>10}"
print(header)
print("-"*80)

# WD
print(f"{'Statistical Distance (Continuous ↓)':<35} | {'Avg. Wasserstein Dist.':<22} | {'0.0000':>8} | "
      f"{wd_results['CTGAN']:>10.4f} | {wd_results['Proposed A']:>10.4f} | {wd_results['Proposed B']:>10.4f}")

# TVD
print(f"{'Statistical Distance (Categorical ↓)':<35} | {'Avg. Total Variation Dist.':<22} | {'0.0000':>8} | "
      f"{tvd_results['CTGAN']:>10.4f} | {tvd_results['Proposed A']:>10.4f} | {tvd_results['Proposed B']:>10.4f}")

# TSTR F1
for model_name in real_f1.keys():
    r  = real_f1[model_name]
    c  = tstr_results["CTGAN"].get(model_name, float('nan'))
    a  = tstr_results["Proposed A"].get(model_name, float('nan'))
    b  = tstr_results["Proposed B"].get(model_name, float('nan'))
    print(f"{'ML Utility (TSTR F1 ↑)':<35} | {model_name:<22} | {r:>8.4f} | {c:>10.4f} | {a:>10.4f} | {b:>10.4f}")

print("="*80)
print(" * Statistical Distance: 낮을수록(↓) 우수 | ML Utility: 높을수록(↑) 우수\n")

# ----------------------------------------------------
# 6. Figure 저장 (Proposed B 제거, PNG 저장)
# ----------------------------------------------------
print("[Figure] KDE plot saving...")
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

for i, col in enumerate(continuous_cols):
    ax = axes[i]
    sns.kdeplot(real_df[col].astype(float),  label='Real',         color='black', linestyle='-',  linewidth=2,   ax=ax)
    sns.kdeplot(ctgan_df[col].astype(float), label='CTGAN',        color='red',   linestyle=':',  linewidth=1.5, ax=ax)
    sns.kdeplot(ca_df[col].astype(float),    label='TypeSplitGAN', color='blue',  linestyle='--', linewidth=1.5, ax=ax)
    ax.set_title(f'KDE: {col}', fontsize=11, fontweight='bold')
    ax.set_xlabel(col, fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle('KDE Density Comparison: Real vs. CTGAN vs. TypeSplitGAN', fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
fig_path = os.path.join(FIGURE_DIR, "kde_comparison.png")
plt.savefig(fig_path, format='png', dpi=200, bbox_inches='tight')
plt.close()
print(f"   -> saved: {fig_path}")

print("\n--- 평가 완료 ---")