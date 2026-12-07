"""
실험 B: Discrete 먼저 생성 → Continuous 생성 시 Discrete 결과를 조건으로 활용
- DiscreteGenerator / ContinuousGenerator 분리
- DiscreteDiscriminator / ContinuousDiscriminator 분리
- WGAN-GP (Gradient Penalty) 적용
"""

import os
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------------------------------
# 0. 랜덤 시드 고정 (재현성 보장)
# ----------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ----------------------------------------------------
# 0. 환경 설정
# ----------------------------------------------------
DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[실험 B] Using device: {device}")

NOISE_DIM  = 128
BATCH_SIZE = 500
EPOCHS     = 300
LR         = 1e-4
LAMBDA_GP  = 10
N_CRITIC   = 5

# ----------------------------------------------------
# 1. 데이터 로드 및 전처리
# ----------------------------------------------------
print("1. 데이터 로드 및 전처리 중...")
if not os.path.exists(os.path.join(DATA_DIR, "adult_real.csv")):
    raise FileNotFoundError("adult_real.csv 없음. run_ctgan.py 먼저 실행하세요.")

df = pd.read_csv(os.path.join(DATA_DIR, "adult_real.csv"))

continuous_cols  = ["age", "education-num", "hours-per-week"]
categorical_cols = ['workclass', 'education', 'marital-status', 'occupation',
                    'relationship', 'race', 'sex', 'class']

encoders = {}
df_proc = df.copy()
for col in categorical_cols:
    le = LabelEncoder()
    df_proc[col] = le.fit_transform(df_proc[col])
    encoders[col] = le

scaler = MinMaxScaler(feature_range=(-1, 1))
df_proc[continuous_cols] = scaler.fit_transform(df_proc[continuous_cols])

X_cont = torch.tensor(df_proc[continuous_cols].values, dtype=torch.float32).to(device)

X_cat_list = [
    torch.nn.functional.one_hot(
        torch.tensor(df_proc[col].values, dtype=torch.long),
        len(encoders[col].classes_)
    ).float()
    for col in categorical_cols
]
X_cat = torch.cat(X_cat_list, dim=1).to(device)

cont_dim = X_cont.shape[1]
cat_dim  = X_cat.shape[1]
cat_dims = [len(encoders[col].classes_) for col in categorical_cols]

print(f"   cont_dim={cont_dim}, cat_dim={cat_dim}")

# ----------------------------------------------------
# 2. 네트워크 정의
# ----------------------------------------------------

class DiscreteGenerator(nn.Module):
    """노이즈 → 범주형 컬럼 생성 (실험 B에서 먼저 실행)"""
    def __init__(self, noise_dim, cat_dims):
        super().__init__()
        self.cat_dims = cat_dims

        self.shared = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([
            nn.Linear(256, d) for d in cat_dims
        ])

    def forward(self, z):
        h = self.shared(z)
        out = torch.cat([
            torch.softmax(head(h), dim=1) for head in self.heads
        ], dim=1)
        return out


class ContinuousGenerator(nn.Module):
    """노이즈 + Discrete 결과(조건) → 연속형 컬럼 생성"""
    def __init__(self, noise_dim, cat_dim, cont_dim):
        super().__init__()
        input_dim = noise_dim + cat_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, cont_dim),
            nn.Tanh()
        )

    def forward(self, z, cat_cond):
        x = torch.cat([z, cat_cond], dim=1)
        return self.net(x)


class DiscreteDiscriminator(nn.Module):
    """범주형 데이터만 판별 (WGAN: Sigmoid 없음)"""
    def __init__(self, cat_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cat_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.net(x)


class ContinuousDiscriminator(nn.Module):
    """연속형 + 범주형(조건) 데이터 판별 (WGAN: Sigmoid 없음)"""
    def __init__(self, cont_dim, cat_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cont_dim + cat_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )
    def forward(self, cont_x, cat_cond):
        x = torch.cat([cont_x, cat_cond], dim=1)
        return self.net(x)


# ----------------------------------------------------
# 3. Gradient Penalty 함수
# ----------------------------------------------------
def gradient_penalty(discriminator, real, fake, device, cond=None):
    """WGAN-GP: 편미분 기반 Lipschitz 조건 강제"""
    alpha = torch.rand(real.size(0), 1, device=device).expand_as(real)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    d_interp = discriminator(interpolated, cond) if cond is not None else discriminator(interpolated)

    gradients = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gp


# ----------------------------------------------------
# 4. 모델 & 옵티마이저 생성
# ----------------------------------------------------
G_disc = DiscreteGenerator(NOISE_DIM, cat_dims).to(device)
G_cont = ContinuousGenerator(NOISE_DIM, cat_dim, cont_dim).to(device)
D_disc = DiscreteDiscriminator(cat_dim).to(device)
D_cont = ContinuousDiscriminator(cont_dim, cat_dim).to(device)

opt_G_disc = optim.Adam(G_disc.parameters(), lr=LR, betas=(0.0, 0.9))
opt_G_cont = optim.Adam(G_cont.parameters(), lr=LR, betas=(0.0, 0.9))
opt_D_disc = optim.Adam(D_disc.parameters(), lr=LR, betas=(0.0, 0.9))
opt_D_cont = optim.Adam(D_cont.parameters(), lr=LR, betas=(0.0, 0.9))

# ----------------------------------------------------
# 5. 학습 루프
# ----------------------------------------------------
print("2. 실험 B 학습 시작 (Discrete 먼저)...")
n_samples = X_cont.shape[0]

for epoch in range(EPOCHS):
    idx       = torch.randint(0, n_samples, (BATCH_SIZE,))
    real_cont = X_cont[idx]
    real_cat  = X_cat[idx]

    # (1) Discriminator 학습 (N_CRITIC 회)
    for _ in range(N_CRITIC):
        z1 = torch.randn(BATCH_SIZE, NOISE_DIM, device=device)
        z2 = torch.randn(BATCH_SIZE, NOISE_DIM, device=device)

        with torch.no_grad():
            fake_cat  = G_disc(z1)
            fake_cont = G_cont(z2, fake_cat)

        opt_D_disc.zero_grad()
        loss_D_disc = (
            -D_disc(real_cat).mean()
            + D_disc(fake_cat.detach()).mean()
            + LAMBDA_GP * gradient_penalty(D_disc, real_cat, fake_cat.detach(), device)
        )
        loss_D_disc.backward()
        opt_D_disc.step()

        opt_D_cont.zero_grad()
        loss_D_cont = (
            -D_cont(real_cont, real_cat).mean()
            + D_cont(fake_cont.detach(), fake_cat.detach()).mean()
            + LAMBDA_GP * gradient_penalty(D_cont, real_cont, fake_cont.detach(), device, cond=real_cat)
        )
        loss_D_cont.backward()
        opt_D_cont.step()

    # (2) Generator 학습
    z1 = torch.randn(BATCH_SIZE, NOISE_DIM, device=device)
    z2 = torch.randn(BATCH_SIZE, NOISE_DIM, device=device)

    fake_cat  = G_disc(z1)
    fake_cont = G_cont(z2, fake_cat)

    opt_G_disc.zero_grad()
    opt_G_cont.zero_grad()

    loss_G = -D_disc(fake_cat).mean() + (-D_cont(fake_cont, fake_cat).mean())
    loss_G.backward()

    opt_G_disc.step()
    opt_G_cont.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"| D_disc: {loss_D_disc.item():.4f} "
              f"| D_cont: {loss_D_cont.item():.4f} "
              f"| G: {loss_G.item():.4f}")

# ----------------------------------------------------
# 6. 데이터 생성 및 저장
# ----------------------------------------------------
print("\n3. 가짜 데이터 생성 및 저장 중...")
G_disc.eval()
G_cont.eval()

with torch.no_grad():
    z1 = torch.randn(len(df), NOISE_DIM, device=device)
    z2 = torch.randn(len(df), NOISE_DIM, device=device)
    gen_cat  = G_disc(z1).cpu().numpy()
    gen_cont = G_cont(z2, G_disc(z1)).cpu().numpy()

synthetic_df = pd.DataFrame()
synthetic_df[continuous_cols] = scaler.inverse_transform(gen_cont)

idx_offset = 0
for i, col in enumerate(categorical_cols):
    d = cat_dims[i]
    onehot = gen_cat[:, idx_offset:idx_offset + d]
    labels = np.argmax(onehot, axis=1)
    synthetic_df[col] = encoders[col].inverse_transform(labels)
    idx_offset += d

synthetic_df = synthetic_df[df.columns]
out_path = os.path.join(DATA_DIR, "adult_synthetic_proposed_B.csv")
synthetic_df.to_csv(out_path, index=False)
print(f" -> 저장 완료: {out_path}")
print("--- 실험 B 완료 ---")