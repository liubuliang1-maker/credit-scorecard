# -*- coding: utf-8 -*-
"""
信用评分卡建模 | Credit Scorecard  (v2:含数据清洗 + 稳健分箱)
=================================================
端到端流程:数据 → 清洗 → 特征分箱(WOE/IV) → 逻辑回归 → 评估(KS/AUC) → 评分卡。
数据集:Kaggle "Give Me Some Credit"(cs-training.csv,目标列 SeriousDlqin2yrs)。

用法:把 cs-training.csv 放到 ./data/ 下,运行:python credit_scorecard.py
没有真实数据时会自动用合成数据跑通。依赖:pip install -r requirements.txt
"""

# %% 0. 配置与导入 -----------------------------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import toad
from toad.transform import Combiner, WOETransformer
from toad.metrics import KS, AUC, KS_bucket
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DATA_PATH = "./data/cs-training.csv"
TARGET = "SeriousDlqin2yrs"
FIG_DIR = "./figures"
os.makedirs(FIG_DIR, exist_ok=True)
RANDOM_STATE = 42


# %% 1. 读取数据(真实优先,缺失则用合成数据兜底) ----------------------------
def load_synthetic(n=20000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(21, 75, n),
        "MonthlyIncome": rng.lognormal(8.6, 0.6, n),
        "DebtRatio": rng.beta(2, 5, n),
        "RevolvingUtilizationOfUnsecuredLines": rng.beta(2, 6, n),
        "NumberOfTime30-59DaysPastDueNotWorse": rng.poisson(0.3, n),
        "NumberOfOpenCreditLinesAndLoans": rng.integers(0, 20, n),
        "NumberOfDependents": rng.integers(0, 5, n),
    })
    logit = (-2.5 + 2.5*df["DebtRatio"] + 1.8*df["RevolvingUtilizationOfUnsecuredLines"]
             + 0.4*df["NumberOfTime30-59DaysPastDueNotWorse"] + 0.02*(50-df["age"])
             - 0.0000008*df["MonthlyIncome"])
    p = 1/(1+np.exp(-logit))
    df[TARGET] = (rng.random(n) < p).astype(int)
    df.loc[df.sample(frac=0.05, random_state=seed).index, "MonthlyIncome"] = np.nan
    return df


if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    print(f"[已加载真实数据] {DATA_PATH}  shape={df.shape}")
else:
    df = load_synthetic()
    print(f"[未找到真实数据,使用合成数据] shape={df.shape}  —— 下载后请将 cs-training.csv 放到 ./data/")


# %% 2. 数据清洗(GMSC 已知问题;也是分箱能否跑通的前提) ----------------------
late_cols = [c for c in ["NumberOfTime30-59DaysPastDueNotWorse",
                         "NumberOfTime60-89DaysPastDueNotWorse",
                         "NumberOfTimes90DaysLate"] if c in df.columns]
# 1) 逾期次数列的哨兵值 96/98(表示"未知")→ 置为缺失
for col in late_cols:
    df.loc[df[col] >= 96, col] = np.nan
# 2) age 的 0 值属异常 → 缺失
if "age" in df.columns:
    df.loc[df["age"] == 0, "age"] = np.nan
# 3) 极端离群值封顶(winsorize 到 99 分位)——这是修复分箱报错的关键
for col in ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio"]:
    if col in df.columns:
        cap = df[col].quantile(0.99)
        df.loc[df[col] > cap, col] = cap
# 4) 缺失值用中位数填充
for col in df.columns:
    if col != TARGET and df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())
print("清洗完成,缺失值已全部处理。")


# %% 3. EDA ------------------------------------------------------------------
print("\n=== 基本信息 ===")
print(df.describe().T.round(2))
print(f"\n违约率 (default rate): {df[TARGET].mean():.3%}")

ax = df[TARGET].value_counts(normalize=True).plot(kind="bar", color=["#1f3a5f", "#b0392b"])
ax.set_title("Target distribution (0 = good, 1 = default)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/target_dist.png", dpi=120); plt.close()


# %% 4. 划分训练 / 测试集 ----------------------------------------------------
train, test = train_test_split(df, test_size=0.25, random_state=RANDOM_STATE, stratify=df[TARGET])
print(f"\ntrain={train.shape}  test={test.shape}")


# %% 5. 特征筛选(缺失率 / IV / 相关性) --------------------------------------
selected, dropped = toad.selection.select(train, target=TARGET, empty=0.7, iv=0.02, corr=0.9, return_drop=True)
print("\n保留特征:", [c for c in selected.columns if c != TARGET])
print("剔除明细:", {k: list(v) for k, v in dropped.items() if len(v)})
print("\nIV 排序:\n", toad.quality(selected, TARGET)[["iv"]].round(4))


# %% 6. 分箱(卡方分箱;若遇极端分布自动回退到决策树分箱,保证稳健) ------------
feat_cols = [c for c in selected.columns if c != TARGET]
combiner = Combiner()
try:
    combiner.fit(selected, y=TARGET, method="chi", min_samples=0.05)
    print("\n分箱:卡方分箱(chi)成功。")
except Exception as e:
    print(f"\n分箱:卡方分箱遇到极端分布({type(e).__name__}),自动改用决策树分箱(dt)。")
    combiner = Combiner()
    combiner.fit(selected, y=TARGET, method="dt", min_samples=0.05, n_bins=8)

# TODO(面试加分):用 toad.plot.bin_plot 检查每个变量坏账率是否单调,不单调用 set_rules 手动合并
train_binned = combiner.transform(selected, labels=False)


# %% 7. WOE + 逻辑回归 -------------------------------------------------------
woe = WOETransformer()
train_woe = woe.fit_transform(train_binned[feat_cols], train_binned[TARGET])
test_binned = combiner.transform(test[feat_cols], labels=False)
test_woe = woe.transform(test_binned)

lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
lr.fit(train_woe, train[TARGET])
train_proba = lr.predict_proba(train_woe)[:, 1]
test_proba = lr.predict_proba(test_woe)[:, 1]


# %% 8. 评估(KS / AUC) -----------------------------------------------------
print("\n=== 模型表现 ===")
print(f"Train  KS={KS(train_proba, train[TARGET]):.3f}  AUC={AUC(train_proba, train[TARGET]):.3f}")
print(f"Test   KS={KS(test_proba, test[TARGET]):.3f}  AUC={AUC(test_proba, test[TARGET]):.3f}")
print("\n=== KS 分箱明细(test) ===")
print(KS_bucket(test_proba, test[TARGET], bucket=10, method="quantile")
      [["min", "max", "bads", "goods", "bad_rate", "ks"]].round(3))


# %% 9. 评分卡 ---------------------------------------------------------------
card = toad.ScoreCard(combiner=combiner, transer=woe, C=0.1, class_weight="balanced",
                      base_score=600, base_odds=35, pdo=50)
card.fit(train_woe, train[TARGET])
print("\n=== 评分卡(每个分箱对应的分值)===")
score_card = card.export(to_frame=True)
print(score_card.round(2).to_string(index=False))
score_card.to_csv("scorecard.csv", index=False, encoding="utf-8-sig")
test_scores = card.predict(test[feat_cols])
print(f"\n测试集评分:均值 {test_scores.mean():.0f},区间 [{test_scores.min():.0f}, {test_scores.max():.0f}]")

# %% 10.(可选)XGBoost 对比 —— 见 requirements 里的说明,取消注释即可
print("\n✅ 全流程完成。把上面的 KS / AUC / 评分卡结果填进 README,再 push 到 GitHub。")
