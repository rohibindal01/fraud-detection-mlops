# %% [markdown]
# # 01 — Exploratory Data Analysis
# **Credit Card Fraud Detection**
# 
# Dataset: [Kaggle — ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
# - 284,807 transactions over 2 days
# - 492 frauds (0.172%)
# - Features V1–V28: PCA-anonymised behavioural signals

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
df = pd.read_csv("../data/creditcard.csv")
print(df.shape)
df.head()

# %% [markdown]
# ## Class Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

counts = df["Class"].value_counts()
axes[0].bar(["Legitimate", "Fraud"], counts.values, color=["steelblue", "tomato"])
axes[0].set_title("Raw Class Counts")
axes[0].set_ylabel("Count")

axes[1].pie(counts.values, labels=["Legitimate (99.83%)", "Fraud (0.17%)"],
            colors=["steelblue", "tomato"], autopct="%1.3f%%", startangle=90)
axes[1].set_title("Class Proportion")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Transaction Amount Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

for label, color, name in [(0, "steelblue", "Legitimate"), (1, "tomato", "Fraud")]:
    subset = df[df["Class"] == label]["Amount"]
    axes[0].hist(subset, bins=50, alpha=0.6, color=color, label=name, density=True)
    axes[1].hist(np.log1p(subset), bins=50, alpha=0.6, color=color, label=name, density=True)

axes[0].set_title("Amount Distribution")
axes[0].set_xlabel("Amount ($)")
axes[0].legend()

axes[1].set_title("log(1 + Amount) Distribution")
axes[1].set_xlabel("log(1 + Amount)")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Temporal Pattern: Fraud by Hour

# %%
df["hour"] = (df["Time"] // 3600) % 24

hourly = df.groupby(["hour", "Class"]).size().unstack(fill_value=0)
hourly.columns = ["Legitimate", "Fraud"]
hourly["fraud_rate"] = hourly["Fraud"] / (hourly["Legitimate"] + hourly["Fraud"])

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(hourly.index, hourly["fraud_rate"] * 100, color="tomato", alpha=0.8)
ax.set_xlabel("Hour of Day (UTC)")
ax.set_ylabel("Fraud Rate (%)")
ax.set_title("Fraud Rate by Hour of Day")
ax.set_xticks(range(0, 24))
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Correlation Heatmap (V-features vs Class)

# %%
v_cols = [f"V{i}" for i in range(1, 15)] + ["Amount", "Class"]
corr = df[v_cols].corr()["Class"].drop("Class").sort_values()

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["tomato" if x < 0 else "steelblue" for x in corr.values]
ax.barh(corr.index, corr.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlation with Fraud Label")
ax.set_xlabel("Pearson Correlation")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Key Insights
# 
# | Observation | Implication |
# |---|---|
# | Fraud peaks at hours 0–4 (night) | Add `is_night` binary feature |
# | Fraud amounts skew smaller than legitimate | Amount z-score is discriminative |
# | V4, V11, V14, V17 most correlated with fraud | Prioritise these in SHAP analysis |
# | Severe imbalance (0.17%) | Must use SMOTE + weighted loss |
