"""
Sleep Disorder and Stress Management Using Python
-------------------------------------------------
Project flow:
Data Collection -> Data Cleaning -> Data Analysis -> Visualization
-> Stress/Sleep Analysis -> Result

Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

Run:  python sleep_stress_model.py
To use your own survey data, save it as 'sleep_stress_data.csv' with the
columns listed in FEATURES + 'stress_score' and the script will load it.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

FEATURES = ["sleep_hours", "study_hours", "screen_time",
            "physical_activity", "caffeine_cups", "sleep_latency_min"]
LEVELS = ["Low", "Medium", "High"]


# ---------------------------------------------------------------- 1. DATA COLLECTION
def generate_sample_data(n=500, seed=42):
    """Creates a realistic sample dataset (use real survey data when available)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 26, n),
        "sleep_hours": rng.normal(6.5, 1.3, n).clip(3, 10),
        "study_hours": rng.normal(4.5, 2.0, n).clip(0, 12),
        "screen_time": rng.normal(5.5, 2.2, n).clip(1, 14),          # hours/day
        "physical_activity": rng.normal(3.0, 2.0, n).clip(0, 10),    # hours/week
        "caffeine_cups": rng.poisson(2, n).clip(0, 8),
        "sleep_latency_min": rng.normal(30, 15, n).clip(5, 90),      # time to fall asleep
    })
    # Stress score (0-100) driven by lifestyle factors + noise
    df["stress_score"] = (
        50
        - 6.0 * (df["sleep_hours"] - 7)
        + 2.0 * (df["study_hours"] - 4)
        + 1.8 * (df["screen_time"] - 5)
        - 1.5 * (df["physical_activity"] - 3)
        + 1.5 * df["caffeine_cups"]
        + 0.25 * (df["sleep_latency_min"] - 30)
        + rng.normal(0, 6, n)
    ).clip(0, 100)
    # Inject a few missing values to demonstrate cleaning
    for col in ["screen_time", "study_hours"]:
        df.loc[rng.choice(n, 8, replace=False), col] = np.nan
    return df


def load_data():
    if os.path.exists("sleep_stress_data.csv"):
        print("Loaded your dataset: sleep_stress_data.csv")
        return pd.read_csv("sleep_stress_data.csv")
    print("No CSV found -> using generated sample data.")
    return generate_sample_data()


# ---------------------------------------------------------------- 2. DATA CLEANING
def clean_data(df):
    df = df.drop_duplicates().copy()
    for col in FEATURES + ["stress_score"]:
        df[col] = df[col].fillna(df[col].median())
    # Stress level label
    df["stress_level"] = pd.cut(df["stress_score"], bins=[-1, 40, 60, 101],
                                labels=LEVELS)
    # Sleep quality category (hours-based) and possible-insomnia flag
    df["sleep_category"] = pd.cut(df["sleep_hours"], bins=[0, 5, 7, 12],
                                  labels=["Poor (<5h)", "Fair (5-7h)", "Good (7h+)"])
    df["insomnia_risk"] = ((df["sleep_hours"] < 6) &
                           (df["sleep_latency_min"] > 30)).astype(int)
    return df


# ---------------------------------------------------------------- 3. DATA ANALYSIS
def analyse(df):
    print("\n=== DATASET SUMMARY ===")
    print(df[FEATURES + ["stress_score"]].describe().round(2))

    print("\n=== STRESS LEVEL DISTRIBUTION ===")
    print(df["stress_level"].value_counts().reindex(LEVELS))

    print("\n=== AVERAGE SLEEP BY STRESS LEVEL ===")
    print(df.groupby("stress_level", observed=True)["sleep_hours"].mean().round(2))

    print(f"\nPossible insomnia risk: {df['insomnia_risk'].mean() * 100:.1f}% of respondents")

    corr = df[FEATURES + ["stress_score"]].corr()["stress_score"].drop("stress_score")
    print("\n=== CORRELATION WITH STRESS SCORE ===")
    print(corr.sort_values().round(3))
    return corr


# ---------------------------------------------------------------- 4. VISUALIZATION
def visualise(df, corr):
    # 1) Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[FEATURES + ["stress_score"]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/1_correlation_heatmap.png", dpi=150); plt.close()

    # 2) Sleep vs stress scatter
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="sleep_hours", y="stress_score",
                    hue="stress_level", hue_order=LEVELS,
                    palette=["green", "orange", "red"], alpha=0.7)
    sns.regplot(data=df, x="sleep_hours", y="stress_score", scatter=False, color="black")
    plt.title("Sleep Duration vs Stress Score")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/2_sleep_vs_stress.png", dpi=150); plt.close()

    # 3) Stress level distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="stress_level", order=LEVELS,
                  palette=["green", "orange", "red"], hue="stress_level", legend=False)
    plt.title("Stress Level Distribution")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/3_stress_distribution.png", dpi=150); plt.close()

    # 4) Screen time by stress level
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="stress_level", y="screen_time", order=LEVELS,
                hue="stress_level", palette=["green", "orange", "red"], legend=False)
    plt.title("Screen Time by Stress Level")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/4_screen_time_by_stress.png", dpi=150); plt.close()

    # 5) Stress by sleep category
    plt.figure(figsize=(7, 4))
    sns.barplot(data=df, x="sleep_category", y="stress_score",
                hue="sleep_category", legend=False)
    plt.title("Average Stress by Sleep Category")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/5_stress_by_sleep_category.png", dpi=150); plt.close()

    # 6) Correlation bar chart
    plt.figure(figsize=(7, 4))
    corr.sort_values().plot(kind="barh", color="steelblue")
    plt.title("Factors Correlated with Stress Score")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/6_factor_correlation.png", dpi=150); plt.close()
    print(f"\nCharts saved in '{OUT_DIR}/'")


# ---------------------------------------------------------------- 5. MACHINE LEARNING
def train_models(df):
    X, y = df[FEATURES], df["stress_level"].astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=42, stratify=y)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    best_name, best_model, best_acc = None, None, 0
    print("\n=== MODEL COMPARISON ===")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        cv = cross_val_score(model, X, y, cv=5).mean()
        print(f"{name:20s} test accuracy: {acc:.3f} | 5-fold CV: {cv:.3f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"\nBest model: {best_name}")
    pred = best_model.predict(X_te)
    print(classification_report(y_te, pred))

    cm = confusion_matrix(y_te, pred, labels=LEVELS)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LEVELS, yticklabels=LEVELS)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/7_confusion_matrix.png", dpi=150); plt.close()

    # Feature importance from random forest
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(7, 4))
    imp.plot(kind="barh", color="teal")
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/8_feature_importance.png", dpi=150); plt.close()
    return best_model


# ---------------------------------------------------------------- 6. RESULT / ADVICE
TIPS = {
    "sleep_hours": "Aim for 7-9 hours of sleep with a fixed sleep/wake time.",
    "study_hours": "Plan a timetable and take short breaks during study.",
    "screen_time": "Reduce screen time, especially 1 hour before bed.",
    "physical_activity": "Add regular exercise (walking, yoga, sports).",
    "caffeine_cups": "Avoid caffeine in the evening.",
    "sleep_latency_min": "Try deep breathing or meditation before bed.",
}


def advise(sleep_hours, study_hours, screen_time, physical_activity,
           caffeine_cups, sleep_latency_min, model=None):
    """Predict stress level and print personalised stress-management tips."""
    row = pd.DataFrame([[sleep_hours, study_hours, screen_time,
                         physical_activity, caffeine_cups, sleep_latency_min]],
                       columns=FEATURES)
    level = model.predict(row)[0]
    print(f"\nPredicted stress level: {level.upper()}")
    tips = []
    if sleep_hours < 7: tips.append(TIPS["sleep_hours"])
    if study_hours > 6: tips.append(TIPS["study_hours"])
    if screen_time > 6: tips.append(TIPS["screen_time"])
    if physical_activity < 2: tips.append(TIPS["physical_activity"])
    if caffeine_cups > 3: tips.append(TIPS["caffeine_cups"])
    if sleep_latency_min > 30: tips.append(TIPS["sleep_latency_min"])
    if sleep_hours < 6 and sleep_latency_min > 30:
        tips.append("Possible insomnia pattern - consider consulting a doctor if it persists.")
    print("Suggestions:" if tips else "Your habits look healthy. Keep it up!")
    for t in tips:
        print(" -", t)
    return level


# ---------------------------------------------------------------- MAIN
if __name__ == "__main__":
    data = clean_data(load_data())
    data.to_csv(f"{OUT_DIR}/cleaned_data.csv", index=False)
    correlations = analyse(data)
    visualise(data, correlations)
    model = train_models(data)

    print("\n=== SAMPLE PREDICTION ===")
    advise(sleep_hours=4.5, study_hours=8, screen_time=9,
           physical_activity=0.5, caffeine_cups=5, sleep_latency_min=50, model=model)

    # Interactive mode (uncomment to let a user type their own habits)
    # print("\nEnter your daily habits:")
    # vals = [float(input(f"{f}: ")) for f in FEATURES]
    # advise(*vals, model=model)
