"""
train_model.py
--------------
Trains multiple sklearn classifiers on student data, selects the best,
saves it as model.pkl, and exports evaluation artefacts.

Run:  python train_model.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection   import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing     import LabelEncoder, StandardScaler
from sklearn.pipeline          import Pipeline
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree              import DecisionTreeClassifier
from sklearn.linear_model      import LogisticRegression
from sklearn.metrics           import (accuracy_score, classification_report,
                                        confusion_matrix, ConfusionMatrixDisplay)
import joblib

warnings.filterwarnings("ignore")
os.makedirs("static/charts", exist_ok=True)

# ─── 1. Load data ────────────────────────────────────────────────────────────
print("📂  Loading dataset …")
df = pd.read_csv("student_data.csv")

FEATURES = [
    "study_hours_per_day", "attendance_percentage", "previous_grades",
    "sleep_hours", "extracurricular_activities", "parental_education_level",
    "internet_access", "part_time_job", "assignments_completed_pct",
    "motivation_score"
]
TARGET = "grade"

X = df[FEATURES]
le = LabelEncoder()
y = le.fit_transform(df[TARGET])   # A→0, B→1, C→2, D→3, F→4

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ─── 2. Define models ────────────────────────────────────────────────────────
models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":          DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=150, random_state=42),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, random_state=42),
}

# ─── 3. Train & compare ──────────────────────────────────────────────────────
print("\n🏋️  Training models …\n")
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, pipe.predict(X_test))
    results[name] = {
        "pipeline":   pipe,
        "cv_mean":    cv_scores.mean(),
        "cv_std":     cv_scores.std(),
        "test_acc":   test_acc,
        "report":     classification_report(y_test, pipe.predict(X_test),
                                             target_names=le.classes_)
    }
    print(f"  {name:<25}  CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}"
          f"  Test={test_acc:.3f}")

# ─── 4. Pick best model ──────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["test_acc"])
best      = results[best_name]
print(f"\n🏆  Best model: {best_name}  (test accuracy = {best['test_acc']:.4f})")

# Save artefacts
joblib.dump(best["pipeline"], "model.pkl")
joblib.dump(le,               "label_encoder.pkl")
print("💾  Saved model.pkl and label_encoder.pkl")

# ─── 5. Evaluation report JSON ───────────────────────────────────────────────
report_data = {
    "best_model":   best_name,
    "test_accuracy": round(best["test_acc"] * 100, 2),
    "cv_accuracy":   round(best["cv_mean"] * 100, 2),
    "cv_std":        round(best["cv_std"] * 100, 2),
    "all_models": {
        k: {"cv": round(v["cv_mean"]*100,2), "test": round(v["test_acc"]*100,2)}
        for k, v in results.items()
    },
    "classification_report": best["report"]
}
with open("static/report.json", "w") as f:
    json.dump(report_data, f, indent=2)

# ─── 6. Chart A — Model Comparison ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
names  = list(results.keys())
test_accs = [results[n]["test_acc"]*100 for n in names]
cv_accs   = [results[n]["cv_mean"]*100  for n in names]
x = np.arange(len(names))
w = 0.35
bars1 = ax.bar(x - w/2, cv_accs,   w, label="CV Accuracy",   color="#4F8EF7", alpha=0.85)
bars2 = ax.bar(x + w/2, test_accs, w, label="Test Accuracy",  color="#34C78A", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
ax.set_ylim(0, 110); ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Comparison — CV vs Test Accuracy", fontsize=13, fontweight="bold")
ax.legend()
for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f"{bar.get_height():.1f}%", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig("static/charts/model_comparison.png", dpi=130)
plt.close()
print("📊  Saved model_comparison.png")

# ─── 7. Chart B — Confusion Matrix ───────────────────────────────────────────
y_pred = best["pipeline"].predict(X_test)
cm     = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("static/charts/confusion_matrix.png", dpi=130)
plt.close()
print("📊  Saved confusion_matrix.png")

# ─── 8. Chart C — Feature Importance (RF / GB) ───────────────────────────────
rf_pipe = results.get("Random Forest") or results.get("Gradient Boosting")
if rf_pipe:
    clf_step = rf_pipe["pipeline"].named_steps["clf"]
    importances = clf_step.feature_importances_
    feat_df = pd.DataFrame({"feature": FEATURES, "importance": importances})
    feat_df = feat_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(feat_df["feature"], feat_df["importance"], color="#4F8EF7", alpha=0.85)
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("static/charts/feature_importance.png", dpi=130)
    plt.close()
    print("📊  Saved feature_importance.png")

# ─── 9. Chart D — Grade Distribution ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
grade_counts = df["grade"].value_counts().sort_index()
axes[0].bar(grade_counts.index, grade_counts.values,
            color=["#34C78A","#4F8EF7","#F7C948","#F76B4F","#9B59B6"], alpha=0.85)
axes[0].set_title("Grade Distribution", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Grade"); axes[0].set_ylabel("Count")

axes[1].scatter(df["study_hours_per_day"], df["final_score"],
                c=pd.Categorical(df["grade"]).codes, cmap="viridis", alpha=0.4, s=15)
axes[1].set_xlabel("Study Hours / Day"); axes[1].set_ylabel("Final Score")
axes[1].set_title("Study Hours vs Final Score", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("static/charts/grade_distribution.png", dpi=130)
plt.close()
print("📊  Saved grade_distribution.png")

# ─── 10. Chart E — Correlation Heatmap ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[FEATURES + ["final_score"]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, annot_kws={"size": 8})
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("static/charts/correlation_heatmap.png", dpi=130)
plt.close()
print("📊  Saved correlation_heatmap.png")

print("\n✅  Training complete! Run 'python app.py' to launch the web app.")
