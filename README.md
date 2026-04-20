# 🎓 EduPredict — Student Grade Prediction

> **MCA Machine Learning Project**  
> An end-to-end ML system that predicts a student's final grade using academic and behavioral features.

---

## 📋 Project Overview

| Property       | Details                              |
|---------------|--------------------------------------|
| **Type**       | Supervised Classification             |
| **Target**     | Final Grade (A / B / C / D / F)      |
| **Algorithm**  | Random Forest / Gradient Boosting    |
| **Dataset**    | 1000 synthetic student records        |
| **Interface**  | Flask Web Application                 |

---

## 🛠️ Tech Stack

- **Language**: Python 3.8+
- **ML Library**: scikit-learn
- **Web Framework**: Flask
- **Visualization**: Matplotlib, Seaborn
- **Frontend**: HTML5, CSS3, Vanilla JS

---

## 📁 Project Structure

```
student_grade_prediction/
│
├── generate_dataset.py       # Step 1 — generate synthetic CSV data
├── train_model.py            # Step 2 — train & evaluate ML models
├── app.py                    # Step 3 — launch Flask web app
│
├── student_data.csv          # Generated dataset (after step 1)
├── model.pkl                 # Saved best model (after step 2)
├── label_encoder.pkl         # Label encoder (after step 2)
│
├── templates/
│   └── index.html            # Web UI (Predictor + Charts + Report)
│
├── static/
│   ├── report.json           # Model evaluation summary
│   └── charts/               # Auto-generated visualization images
│       ├── model_comparison.png
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       ├── grade_distribution.png
│       └── correlation_heatmap.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the dataset
```bash
python generate_dataset.py
```

### 3. Train the model (also generates charts & report)
```bash
python train_model.py
```

### 4. Launch the web app
```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🔢 Features Used

| Feature                      | Type        | Description                          |
|-----------------------------|-------------|--------------------------------------|
| study_hours_per_day          | Continuous  | Daily hours devoted to studying       |
| attendance_percentage        | Continuous  | Class attendance rate (50–100%)       |
| previous_grades              | Continuous  | Average score from prior semesters    |
| sleep_hours                  | Continuous  | Nightly sleep duration                |
| extracurricular_activities   | Ordinal     | Number of extra activities (0–5)      |
| parental_education_level     | Ordinal     | 0=None, 1=HS, 2=Bachelor, 3=Master   |
| internet_access              | Binary      | 1=Yes, 0=No                          |
| part_time_job                | Binary      | 1=Yes, 0=No                          |
| assignments_completed_pct    | Continuous  | % of assignments submitted            |
| motivation_score             | Continuous  | Self-reported motivation (1–10)       |

**Target → grade**: A (≥85), B (≥70), C (≥55), D (≥40), F (<40)

---

## 🤖 ML Models Evaluated

1. **Logistic Regression** — baseline linear classifier
2. **Decision Tree** — interpretable tree-based model
3. **Random Forest** — ensemble of decision trees (usually best)
4. **Gradient Boosting** — sequential boosting ensemble

The best model (by test accuracy) is automatically selected and saved.

---

## 📊 Evaluation Metrics

- **Accuracy** — overall correct predictions
- **Precision / Recall / F1** — per-class performance (classification report)
- **Confusion Matrix** — visualises misclassifications
- **5-Fold Cross-Validation** — robust generalisation estimate
- **Feature Importance** — which factors matter most

---

## 🌐 Web App Pages

| Page          | Description                                         |
|--------------|-----------------------------------------------------|
| **Predictor** | Enter student info → instant grade prediction       |
| **Charts**    | All 5 generated visualizations                      |
| **Evaluation**| Model comparison table + classification report       |

---

## 📝 How to Cite (MCA Submission)

> Student Grade Prediction using Machine Learning — EduPredict  
> Implemented with Python, scikit-learn, Flask | MCA Program  
> Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
