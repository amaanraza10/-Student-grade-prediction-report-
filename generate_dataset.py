"""
generate_dataset.py
--------------------
Generates a synthetic student performance dataset for training the grade prediction model.
Run this script ONCE before training to create student_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 1000  # number of student records

def generate_dataset(n=N, save_path="student_data.csv"):
    study_hours       = np.random.uniform(1, 10, n)
    attendance        = np.random.uniform(50, 100, n)
    prev_grades       = np.random.uniform(40, 100, n)
    sleep_hours       = np.random.uniform(4, 10, n)
    extra_activities  = np.random.randint(0, 6, n)
    parent_edu        = np.random.randint(0, 4, n)   # 0=none,1=hs,2=bachelor,3=master
    internet_access   = np.random.randint(0, 2, n)
    part_time_job     = np.random.randint(0, 2, n)
    assignments_done  = np.random.uniform(40, 100, n)
    motivation        = np.random.uniform(1, 10, n)

    # Compute score based on weighted factors
    score = (
        study_hours      * 4.5   +
        attendance       * 0.30  +
        prev_grades      * 0.25  +
        sleep_hours      * 1.2   +
        extra_activities * 0.8   +
        parent_edu       * 1.5   +
        internet_access  * 2.0   -
        part_time_job    * 3.0   +
        assignments_done * 0.20  +
        motivation       * 2.0   +
        np.random.normal(0, 4, n)  # noise
    )

    # Normalise to 0–100
    score = (score - score.min()) / (score.max() - score.min()) * 100
    score = np.clip(score, 0, 100)

    def grade_label(s):
        if s >= 85: return "A"
        elif s >= 70: return "B"
        elif s >= 55: return "C"
        elif s >= 40: return "D"
        else:          return "F"

    df = pd.DataFrame({
        "study_hours_per_day":      np.round(study_hours, 1),
        "attendance_percentage":    np.round(attendance, 1),
        "previous_grades":          np.round(prev_grades, 1),
        "sleep_hours":              np.round(sleep_hours, 1),
        "extracurricular_activities": extra_activities,
        "parental_education_level": parent_edu,
        "internet_access":          internet_access,
        "part_time_job":            part_time_job,
        "assignments_completed_pct": np.round(assignments_done, 1),
        "motivation_score":         np.round(motivation, 1),
        "final_score":              np.round(score, 2),
        "grade":                    [grade_label(s) for s in score]
    })

    df.to_csv(save_path, index=False)
    print(f"✅  Dataset saved to '{save_path}'  ({n} records)")
    print(df["grade"].value_counts().sort_index())
    return df

if __name__ == "__main__":
    generate_dataset()
