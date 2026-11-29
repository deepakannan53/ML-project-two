import os
import sqlite3
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
)

DB_PATH = os.path.join("data", "q2_regression_lab.db")
DEFAULT_CSV = os.path.join("data", "student_performance.csv")
EXPORT_XLSX = os.path.join("exports", "Q2_CO2_Regression_Results.xlsx")
EXPORT_CSV = os.path.join("exports", "Q2_CO2_Test_Predictions.csv")


def init_db(csv_path: str = DEFAULT_CSV, force_reset: bool = False):
    os.makedirs("data", exist_ok=True)
    os.makedirs("exports", exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            row_id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT,
            gender TEXT,
            age INTEGER,
            study_hours_per_week REAL,
            attendance_rate REAL,
            parent_education TEXT,
            internet_access TEXT,
            extracurricular TEXT,
            previous_score REAL,
            final_score REAL,
            passed TEXT
        )
        """
    )
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM students")
    if cur.fetchone()[0] == 0 or force_reset:
        cur.execute("DELETE FROM students")
        df = pd.read_csv(csv_path)
        df.to_sql("students", conn, if_exists="append", index=False)
        conn.commit()
    conn.close()


def get_df() -> pd.DataFrame:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT student_id, gender, age, study_hours_per_week, attendance_rate,
               parent_education, internet_access, extracurricular,
               previous_score, final_score, passed
        FROM students
        """,
        conn,
    )
    conn.close()
    return df


def add_student(record: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO students (
            student_id, gender, age, study_hours_per_week, attendance_rate,
            parent_education, internet_access, extracurricular,
            previous_score, final_score, passed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["student_id"],
            record["gender"],
            int(record["age"]),
            float(record["study_hours_per_week"]),
            float(record["attendance_rate"]),
            record["parent_education"] if record["parent_education"] else None,
            record["internet_access"],
            record["extracurricular"],
            float(record["previous_score"]),
            float(record["final_score"]),
            record["passed"],
        ),
    )
    conn.commit()
    conn.close()


def delete_student(student_id: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()


def run_q2_pipeline(test_size: float = 0.20, random_state: int = 42) -> dict:
    """
    Executes all 9 tasks of Question 2 (CO2 - 20 Marks):
      1. Import dataset & identify input features (X) and target variables (y_reg, y_clf)
      2. Apply necessary data preprocessing (deduplication, missing value imputation, encoding, scaling)
      3. Split dataset into training and testing sets
      4. Implement Linear Regression model to predict continuous target variable (final_score)
      5. Train Linear Regression & generate testing dataset predictions
      6. Implement Logistic Regression model to classify target variable into predefined categories (passed: Yes/No)
      7. Train Logistic Regression & generate testing dataset predictions
      8. Display outputs from both models using appropriate performance metrics
      9. Present results using suitable tables and visualisations + Excel/CSV exports
    """
    df_raw = get_df()

    # --- TASK 1: Dataset Import & Variable Identification ---
    raw_rows, raw_cols = df_raw.shape
    numeric_cols = ["age", "study_hours_per_week", "attendance_rate", "previous_score"]
    categorical_cols = ["gender", "parent_education", "internet_access", "extracurricular"]
    continuous_target = "final_score"
    categorical_target = "passed"

    # --- TASK 2: Data Preprocessing ---
    df = df_raw.drop_duplicates().reset_index(drop=True)
    missing_before = int(df.isnull().sum().sum())
    parent_mode = df["parent_education"].mode()[0]
    df["parent_education"] = df["parent_education"].fillna(parent_mode)

    for c in numeric_cols + [continuous_target]:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())

    # Encode binary & nominal categorical predictors
    df_proc = df.copy()
    df_proc["gender_Male"] = (df_proc["gender"] == "Male").astype(int)
    df_proc["internet_Yes"] = (df_proc["internet_access"] == "Yes").astype(int)
    df_proc["extracurricular_Yes"] = (df_proc["extracurricular"] == "Yes").astype(int)
    edu_dummies = pd.get_dummies(df_proc["parent_education"], prefix="edu", dtype=int)

    X_df = pd.concat(
        [df_proc[numeric_cols + ["gender_Male", "internet_Yes", "extracurricular_Yes"]], edu_dummies],
        axis=1,
    )
    feature_names = X_df.columns.tolist()

    y_reg = df_proc[continuous_target].astype(float)
    y_clf = (df_proc[categorical_target] == "Yes").astype(int)
    student_ids = df_proc["student_id"].tolist()

    # --- TASK 3: Train-Test Split ---
    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
        ids_train,
        ids_test,
    ) = train_test_split(
        X_df,
        y_reg,
        y_clf,
        student_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clf,
    )

    # Fit StandardScaler ONLY on X_train to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- TASKS 4 & 5: Linear Regression (Continuous Target: final_score) ---
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_scaled, y_reg_train)
    y_reg_pred = lin_reg.predict(X_test_scaled)
    residuals = y_reg_test.to_numpy() - y_reg_pred

    lin_mae = float(mean_absolute_error(y_reg_test, y_reg_pred))
    lin_mse = float(mean_squared_error(y_reg_test, y_reg_pred))
    lin_rmse = float(np.sqrt(lin_mse))
    lin_r2 = float(r2_score(y_reg_test, y_reg_pred))
    lin_intercept = float(lin_reg.intercept_)

    lin_coefficients = [
        {"feature": fname, "coefficient": round(float(coef), 4)}
        for fname, coef in sorted(
            zip(feature_names, lin_reg.coef_), key=lambda item: abs(item[1]), reverse=True
        )
    ]

    # --- TASKS 6 & 7: Logistic Regression (Categorical Target: passed) ---
    log_reg = LogisticRegression(max_iter=1000, random_state=random_state)
    log_reg.fit(X_train_scaled, y_clf_train)
    y_clf_pred = log_reg.predict(X_test_scaled)
    y_clf_prob = log_reg.predict_proba(X_test_scaled)[:, 1]

    log_acc = float(accuracy_score(y_clf_test, y_clf_pred))
    log_prec = float(precision_score(y_clf_test, y_clf_pred, zero_division=0))
    log_rec = float(recall_score(y_clf_test, y_clf_pred, zero_division=0))
    log_f1 = float(f1_score(y_clf_test, y_clf_pred, zero_division=0))
    cm = confusion_matrix(y_clf_test, y_clf_pred)
    fpr, tpr, _ = roc_curve(y_clf_test, y_clf_prob)
    roc_auc = float(auc(fpr, tpr))

    log_coefficients = [
        {
            "feature": fname,
            "log_odds_coef": round(float(coef), 4),
            "odds_ratio": round(float(np.exp(coef)), 4),
        }
        for fname, coef in sorted(
            zip(feature_names, log_reg.coef_[0]), key=lambda item: abs(item[1]), reverse=True
        )
    ]

    # --- TASK 8 & 9: Combined Test Predictions Table + Exports ---
    test_records = []
    for sid, act_s, pred_s, res_s, act_c, pred_c, prob_c in zip(
        ids_test, y_reg_test, y_reg_pred, residuals, y_clf_test, y_clf_pred, y_clf_prob
    ):
        act_label = "Yes" if int(act_c) == 1 else "No"
        pred_label = "Yes" if int(pred_c) == 1 else "No"
        test_records.append(
            {
                "student_id": sid,
                "actual_final_score": round(float(act_s), 2),
                "predicted_final_score": round(float(pred_s), 2),
                "residual_error": round(float(res_s), 2),
                "actual_passed": act_label,
                "predicted_passed": pred_label,
                "pass_probability_pct": round(float(prob_c) * 100, 1),
                "classification_match": "Correct" if act_label == pred_label else "Misclassified",
            }
        )

    pred_df = pd.DataFrame(test_records)
    pred_df.to_csv(EXPORT_CSV, index=False)

    metrics_summary_df = pd.DataFrame(
        [
            {
                "Model": "Linear Regression",
                "Task Type": "Continuous Prediction",
                "Target Variable": "final_score (0-100)",
                "Primary Metric 1": f"R² Score = {lin_r2:.4f}",
                "Primary Metric 2": f"RMSE = {lin_rmse:.4f}",
                "Primary Metric 3": f"MAE = {lin_mae:.4f}",
                "Primary Metric 4": f"MSE = {lin_mse:.4f}",
            },
            {
                "Model": "Logistic Regression",
                "Task Type": "Binary Classification",
                "Target Variable": "passed (Yes / No)",
                "Primary Metric 1": f"Accuracy = {log_acc*100:.2f}%",
                "Primary Metric 2": f"F1-Score = {log_f1*100:.2f}%",
                "Primary Metric 3": f"Precision = {log_prec*100:.2f}%",
                "Primary Metric 4": f"ROC-AUC = {roc_auc:.4f}",
            },
        ]
    )

    with pd.ExcelWriter(EXPORT_XLSX, engine="openpyxl") as writer:
        metrics_summary_df.to_excel(writer, sheet_name="Model_Performance_Metrics", index=False)
        pred_df.to_excel(writer, sheet_name="Test_Set_Predictions", index=False)
        pd.DataFrame(lin_coefficients).to_excel(writer, sheet_name="Linear_Reg_Coefficients", index=False)
        pd.DataFrame(log_coefficients).to_excel(writer, sheet_name="Logistic_Reg_Coefficients", index=False)

    # Sample ROC points for smooth chart rendering
    roc_points = [
        {"fpr": round(float(x), 4), "tpr": round(float(y), 4)}
        for x, y in zip(fpr, tpr)
    ]

    return {
        "dataset_info": {
            "total_records": int(len(df_proc)),
            "raw_shape": [int(raw_rows), int(raw_cols)],
            "missing_imputed": missing_before,
            "imputed_mode": parent_mode,
            "numeric_inputs": numeric_cols,
            "categorical_inputs": categorical_cols,
            "encoded_feature_count": len(feature_names),
            "continuous_target": continuous_target,
            "categorical_target": categorical_target,
            "split_ratio": f"{int((1-test_size)*100)}% Train / {int(test_size*100)}% Test",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "linear_regression": {
            "intercept": round(lin_intercept, 4),
            "mae": round(lin_mae, 4),
            "mse": round(lin_mse, 4),
            "rmse": round(lin_rmse, 4),
            "r2": round(lin_r2, 4),
            "coefficients": lin_coefficients,
        },
        "logistic_regression": {
            "accuracy": round(log_acc * 100, 2),
            "precision": round(log_prec * 100, 2),
            "recall": round(log_rec * 100, 2),
            "f1": round(log_f1 * 100, 2),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": cm.tolist(),
            "roc_curve": roc_points,
            "coefficients": log_coefficients,
        },
        "test_predictions": test_records,
        "students": df.to_dict(orient="records"),
    }


def predict_interactive(payload: dict, test_size: float = 0.20) -> dict:
    """Runs live inference for a single student using both trained Linear and Logistic Regression models."""
    df = get_df().drop_duplicates().reset_index(drop=True)
    parent_mode = df["parent_education"].mode()[0]
    df["parent_education"] = df["parent_education"].fillna(parent_mode)

    numeric_cols = ["age", "study_hours_per_week", "attendance_rate", "previous_score"]
    df["gender_Male"] = (df["gender"] == "Male").astype(int)
    df["internet_Yes"] = (df["internet_access"] == "Yes").astype(int)
    df["extracurricular_Yes"] = (df["extracurricular"] == "Yes").astype(int)
    edu_dummies = pd.get_dummies(df["parent_education"], prefix="edu", dtype=int)

    X_df = pd.concat(
        [df[numeric_cols + ["gender_Male", "internet_Yes", "extracurricular_Yes"]], edu_dummies],
        axis=1,
    )
    feature_names = X_df.columns.tolist()
    y_reg = df["final_score"].astype(float)
    y_clf = (df["passed"] == "Yes").astype(int)

    X_train, _, y_reg_train, _, y_clf_train, _ = train_test_split(
        X_df, y_reg, y_clf, test_size=test_size, random_state=42, stratify=y_clf
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    lin_reg = LinearRegression().fit(X_train_s, y_reg_train)
    log_reg = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_s, y_clf_train)

    row = {col: 0 for col in feature_names}
    row["age"] = int(payload.get("age", 17))
    row["study_hours_per_week"] = float(payload.get("study_hours_per_week", 16))
    row["attendance_rate"] = float(payload.get("attendance_rate", 82))
    row["previous_score"] = float(payload.get("previous_score", 65))
    row["gender_Male"] = 1 if payload.get("gender") == "Male" else 0
    row["internet_Yes"] = 1 if payload.get("internet_access") == "Yes" else 0
    row["extracurricular_Yes"] = 1 if payload.get("extracurricular") == "Yes" else 0

    edu_col = f"edu_{payload.get('parent_education', 'Bachelor')}"
    if edu_col in row:
        row[edu_col] = 1

    X_in = pd.DataFrame([row])[feature_names]
    X_in_s = scaler.transform(X_in)

    pred_final = float(np.clip(lin_reg.predict(X_in_s)[0], 0, 100))
    prob_pass = float(log_reg.predict_proba(X_in_s)[0][1])
    pred_class = "Yes (Pass)" if prob_pass >= 0.5 else "No (Fail)"

    return {
        "predicted_final_score": round(pred_final, 2),
        "pass_probability_pct": round(prob_pass * 100, 2),
        "predicted_category": pred_class,
    }
