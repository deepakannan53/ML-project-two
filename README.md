# MC6106 – Machine Learning | Assignment 1 – Question 2 (CO2 – 20 Marks)
**Linear Regression & Logistic Regression Mini Student Manager Portal**

## All 9 Tasks Demonstrated on `data/student_performance.csv` (500 Records)
1. **Import & Variable Identification**: Identifies numerical & categorical input features (`X`) alongside the continuous target (`final_score`) and categorical target (`passed`: `Yes`/`No`).
2. **Data Preprocessing**: Deduplicates records, imputes missing `parent_education` values with Mode, One-Hot encodes categorical columns, and applies `StandardScaler` on training data.
3. **Train-Test Split**: Interactive stratified split (`80/20`, `75/25`, or `70/30` configurable live from the top bar).
4. **Linear Regression Implementation**: Fits `LinearRegression` to predict the continuous target `final_score`.
5. **Linear Regression Training & Testing Predictions**: Computes test predictions, residuals, and standardized feature weights (`β`).
6. **Logistic Regression Implementation**: Fits `LogisticRegression` to classify `passed` into `Yes` / `No`.
7. **Logistic Regression Training & Testing Predictions**: Generates class labels and pass probabilities on the testing dataset.
8. **Performance Metrics**: Displays **R², RMSE, MAE, MSE** for Linear Regression and **Accuracy, Precision, Recall, F1-Score, ROC-AUC** for Logistic Regression.
9. **Tables, Visualisations & Exports**: Interactive scatter plot, feature weight bar chart, Confusion Matrix, ROC curve, side-by-side test predictions table, and one-click `.csv` / `.xlsx` exports.

## How to Run
1. Extract `MC6106_Assignment1_Q2_CO2_Portal.zip` into a normal folder.
2. Double-click **`run_q2_portal.bat`** (or run `python app.py`) and open **`http://127.0.0.1:5000`**.
