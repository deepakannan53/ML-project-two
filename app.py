from flask import Flask, render_template, request, jsonify, send_file
from q2_regression_engine import (
    init_db,
    run_q2_pipeline,
    add_student,
    delete_student,
    predict_interactive,
    EXPORT_CSV,
    EXPORT_XLSX,
)

app = Flask(__name__)


@app.route("/")
def home():
    init_db()
    return render_template("index.html")


@app.route("/api/run_q2", methods=["GET"])
def api_run_q2():
    test_size = float(request.args.get("test_size", 0.20))
    result = run_q2_pipeline(test_size=test_size)
    return jsonify(result)


@app.route("/api/students", methods=["POST"])
def api_add_student():
    payload = request.get_json(force=True)
    add_student(payload)
    return jsonify({"status": "ok"})


@app.route("/api/students/<student_id>", methods=["DELETE"])
def api_delete_student(student_id):
    delete_student(student_id)
    return jsonify({"status": "ok"})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    init_db(force_reset=True)
    return jsonify({"status": "ok"})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    test_size = float(payload.get("test_size", 0.20))
    return jsonify(predict_interactive(payload, test_size=test_size))


@app.route("/download/csv")
def download_csv():
    run_q2_pipeline()
    return send_file(EXPORT_CSV, as_attachment=True, download_name="Q2_CO2_Test_Predictions.csv")


@app.route("/download/xlsx")
def download_xlsx():
    run_q2_pipeline()
    return send_file(EXPORT_XLSX, as_attachment=True, download_name="Q2_CO2_Regression_Results.xlsx")


if __name__ == "__main__":
    init_db()
    print("=" * 70)
    print("  MC6106 QUESTION 2 (CO2): LINEAR & LOGISTIC REGRESSION MANAGER")
    print("  Open in browser: http://127.0.0.1:5000")
    print("=" * 70)
    app.run(host="127.0.0.1", port=5000, debug=False)
