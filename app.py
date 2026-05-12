from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os
import subprocess
import sys

app = Flask(__name__)

MODEL_PATH = "models/model.pkl"

def run_command(command):
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True
        )

        if result.returncode == 0:
            return {
                "success": True,
                "output": result.stdout
            }
        else:
            return {
                "success": False,
                "output": result.stderr
            }

    except Exception as e:
        return {
            "success": False,
            "output": str(e)
        }

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        form_data = {
            "Follower Count": int(request.form["followers"]),
            "Following Count": int(request.form["following"]),
            "Retweet Count": int(request.form["retweets"]),
            "Mention Count": int(request.form["mentions"]),
            "Verified": int(request.form["verified"]),
            "Account Age": int(request.form["account_age"])
        }

        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            input_df = pd.DataFrame([form_data])

            result = model.predict(input_df)[0]

            if hasattr(model, "predict_proba"):
                confidence = round(max(model.predict_proba(input_df)[0]) * 100, 2)

            prediction = "Bot Account" if result == 1 else "Real Account"
        else:
            prediction = "Model file not found. Run Train Model first."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )

@app.route("/run/train")
def run_train():
    result = run_command(f"{sys.executable} src/train.py")
    return jsonify(result)

@app.route("/run/evaluate")
def run_evaluate():
    result = run_command(f"{sys.executable} src/evaluate.py")
    return jsonify(result)

@app.route("/run/tests")
def run_tests():
    result = run_command(f"{sys.executable} -m pytest tests/test_pipeline.py")
    return jsonify(result)

@app.route("/run/install")
def run_install():
    result = run_command(f"{sys.executable} -m pip install -r requirements.txt")
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)