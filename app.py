from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import math

app = Flask(__name__)

# Load model and scaler
model = joblib.load("credit_scoring_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    income = float(request.form["income"])
    loan_amount = float(request.form["loan_amount"])
    loan_term = int(request.form["loan_term"])
    credit_history = int(request.form["credit_history"])

    # Same preprocessing as notebook
    log_income = math.log1p(income)
    log_loan_amount = math.log1p(loan_amount)

    term_binary = 1 if loan_term >= 60 else 0

    # Scale only the columns used in notebook
    scaled_values = scaler.transform(
        [[log_income, log_loan_amount]]
    )

    model_input = pd.DataFrame([[
        scaled_values[0][0],
        scaled_values[0][1],
        term_binary,
        credit_history
    ]], columns=[
        "log_income",
        "log_loan_amount",
        "term_binary",
        "credit_history"
    ])

    prediction = model.predict(model_input)[0]
    probability = model.predict_proba(model_input)[0][1]

    probability = round(probability * 100, 2)

    credit_score = int(300 + (probability / 100) * 550)

    if probability >= 75:
        risk = "Low Risk"
        recommendation = "Approved for Loan"
        color = "success"

    elif probability >= 50:
        risk = "Medium Risk"
        recommendation = "Manual Review Required"
        color = "warning"

    else:
        risk = "High Risk"
        recommendation = "Loan Not Recommended"
        color = "danger"

    return render_template(
        "result.html",
        prediction=prediction,
        probability=probability,
        credit_score=credit_score,
        risk=risk,
        recommendation=recommendation,
        color=color
    )

if __name__ == "__main__":
    app.run(debug=True)