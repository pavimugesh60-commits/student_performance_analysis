from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import joblib
import numpy as np
import os

app = Flask(__name__)

# ------------------------
# Step 1: Train Model
# ------------------------
if not os.path.exists('model.joblib'):
    df = pd.read_csv('StudentsPerformance.csv')
    df['Average_Score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)

    cat_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[cat_cols]
    y = df['Average_Score']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LinearRegression()
    model.fit(X_scaled, y)

    joblib.dump(model, 'model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(encoders, 'encoders.joblib')

# Load model
model = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')
encoders = joblib.load('encoders.joblib')

# ------------------------
# Step 2: Routes
# ------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    gender = request.form['gender']
    race = request.form['race']
    parental = request.form['parental']
    lunch = request.form['lunch']
    test_prep = request.form['test_prep']

    cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
    vals = [gender, race, parental, lunch, test_prep]

    encoded = []
    for c, v in zip(cols, vals):
        le = encoders[c]
        try:
            enc_val = int(le.transform([v])[0])
        except:
            enc_val = 0
        encoded.append(enc_val)

    X = np.array(encoded).reshape(1, -1)
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]
    pred = round(pred, 2)

    return render_template('index.html', prediction=f'Predicted Average Score: {pred}')

if __name__ == "__main__":
    app.run(debug=True)
