from flask import Flask, render_template, request
import joblib
from datetime import datetime
import pandas as pd

app = Flask(__name__)

# Load model and dataset
model = joblib.load('gold_price_model.pkl')
df = pd.read_csv('prices.csv')
df['date'] = pd.to_datetime(df['date'])
df['date_str'] = df['date'].dt.strftime("%Y-%m-%d")

VORI_PER_GRAM = 0.08576329331  

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        user_date = request.form['date']
        date_obj = datetime.strptime(user_date, "%Y-%m-%d")
        base_date = datetime(2007, 3, 7)
        days = (date_obj - base_date).days

        # Predict prices
        prediction = model.predict([[days]])[0]
        k18, k21, k22, traditional = prediction

        result = {
            "date": user_date,
            "k18_g": round(k18, 2),
            "k21_g": round(k21, 2),
            "k22_g": round(k22, 2),
            "trad_g": round(traditional, 2),
            "k18_v": round(k18 / VORI_PER_GRAM, 2),
            "k21_v": round(k21 / VORI_PER_GRAM, 2),
            "k22_v": round(k22 / VORI_PER_GRAM, 2),
            "trad_v": round(traditional / VORI_PER_GRAM, 2)
        }

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
