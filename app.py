from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('dengue_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    gender = int(request.form['gender'])
    wbc = float(request.form['wbc'])
    platelet = float(request.form['platelet'])
    hb = float(request.form['hb'])

    features = np.array([[gender, wbc, platelet, hb]])
    prediction = model.predict(features)

    result = "Dengue Positive" if prediction[0] == 1 else "Dengue Negative"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)