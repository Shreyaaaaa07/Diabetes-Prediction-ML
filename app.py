from flask import Flask, request, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load your ML model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Get form values
    glucose = float(request.form['glucose'])
    bmi = float(request.form['bmi'])
    age = float(request.form['age'])

    # Arrange into array
    features = np.array([[glucose, bmi, age]])

    # Predict using model
    prediction = model.predict(features)[0]

    result = "Diabetic" if prediction == 1 else "Not Diabetic"
    
    return render_template("index.html", prediction_text=f"Prediction: {result}")

if __name__ == "__main__":
    app.run(debug=True)


