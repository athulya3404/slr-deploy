from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("models/slr_model.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    hours = float(request.form["hours"])

    features = np.array([[hours]])

    prediction = model.predict(features)

    return render_template("index.html",
        prediction_text="Predicted Exam Score : {}".format(round(prediction[0],2)))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5004)