from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully!")

# Get locations from the original dataset
df = pd.read_csv("isb_data.csv")
locations = sorted(df["location"].dropna().unique())


@app.route("/")
def home():
    return render_template(
        "index.html",
        locations=locations
    )


@app.route("/predict", methods=["POST"])
def predict():

    # Get values from form
    total_area = float(request.form["Total_Area"])
    bedrooms = float(request.form["bedrooms"])
    baths = float(request.form["baths"])
    location = request.form["location"]

    # Create DataFrame with the same features
    # used during model training
    input_data = pd.DataFrame({
        "Total_Area": [total_area],
        "bedrooms": [bedrooms],
        "baths": [baths],
        "location": [location]
    })

    # Make prediction
    prediction = model.predict(input_data)

    # Convert back from log scale
    predicted_price = np.expm1(prediction[0])

    return render_template(
    "index.html",
    prediction=f"Predicted House Price: {predicted_price:,.2f} Lakh PKR",
    locations=locations
)

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)