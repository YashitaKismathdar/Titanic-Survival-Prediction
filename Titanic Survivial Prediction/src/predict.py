# predict.py

import joblib
import numpy as np


def load_model():
    return joblib.load("models/model.pkl")


def preprocess_input(pclass, sex, age, fare, sibsp, parch, embarked):
    # Encode values same as training
    sex = 1 if sex == "female" else 0
    family_size = sibsp + parch

    embarked_Q = 1 if embarked == "Q" else 0
    embarked_S = 1 if embarked == "S" else 0

    return np.array([[pclass, sex, age, fare, family_size, embarked_Q, embarked_S]])


def predict_survival(model, input_data):
    prediction = model.predict(input_data)[0]
    return "Survived 🎉" if prediction == 1 else "Not Survived ❌"


def main():
    model = load_model()

    print("🚢 Titanic Survival Prediction")
    
    # Example input (you can change values)
    pclass = 3
    sex = "male"
    age = 22
    fare = 7.25
    sibsp = 1
    parch = 0
    embarked = "S"

    input_data = preprocess_input(pclass, sex, age, fare, sibsp, parch, embarked)

    result = predict_survival(model, input_data)

    print("\nPrediction Result:", result)


if __name__ == "__main__":
    main()