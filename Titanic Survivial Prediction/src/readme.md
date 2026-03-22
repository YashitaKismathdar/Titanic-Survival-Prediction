# 🚢 Titanic Survival Prediction (ML Project)

## 📌 Overview

This project predicts whether a passenger survived the Titanic disaster using Machine Learning and provides an interactive web app using Streamlit.

---

## 🎯 Features

* Data Cleaning & Preprocessing
* Feature Engineering (Family Size)
* Logistic Regression Model
* Model Evaluation (Accuracy, Confusion Matrix)
* Interactive Web App (Streamlit)

---

## 📊 Model Performance

* Accuracy: ~80%
* Precision & Recall balanced
* Key Insight:

  * Females had higher survival rate
  * Higher class passengers survived more

---

## 🖥️ Web App Preview

### 🔹 Input Interface

![Input](assets/input.png)

### 🔹 Prediction Output

![Output](assets/output.png)

---

## 🛠 Tech Stack

* Python
* Pandas
* Scikit-learn
* Streamlit
* NumPy

---

## 🚀 How to Run Locally

```bash
git clone <https://github.com/YashitaKismathdar/Titanic-Survival-Prediction>
cd titanic-survival-prediction

pip install -r requirements.txt
python src/train.py
streamlit run app/app.py
```

---

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── data/
├── src/
├── app/
├── models/
├── notebooks/
└── README.md
```

---

## 🔮 Future Improvements

* Add Random Forest / XGBoost
* Hyperparameter tuning
* Deploy on cloud (Streamlit Cloud)

---

## 💡 Conclusion

This project demonstrates a complete ML pipeline from data preprocessing to deployment with a user-friendly interface.
