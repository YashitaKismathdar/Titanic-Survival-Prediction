# train.py

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


def load_data():
    path = os.path.join("data", "Titanic-Dataset.csv")
    return pd.read_csv(path)


def preprocess_data(df):
    # Drop unnecessary columns
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

    # Handle missing values (FIXED warning)
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # Encode categorical variables
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

    # Feature Engineering
    df['FamilySize'] = df['SibSp'] + df['Parch']
    df = df.drop(['SibSp', 'Parch'], axis=1)

    return df


def split_data(df):
    X = df.drop('Survived', axis=1)
    y = df['Survived']

    return train_test_split(X, y, test_size=0.2, random_state=42)


def scale_features(X_train, X_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def save_model(model):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
    print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
    print("\n📉 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def main():
    print("🔄 Loading data...")
    df = load_data()

    print("🧹 Preprocessing data...")
    df = preprocess_data(df)

    print("✂️ Splitting data...")
    X_train, X_test, y_train, y_test = split_data(df)

    print("⚖️ Scaling features...")
    X_train, X_test = scale_features(X_train, X_test)

    print("🤖 Training model...")
    model = train_model(X_train, y_train)

    print("💾 Saving model...")
    save_model(model)

    print("📈 Evaluating model...")
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()