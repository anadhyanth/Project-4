# ==========================================
# FAKE NEWS DETECTION USING MACHINE LEARNING
# COMPLETE PROJECT IN ONE FILE
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ------------------------------------------
# Load Dataset
# ------------------------------------------

df = pd.read_csv("news.csv")

print("="*50)
print("DATASET OVERVIEW")
print("="*50)

print(df.head())
print("\nShape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Values:")
print(df.duplicated().sum())

# ------------------------------------------
# Data Cleaning
# ------------------------------------------

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# ------------------------------------------
# Basic EDA
# ------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x='label', data=df)
plt.title("Fake vs Real News Distribution")
plt.show()

# Text Length Analysis

df['text_length'] = df['text'].apply(len)

plt.figure(figsize=(8,5))
sns.histplot(df['text_length'], bins=30)
plt.title("News Text Length Distribution")
plt.show()

# ------------------------------------------
# Features and Labels
# ------------------------------------------

X = df['text']
y = df['label']

# ------------------------------------------
# TF-IDF Vectorization
# ------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.7
)

X = vectorizer.fit_transform(X)

# ------------------------------------------
# Train Test Split
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------------------------
# Models
# ------------------------------------------

models = {
    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Naive Bayes":
        MultinomialNB(),

    "Decision Tree":
        DecisionTreeClassifier(max_depth=10),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}

results = {}

# ------------------------------------------
# Training and Evaluation
# ------------------------------------------

for name, model in models.items():

    print("\n" + "="*60)
    print(name)
    print("="*60)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("Accuracy:", round(accuracy*100,2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(5,4))

    sns.heatmap(
        confusion_matrix(y_test, y_pred),
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()

# ------------------------------------------
# Model Comparison
# ------------------------------------------

print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

for model, score in results.items():
    print(f"{model}: {score:.4f}")

best_model = max(results, key=results.get)

print("\nBest Model:", best_model)
print(
    "Best Accuracy:",
    round(results[best_model]*100,2),
    "%"
)

# ------------------------------------------
# Final Model
# ------------------------------------------

final_model = LogisticRegression(max_iter=1000)

final_model.fit(X_train, y_train)

# ------------------------------------------
# Custom News Prediction
# ------------------------------------------

sample_news = [
    "Scientists discover a new renewable energy source that may transform power generation."
]

sample_vector = vectorizer.transform(sample_news)

prediction = final_model.predict(sample_vector)

print("\n" + "="*60)
print("CUSTOM NEWS PREDICTION")
print("="*60)

if prediction[0] == "FAKE":
    print("Prediction: FAKE NEWS")
else:
    print("Prediction: REAL NEWS")