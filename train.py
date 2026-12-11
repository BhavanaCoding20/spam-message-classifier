"""
train.py
--------
Trains a simple Spam vs Ham (not-spam) text classifier.

Steps (simple explanation for teaching):
1. Load the dataset (text + label) from data/spam_dataset.csv
2. Split it into training data and testing data
3. Convert text into numbers using TF-IDF (counts important words)
4. Train a Naive Bayes model (a simple, fast, well-known algorithm
   for text classification)
5. Check how accurate the model is on unseen test data
6. Save the trained model and the TF-IDF converter to disk, so
   predict.py can reuse them without retraining every time

Run:
    python3 train.py
"""

import csv
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_data(path="data/spam_dataset.csv"):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels


def main():
    print("Step 1: Loading dataset...")
    texts, labels = load_data()
    print(f"  Loaded {len(texts)} messages.")

    print("Step 2: Splitting into train/test sets (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")

    print("Step 3: Converting text to numbers using TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Step 4: Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    print("Step 5: Evaluating model on test data...")
    predictions = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, predictions)
    print(f"  Accuracy: {accuracy * 100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, predictions))
    print("  Confusion Matrix (rows=actual, cols=predicted) [ham, spam]:")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

    print("Step 6: Saving model and vectorizer to disk...")
    os.makedirs("model", exist_ok=True)
    with open("model/spam_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print("  Saved model/spam_model.pkl and model/vectorizer.pkl")

    print("\nDone! You can now run predict.py to test the model on new messages.")


if __name__ == "__main__":
    main()
