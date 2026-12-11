"""
predict.py
----------
Loads the trained model and lets you type any message to check
whether it is predicted as "spam" or "ham" (not spam).

Run:
    python3 predict.py

Then type a message and press Enter. Type "exit" to quit.
"""

import pickle

def load_model():
    with open("model/spam_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict_message(message, model, vectorizer):
    vec = vectorizer.transform([message])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec)[0]
    classes = model.classes_
    prob_dict = dict(zip(classes, probability))
    return prediction, prob_dict

def main():
    print("Loading trained spam classifier model...")
    model, vectorizer = load_model()
    print("Model loaded! Type a message to check if it's spam or not.")
    print("(Type 'exit' to quit)\n")

    while True:
        message = input("Enter message: ").strip()
        if message.lower() == "exit":
            print("Goodbye!")
            break
        if not message:
            continue
        prediction, prob_dict = predict_message(message, model, vectorizer)
        print(f"  --> Prediction: {prediction.upper()}")
        print(f"      Confidence: ham={prob_dict.get('ham', 0)*100:.1f}%  "
              f"spam={prob_dict.get('spam', 0)*100:.1f}%\n")

if __name__ == "__main__":
    main()
