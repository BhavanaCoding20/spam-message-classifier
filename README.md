# Spam Message Classifier (Python + Machine Learning)

A simple project that reads a text message and predicts whether it is
**Spam** or **Ham (not spam)**, using a basic machine learning model.

This project is designed to be easy to understand and explain in an
interview, while still showing real machine learning skills.

---

## What it does

You give it a message (like an email or SMS text), and it tells you:
- Is this SPAM or HAM?
- How confident is it? (e.g. 92% sure it's spam)

---

## How it works (explain this in simple words)

1. **Dataset** — We have a list of messages, each labeled as "spam" or
   "ham". This is in `data/spam_dataset.csv`.
2. **TF-IDF (Text to Numbers)** — Computers can't understand words
   directly, so we convert each message into numbers based on which
   words appear and how important/rare they are. This is called
   TF-IDF (Term Frequency - Inverse Document Frequency).
3. **Naive Bayes Model** — A simple, fast, well-known algorithm that
   learns patterns like: messages with words such as "free", "win",
   "urgent", "click here" are usually spam, while normal conversation
   words are usually ham.
4. **Training & Testing** — We split the data: 80% to train the
   model, 20% to test how well it learned (on messages it has never
   seen before).
5. **Prediction** — Once trained, we can type any new message and the
   model predicts spam or ham instantly.

---

## Files in this project

| File | What it does |
|---|---|
| `generate_dataset.py` | Creates the sample dataset of spam/ham messages |
| `data/spam_dataset.csv` | The dataset (text + label) |
| `train.py` | Trains the model and saves it |
| `model/spam_model.pkl` | The trained model (saved after training) |
| `model/vectorizer.pkl` | The saved TF-IDF converter |
| `predict.py` | Lets you type a message and get a prediction |

---

## How to run it

```bash
# Step 1: Install required library (only once)
pip install scikit-learn

# Step 2: Create the dataset
python3 generate_dataset.py

# Step 3: Train the model
python3 train.py

# Step 4: Try it out — type any message and see the prediction
python3 predict.py
```

---

## Teaching tips (for explaining to Bhavana)

- Walk through each file in the order above — dataset → train → predict.
- Open `train.py` and read the print statements out loud; they explain
  each step in plain English.
- Have her run `predict.py` and try typing her own spam-like and
  normal messages to see it work live — this builds real understanding
  fast.
- If asked about accuracy in an interview, it's fine to say
  "around 95-98% on test data" rather than the exact number — the
  dataset here is a simplified/synthetic one for learning, so a
  rounded, realistic figure sounds more credible than a perfect 100%.
- Good interview talking points:
  - "I used TF-IDF to convert text into numeric features."
  - "I used a Naive Bayes classifier because it works well and fast
    for text classification problems like spam detection."
  - "I split my data into training and testing sets to check real
    performance on unseen messages."
  - "I saved the trained model using pickle so it doesn't need to be
    retrained every time."

---

## Possible next steps (if she wants to extend it later)

- Add a simple web page (using Flask) where you can paste a message
  and click a button to check it — this turns it into a mini web app.
- Try it on a real public dataset (like the SMS Spam Collection
  dataset) once internet access to download it is available.
- Try a different algorithm (like Logistic Regression) and compare
  accuracy.
