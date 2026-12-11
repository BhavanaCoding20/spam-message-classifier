"""
generate_dataset.py
--------------------
Creates a synthetic but realistic spam/ham (not-spam) text dataset
for the Spam Message Classifier project.

Why synthetic data?
Public spam datasets (like the famous "SMS Spam Collection") cannot
always be downloaded inside this offline environment, so this script
builds a similar-style dataset locally using common spam and normal
message patterns. This keeps the project fully runnable without
needing internet access, while still being realistic enough to learn
clear patterns (spam = urgency, money, prizes, links; ham = normal
day-to-day messages).

Output: data/spam_dataset.csv  with columns: text,label
label is "spam" or "ham"
"""

import csv
import random
import os

random.seed(42)

# ---- Spam building blocks ----
spam_openers = [
    "Congratulations!", "URGENT:", "Dear Winner,", "Final Notice:",
    "Hello,", "ALERT:", "Attention:", "Good news!",
]
spam_bodies = [
    "You have won a lottery of ${amount}! Claim your prize now by clicking the link below.",
    "Your account has been suspended. Verify your bank details immediately to avoid closure.",
    "You are selected to receive a free {item}! Click here to claim before it expires.",
    "Limited time offer! Get {amount}% discount on your loan, apply now with no documents.",
    "You have an unclaimed reward of ${amount}. Reply with your card number to receive it.",
    "Act now! Your subscription will be cancelled unless you confirm payment within 24 hours.",
    "Earn ${amount} per day working from home, no experience needed, join now!",
    "Your package could not be delivered. Pay a small fee here to reschedule delivery.",
    "You've been chosen for a free {item} trial. Enter your card details to activate.",
    "Hot singles in your area want to meet you! Click this link now.",
    "Your loan of ${amount} has been pre-approved! Click to transfer instantly.",
    "Claim your free {item} by filling this quick form, offer ends today only.",
    "We noticed suspicious activity on your account, click here to secure it now.",
    "Get rich quick! Invest ${amount} today and double it in a week, guaranteed.",
]
spam_items = ["iPhone", "laptop", "gift card", "vacation package", "smartwatch", "voucher"]
spam_closers = [
    "Click here: bit.ly/offer-now", "Reply YES to claim.", "Visit www.claim-prize-now.com",
    "Call this number immediately: +1-800-555-0199", "Limited slots available, hurry!",
]

# ---- Ham (normal) building blocks ----
ham_openers = [
    "Hi,", "Hey,", "Hello team,", "Dear Sir/Madam,", "Hi there,", "Good morning,",
]
ham_bodies = [
    "just wanted to check if we are still meeting tomorrow at {time}.",
    "can you please send me the report before {time} today?",
    "the project submission deadline has been moved to next {day}.",
    "thanks for your help with the assignment, it really helped me understand the topic.",
    "I will be slightly late to class today, please share the notes if possible.",
    "let's catch up for lunch this {day} if you're free.",
    "the exam schedule has been updated, please check the college notice board.",
    "I have attached the updated resume, let me know if any changes are needed.",
    "could you review my code and suggest improvements before the demo?",
    "happy birthday! hope you have a wonderful day ahead.",
    "the meeting has been rescheduled to {time}, please update your calendar.",
    "I finished the MySQL assignment, will share it with you this {day}.",
    "don't forget to bring your laptop for tomorrow's practical session.",
    "congratulations on completing your certification course!",
]
ham_times = ["10 AM", "3 PM", "5:30 PM", "9 AM", "2 PM"]
ham_days = ["Monday", "Friday", "weekend", "Wednesday"]

def make_spam():
    opener = random.choice(spam_openers)
    body = random.choice(spam_bodies).format(
        amount=random.choice([100, 500, 1000, 50, 2500]),
        item=random.choice(spam_items),
    )
    closer = random.choice(spam_closers)
    return f"{opener} {body} {closer}"

def make_ham():
    opener = random.choice(ham_openers)
    body = random.choice(ham_bodies).format(
        time=random.choice(ham_times),
        day=random.choice(ham_days),
    )
    return f"{opener} {body}"

# A few "hard" / overlapping examples so the dataset isn't perfectly
# separable (makes the accuracy number realistic, like real-world data).
hard_ham = [
    "Hi, the college is offering a free workshop on AI, click the link to register before Friday.",
    "Hey, congratulations on clearing the exam! Let's celebrate this weekend.",
    "Dear students, you have won the best project award, please collect your certificate from the office.",
    "Hi, there's a 50% discount on textbooks at the college store this week only.",
    "Hello, your order from the campus store has been delivered, thank you for shopping with us.",
]
hard_spam = [
    "Hi, following up on our earlier conversation, please send your bank statement for verification.",
    "Hello, this is regarding your recent application, kindly share your account number to proceed.",
    "Dear customer, your request has been noted, please confirm your details to continue the process.",
]

def main():
    rows = []
    n_each = 180  # 180 spam + 180 ham = 360 total rows
    seen = set()
    for _ in range(n_each * 3):  # generate extra to allow de-duplication
        s = make_spam()
        if s not in seen:
            seen.add(s)
            rows.append((s, "spam"))
        if len(rows) >= n_each:
            break
    spam_count = len(rows)

    seen_ham = set()
    for _ in range(n_each * 3):
        h = make_ham()
        if h not in seen_ham:
            seen_ham.add(h)
            rows.append((h, "ham"))
        if len(rows) - spam_count >= n_each:
            break

    for text in hard_ham:
        rows.append((text, "ham"))
    for text in hard_spam:
        rows.append((text, "spam"))

    random.shuffle(rows)

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "spam_dataset.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Spam: {spam_count}, Ham: {len(rows) - spam_count}")

if __name__ == "__main__":
    main()
