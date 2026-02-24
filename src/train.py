from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from utils import clean_text

def make_toy_dataset() -> pd.DataFrame:
    spam = [
        "Win a FREE iPhone now click here",
        "Your account is suspended verify immediately",
        "Congratulations you won a prize claim today",
        "Urgent reset your password using this link",
        "Limited offer buy now",
        "Act now to get 90 percent discount",
        "You have been selected for a cash reward",
        "Claim your free voucher before it expires",
        "Security alert: unusual login detected verify now",
        "Your parcel is held pay a small fee to release",
        "Final notice: payment required to avoid service cut",
        "Get rich fast with this simple trick",
        "Exclusive deal just for you click to claim",
        "Confirm your bank details to avoid account lock",
        "You won lottery contact us now",
        "Your PayPal is limited update information",
        "Click here to receive your refund",
        "Important: confirm your identity now",
        "Free gift card waiting for you",
        "Your tax refund is ready claim now",
        "Verify your email to continue",
        "We noticed suspicious activity sign in now",
        "Your subscription will end renew now",
        "You are pre-approved for a loan apply now",
        "Earn money working from home apply today",
        "You have a missed delivery arrange redelivery here",
        "Update your account information now",
        "Limited time offer ends tonight",
        "Unlock your reward by clicking this link",
        "Get cheap meds without prescription order now",
    ]

    ham = [
        "Meeting at 3pm tomorrow dont be late",
        "Can you send me the notes from class",
        "Dinner tonight I will cook pasta",
        "Your Amazon order has shipped",
        "Hey how are you doing",
        "Lets meet in the library after lunch",
        "Please review the document and share feedback",
        "Reminder: appointment with GP on Friday",
        "Happy birthday hope you have a great day",
        "Can you call me when you are free",
        "The deadline is next week please submit on time",
        "Here are the minutes from todays meeting",
        "Thanks for your help really appreciate it",
        "Are you coming to the group project meeting",
        "Lets plan the weekend trip",
        "I attached the file you asked for",
        "Can you help me debug this code later",
        "Your package will arrive tomorrow according to tracking",
        "Lets do gym tomorrow morning",
        "I will be late by 10 minutes",
        "Do you want coffee after class",
        "Please find the updated schedule attached",
        "Lets start the assignment today",
        "I spoke with the supervisor and got feedback",
        "Can you check my CV when you have time",
        "See you at 6 outside the station",
        "How was your day",
        "I sent the email to the module leader",
        "Lets revise together for the exam",
        "Dont forget to bring your charger",
    ]

    data = [(t, 1) for t in spam] + [(t, 0) for t in ham]
    return pd.DataFrame(data, columns=["text", "label"])

def main():
    df = make_toy_dataset()
    df["text"] = df["text"].apply(clean_text)

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000)),
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]


    acc = accuracy_score(y_test, preds)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification Report:\n", classification_report(y_test, preds))

    Path("models").mkdir(exist_ok=True)
    model_path = Path("models/spam_classifier.joblib")
    joblib.dump(pipeline, model_path)
    print(f"\nSaved model to: {model_path.resolve()}")

    cm = confusion_matrix(y_test, preds)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["HAM", "SPAM"])
    plt.yticks([0, 1], ["HAM", "SPAM"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    cm_path = Path("reports/confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved: {cm_path.resolve()}")

    # =============================
    # Save ROC Curve Plot
    # =============================
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")

    roc_path = Path("reports/roc_curve.png")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=200)
    plt.close()
    print(f"Saved: {roc_path.resolve()}")


    


if __name__ == "__main__":
    main()