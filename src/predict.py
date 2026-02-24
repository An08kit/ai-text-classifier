import sys
import joblib
from utils import clean_text

def main():
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "your text here"')
        sys.exit(1)

    text = clean_text(sys.argv[1])

    model = joblib.load("models/spam_classifier.joblib")
    pred = model.predict([text])[0]
    proba = model.predict_proba([text])[0]

    label = "SPAM" if pred == 1 else "HAM"
    print(f"Prediction: {label}")
    print(f"Probabilities [HAM, SPAM]: {proba}")

if __name__ == "__main__":
    main()