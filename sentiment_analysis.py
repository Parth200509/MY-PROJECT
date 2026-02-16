import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------- DATASET ----------------
data = {
    "text": [
        "I love this product",
        "Worst experience ever",
        "Amazing quality and service",
        "Very bad customer support",
        "I am extremely happy with this",
        "Totally disappointed",
        "Best purchase ever",
        "Not worth the money",
        "Fantastic experience",
        "Terrible product"
    ],
    "sentiment": [
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative"
    ]
}

df = pd.read_csv("C:\\Users\\parth\\Downloads\\sentiment_analysis.csv")

# ---------------- TEXT CLEANING ----------------
stop_words = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

# ---------------- TF-IDF ----------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['sentiment']

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ---------------- MODEL ----------------
model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------- RESULTS ----------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ---------------- CUSTOM PREDICTION ----------------
def predict_sentiment(review):
    review = clean_text(review)
    review_vector = vectorizer.transform([review])
    return model.predict(review_vector)[0]

print("\nCustom Test 1:", predict_sentiment("I really love this service"))
print("Custom Test 2:", predict_sentiment("This is the worst product ever"))
