import re
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
train = pd.read_csv("data/train_data.txt", sep=" ::: ", engine="python", quoting=3,
                    names=["ID", "TITLE", "GENRE", "DESCRIPTION"])
test = pd.read_csv("data/test_data.txt", sep=" ::: ", engine="python", quoting=3,
                   names=["ID", "TITLE", "DESCRIPTION"])
test_sol = pd.read_csv("data/test_data_solution.txt", sep=" ::: ", engine="python", quoting=3,
                       names=["ID", "TITLE", "GENRE", "DESCRIPTION"])

print("Train shape:", train.shape)
print(train["GENRE"].value_counts())

# 2. Clean text
def clean(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

train["clean"] = train["DESCRIPTION"].apply(clean)
test["clean"] = test["DESCRIPTION"].apply(clean)

# 3. TF-IDF
tfidf = TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2))
X_full = tfidf.fit_transform(train["clean"])
y_full = train["GENRE"]

# 4. Compare models on a validation split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42, stratify=y_full)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    print(f"{name} validation accuracy: {accuracy_score(y_val, model.predict(X_val)):.4f}")

# 5. Train best model on full data and test
best = LinearSVC()
best.fit(X_full, y_full)
preds = best.predict(tfidf.transform(test["clean"]))
print("\nTest accuracy:", accuracy_score(test_sol["GENRE"], preds))
print(classification_report(test_sol["GENRE"], preds))

# 6. Save model
joblib.dump(best, "model.pkl")
joblib.dump(tfidf, "tfidf.pkl")

# 7. Try a custom prediction
def predict_genre(plot):
    return best.predict(tfidf.transform([clean(plot)]))[0]

print("Sample prediction:", predict_genre(
    "A detective investigates a series of brutal murders in a small town."))