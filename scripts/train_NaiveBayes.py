"""Small helpers for the TF-IDF + Multinomial Naive Bayes baseline."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from data_setup import clean_text, load_splits


def build_model():
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=100_000, preprocessor=clean_text)),
            ("naive_bayes", MultinomialNB()),
        ]
    )


if __name__ == "__main__":
    from sklearn.metrics import classification_report, confusion_matrix

    X_train, y_train, X_validation, y_validation = load_splits()
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_validation)
    labels = ["ham", "spam"]
    print(
        classification_report(
            y_validation,
            predictions,
            labels=labels,
            target_names=labels,
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(confusion_matrix(y_validation, predictions, labels=labels))
