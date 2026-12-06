"""Rebuild the classifier and evaluation report from data/dataset.csv."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from language_id import ROOT, preprocess_text

DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42


def main():
    data = pd.read_csv(DATA_PATH)
    required = {"text", "language", "script_type"}
    if not required.issubset(data.columns):
        raise ValueError(f"Dataset must contain columns: {', '.join(sorted(required))}")
    data["text"] = data["text"].fillna("").astype(str)
    data["clean_text"] = data["text"].map(preprocess_text)
    data = data[data["clean_text"].ne("")].drop_duplicates(["clean_text", "language"])
    if data["language"].value_counts().min() < 3:
        raise ValueError("Each language needs at least three examples for a stratified split.")

    train, test = train_test_split(
        data, test_size=0.2, random_state=SEED, stratify=data["language"]
    )
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train["clean_text"])
    x_test = vectorizer.transform(test["clean_text"])
    try:
        classifier = CalibratedClassifierCV(estimator=LinearSVC(random_state=SEED), cv=3)
    except TypeError:  # scikit-learn < 1.2
        classifier = CalibratedClassifierCV(base_estimator=LinearSVC(random_state=SEED), cv=3)
    classifier.fit(x_train, train["language"])

    predicted = classifier.predict(x_test)
    labels = sorted(data["language"].unique())
    report = classification_report(test["language"], predicted, labels=labels, zero_division=0)
    accuracy = accuracy_score(test["language"], predicted)
    weighted_f1 = f1_score(test["language"], predicted, average="weighted")
    per_script = {}
    for script, subset in test.assign(predicted=predicted).groupby("script_type"):
        per_script[str(script)] = accuracy_score(subset["language"], subset["predicted"])

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(classifier, MODEL_DIR / "language_classifier.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
    lines = [
        "Evaluation on a random stratified holdout from the included starter dataset.",
        "This is not an independent real-world benchmark.",
        f"Dataset rows used: {len(data)}",
        f"Train/test rows: {len(train)}/{len(test)}",
        f"Accuracy: {accuracy:.4f}",
        f"Weighted F1: {weighted_f1:.4f}",
        "Accuracy by script_type (holdout):",
        *(f"  {script}: {score:.4f}" for script, score in sorted(per_script.items())),
        "",
        report,
    ]
    (OUTPUT_DIR / "evaluation_report.txt").write_text("\n".join(lines), encoding="utf-8")
    matrix = confusion_matrix(test["language"], predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
           yticklabels=labels, xlabel="Predicted language", ylabel="Actual language",
           title="Holdout confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    for row in range(len(labels)):
        for col in range(len(labels)):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    print("Model and holdout report saved. Review the report's dataset caveat before presenting metrics.")
    print(f"Accuracy: {accuracy:.2%} | Weighted F1: {weighted_f1:.2%}")


if __name__ == "__main__":
    main()
