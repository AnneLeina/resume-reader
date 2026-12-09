from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


REQUIRED_COLUMNS = ["job_description", "resume_text", "label"]
WORD_PATTERN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return " ".join(WORD_PATTERN.findall(str(text).lower()))


def contains_term(text: str, term: str) -> bool:
    normalized_text = normalize_text(text)
    normalized_term = normalize_text(term)
    if not normalized_term:
        return False
    return f" {normalized_term} " in f" {normalized_text} "


def text_similarity(job_description: str, resume_text: str) -> float:
    if not normalize_text(job_description) or not normalize_text(resume_text):
        return 0.0
    vectors = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20_000).fit_transform(
        [job_description, resume_text]
    )
    return float((vectors[0] @ vectors[1].T).toarray()[0, 0])


def embedding_similarity(job_description: str, resume_text: str, encoder: Any) -> float:
    if not normalize_text(job_description) or not normalize_text(resume_text):
        return 0.0
    vectors = encoder.encode([job_description, resume_text], normalize_embeddings=True)
    return float(np.clip(np.dot(vectors[0], vectors[1]), 0.0, 1.0))


def score_resume(
    job_description: str,
    resume_text: str,
    required_terms: list[str] | None = None,
    encoder: Any = None,
    trained_model: Any = None,
) -> dict[str, Any]:
    required_terms = required_terms or []
    matched_terms = [term for term in required_terms if contains_term(resume_text, term)]
    missing_terms = [term for term in required_terms if not contains_term(resume_text, term)]
    coverage = len(matched_terms) / len(required_terms) if required_terms else 0.0

    if trained_model is not None:
        pair_text = f"Job description: {job_description}\nResume: {resume_text}"
        probabilities = trained_model.predict_proba([pair_text])[0]
        classes = list(trained_model.classes_)
        score = float(probabilities[classes.index(1)])
        similarity = text_similarity(job_description, resume_text)
    else:
        similarity = (
            embedding_similarity(job_description, resume_text, encoder)
            if encoder is not None
            else text_similarity(job_description, resume_text)
        )
        score = similarity if not required_terms else 0.65 * similarity + 0.35 * coverage

    return {
        "score": 100 * score,
        "similarity": 100 * similarity,
        "coverage": 100 * coverage,
        "matched_terms": matched_terms,
        "missing_terms": missing_terms,
    }


def _validate_training_data(data: pd.DataFrame) -> pd.DataFrame:
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    cleaned = data.loc[:, REQUIRED_COLUMNS].dropna().copy()
    cleaned["job_description"] = cleaned["job_description"].astype(str).str.strip()
    cleaned["resume_text"] = cleaned["resume_text"].astype(str).str.strip()
    labels = pd.to_numeric(cleaned["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Labels must be numeric 0 or 1.")
    cleaned["label"] = labels.astype(int)
    cleaned = cleaned[(cleaned["job_description"] != "") & (cleaned["resume_text"] != "")]
    if len(cleaned) < 10:
        raise ValueError("At least 10 complete labeled examples are required for a basic hold-out evaluation.")
    if cleaned["label"].nunique() != 2 or cleaned["label"].value_counts().min() < 2:
        raise ValueError("Provide at least two examples for each label (0 and 1).")
    return cleaned


def train_and_evaluate(data: pd.DataFrame) -> tuple[dict[str, Any], Any]:
    cleaned = _validate_training_data(data)
    pair_texts = [
        f"Job description: {job}\nResume: {resume}"
        for job, resume in zip(cleaned["job_description"], cleaned["resume_text"])
    ]
    labels = cleaned["label"].to_numpy()
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        pair_texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    def create_model():
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=25_000, sublinear_tf=True),
            LogisticRegression(class_weight="balanced", max_iter=1_000, random_state=42),
        )

    evaluation_model = create_model().fit(train_texts, train_labels)
    predictions = evaluation_model.predict(test_texts)
    metrics = {
        "precision": float(precision_score(test_labels, predictions, zero_division=0)),
        "recall": float(recall_score(test_labels, predictions, zero_division=0)),
        "f1": float(f1_score(test_labels, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "test_examples": len(test_labels),
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist(),
    }
    final_model = create_model().fit(pair_texts, labels)
    return metrics, final_model