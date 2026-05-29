"""
train.py – ML Intent Recognition Model Training
================================================
Trains a TF-IDF + Logistic Regression / Random Forest ensemble
on all company intents and saves the model.

Run: python train.py
"""

import os, sys, json, pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR  = os.path.join(BASE_DIR, 'data')
os.makedirs(MODEL_DIR, exist_ok=True)

sys.path.insert(0, DATA_DIR)
from intents import INTENTS


def build_training_data():
    X, y, metadata = [], [], {}
    for intent in INTENTS:
        tag = intent['tag']
        metadata[tag] = {
            'domain':       intent['domain'],
            'responses':    intent['responses'],
            'quick_replies': intent.get('quick_replies', []),
        }
        for pattern in intent['patterns']:
            X.append(pattern.lower())
            y.append(tag)
    return X, y, metadata


def train_model(X, y):
    print(f"\n[TRAIN] Training on {len(X)} patterns across {len(set(y))} intents...")

    # TF-IDF with character + word n-grams for better fuzzy matching
    tfidf = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 4),
        max_features=5000,
        sublinear_tf=True,
    )

    # Word n-gram vectorizer
    tfidf_word = TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )

    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import Normalizer

    # Ensemble of LR + SVM
    lr  = LogisticRegression(C=5.0, max_iter=1000, random_state=42)
    svm = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000, random_state=42))
    rf  = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

    # We'll train two pipelines and pick the best
    pipeline_lr = Pipeline([
        ('tfidf', TfidfVectorizer(
            analyzer='char_wb', ngram_range=(2,4),
            max_features=8000, sublinear_tf=True)),
        ('clf', lr)
    ])

    pipeline_svm = Pipeline([
        ('tfidf', TfidfVectorizer(
            analyzer='word', ngram_range=(1,2),
            max_features=8000, sublinear_tf=True)),
        ('clf', svm)
    ])

    # Cross-validate both
    scores_lr  = cross_val_score(pipeline_lr,  X, y, cv=5, scoring='accuracy')
    scores_svm = cross_val_score(pipeline_svm, X, y, cv=5, scoring='accuracy')

    print(f"  Logistic Regression CV Accuracy: {scores_lr.mean():.4f} ± {scores_lr.std():.4f}")
    print(f"  SVM CV Accuracy               : {scores_svm.mean():.4f} ± {scores_svm.std():.4f}")

    # Train both on full data
    pipeline_lr.fit(X, y)
    pipeline_svm.fit(X, y)

    best = pipeline_lr if scores_lr.mean() >= scores_svm.mean() else pipeline_svm
    best_name = "Logistic Regression" if scores_lr.mean() >= scores_svm.mean() else "SVM"
    print(f"\n  ✅ Best model: {best_name}")

    # Final eval on held-out split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    best_eval = Pipeline(best.steps)
    best_eval.fit(X_train, y_train)
    y_pred = best_eval.predict(X_test)
    print(f"\n[EVAL] Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Return model trained on ALL data
    best.fit(X, y)
    return best, pipeline_lr, pipeline_svm


def save_artifacts(model, model_lr, model_svm, metadata, labels):
    # Save primary model
    with open(os.path.join(MODEL_DIR, 'intent_model.pkl'), 'wb') as f:
        pickle.dump(model, f)

    # Save metadata (responses, quick replies, domain)
    with open(os.path.join(MODEL_DIR, 'intent_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    # Save label list
    with open(os.path.join(MODEL_DIR, 'labels.json'), 'w') as f:
        json.dump(labels, f)

    print(f"\n[SAVE] Models saved to models/")


def main():
    print("="*55)
    print("  MULTI-COMPANY CHATBOT – INTENT MODEL TRAINING")
    print("="*55)

    X, y, metadata = build_training_data()
    labels = sorted(list(set(y)))

    print(f"\n[DATA] Intents: {len(labels)}")
    print(f"[DATA] Patterns: {len(X)}")
    print(f"[DATA] Domains: {set(i['domain'] for i in INTENTS)}")

    model, model_lr, model_svm = train_model(X, y)
    save_artifacts(model, model_lr, model_svm, metadata, labels)

    print("\n✅ Training complete! Run: python app.py")


if __name__ == '__main__':
    main()
