"""
Trains a small RandomForest classifier on a synthetic dataset and saves:
  - model.joblib        the trained model
  - reference.npz       a sample of "known good" training data, used later
                         as the baseline distribution for drift detection

Run once at image build time (see Dockerfile) or manually:
    python train_model.py
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

RANDOM_STATE = 42
N_FEATURES = 6
FEATURE_NAMES = [f"feature_{i}" for i in range(N_FEATURES)]


def main():
    X, y = make_classification(
        n_samples=4000,
        n_features=N_FEATURES,
        n_informative=4,
        n_redundant=1,
        n_classes=2,
        class_sep=1.2,
        random_state=RANDOM_STATE,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)

    acc = clf.score(X_test, y_test)
    print(f"Test accuracy: {acc:.3f}")

    joblib.dump(clf, "model.joblib")

    # Keep a reference sample of the TRAINING distribution. This is the
    # "ground truth" we compare incoming production traffic against when
    # checking for drift. 1000 rows is plenty for a stable KS test.
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_train), size=min(1000, len(X_train)), replace=False)
    reference_sample = X_train[idx]

    np.savez(
        "reference.npz",
        data=reference_sample,
        feature_names=np.array(FEATURE_NAMES),
    )
    print(f"Saved model.joblib and reference.npz ({reference_sample.shape[0]} reference rows)")


if __name__ == "__main__":
    main()
