"""Fit the default logistic regression on the competition training data."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

FEATURES = [f"f{index}" for index in range(1, 13)]
MODEL = Path(__file__).with_name("baseline_model.joblib")


def main():
    train = pd.read_csv("train.csv")
    model = LogisticRegression()
    model.fit(train[FEATURES].fillna(0), train["label"])
    joblib.dump(model, MODEL)


if __name__ == "__main__":
    main()
