"""Write one predicted class per input row, in input order."""
import argparse

import joblib
import pandas as pd

from train import FEATURES, MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", "-i", required=True)
    parser.add_argument("--output-path", "-o", required=True)
    args = parser.parse_args()

    data = pd.read_csv(args.input_path)
    predictions = joblib.load(MODEL).predict(data[FEATURES].fillna(0))
    pd.Series(predictions).to_csv(args.output_path, header=False, index=False)


if __name__ == "__main__":
    main()
