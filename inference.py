"""Load the supplied trusted artifact and run inference on its raw input schema."""

from hashlib import file_digest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "artifacts" / "inference_bundle.joblib"
BUNDLE_SHA256 = "a935a236ada1c31ce223202fae7a17836fc942b7994ec9e075bf205c57e1183f"
SKLEARN_VERSION = "1.8.0"


def load_bundle(path=BUNDLE_PATH):
    with Path(path).open("rb") as artifact:
        if file_digest(artifact, "sha256").hexdigest() != BUNDLE_SHA256:
            raise ValueError("The inference bundle does not match the trusted project export.")
        if sklearn.__version__ != SKLEARN_VERSION:
            raise ValueError(f"Install scikit-learn {SKLEARN_VERSION} to load the inference bundle.")
        artifact.seek(0)
        bundle = joblib.load(artifact)
    if bundle["version"] != SKLEARN_VERSION:
        raise ValueError("The inference bundle version is incompatible.")
    return bundle


def predict(bundle, values):
    if set(values) != set(bundle["columns"]):
        raise ValueError("All 14 inputs are required.")
    validated = {}
    for key, rules in bundle["schema"].items():
        value = values[key]
        if "choices" in rules:
            if value not in rules["choices"]:
                raise ValueError(f"Invalid category for {key}.")
        else:
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Enter a numeric value for {key}.") from error
            if not np.isfinite(value) or not rules["min"] <= value <= rules["max"]:
                raise ValueError(f"Out of dataset range: {key}.")
        validated[key] = value

    row = pd.DataFrame([validated], columns=bundle["columns"])
    processed = bundle["preprocessor"].transform(row).astype("float32")
    model = bundle["model"]
    probabilities = model.predict_proba(processed)[0]
    names = bundle["label_encoder"].inverse_transform(model.classes_)
    return names[probabilities.argmax()], pd.DataFrame({"Class": names, "Probability": probabilities})
