# app/inference.py
# Purpose: load artifacts, validate/transform user rows, and predict with your LGBM model.

import os
import json
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import joblib

ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "app/artifacts")


def _load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


class HousePriceModel:
    """
    - Enforces your 81-feature schema (keeps only known features, adds missing ones).
    - Fills numeric NAs with the training medians you saved.
    - Encodes categoricals using the training encoders you saved. Unseen values -> -1.
    - Preserves the exact training column order before predicting.
    """

    def __init__(self, artifact_dir: str = ARTIFACT_DIR):
        # load schema: feature_cols, cat_cols, num_cols
        schema_path = os.path.join(artifact_dir, "schema.json")
        encoders_path = os.path.join(artifact_dir, "encoders.json")
        medians_path = os.path.join(artifact_dir, "medians.json")
        model_path = os.path.join(artifact_dir, "model.pkl")

        if not all(os.path.exists(p) for p in [schema_path, encoders_path, medians_path, model_path]):
            raise FileNotFoundError(
                "Artifacts missing. Expected files in app/artifacts/: "
                "schema.json, encoders.json, medians.json, model.pkl"
            )

        schema = _load_json(schema_path)
        self.feature_cols: List[str] = schema["feature_cols"]
        self.cat_cols: List[str] = schema["cat_cols"]
        self.num_cols: List[str] = schema["num_cols"]

        self.encoders: Dict[str, List[str]] = _load_json(encoders_path)        # {col: [class1, class2, ...]}
        self.medians: Dict[str, float] = _load_json(medians_path)              # {num_col: median}
        self.model = joblib.load(model_path)                                   # LightGBM regressor

        # build quick lookup maps for cat columns: value -> index
        self._cat_maps: Dict[str, Dict[str, int]] = {
            col: {cls: i for i, cls in enumerate(self.encoders[col])}
            for col in self.cat_cols
        }

    def _transform(self, rows: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Accepts arbitrary dict rows (user may provide any subset).
        - Unknown keys are dropped (strict schema).
        - Missing known features are added and filled (medians for numeric, "None" for cats -> mapped).
        """
        # keep only known features per row
        clean_rows = [{k: v for k, v in r.items() if k in self.feature_cols} for r in rows]
        df = pd.DataFrame(clean_rows)

        # ensure every expected feature exists
        for c in self.feature_cols:
            if c not in df.columns:
                df[c] = np.nan

        # categorical handling
        for col in self.cat_cols:
            # treat missing as "None", cast to str, map to encoder index
            s = df[col].astype(object).where(pd.notnull(df[col]), None)
            s = s.fillna("None").astype(str)
            mapping = self._cat_maps[col]
            df[col] = s.map(mapping).fillna(-1).astype(int)  # unseen -> -1

        # numeric handling
        for col in self.num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(self.medians[col])

        # exact training order
        return df[self.feature_cols]

    def predict(self, rows: List[Dict[str, Any]]) -> List[float]:
        X = self._transform(rows)
        preds = self.model.predict(X)  # 1D array of floats (SalePrice)
        return [float(p) for p in preds]
