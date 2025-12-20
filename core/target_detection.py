import numpy as np
import pandas as pd

def detect_target_column(df):
    candidate_cols = [c for c in df.columns if df[c].nunique() < 20]
    candidate_cols = [c for c in candidate_cols if not c.lower().startswith("id")]

    if len(candidate_cols) == 1:
        return candidate_cols[0], candidate_cols

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if numeric_cols.any() and candidate_cols:
        scores = {}
        for col in candidate_cols:
            scores[col] = df[numeric_cols].corrwith(
                pd.factorize(df[col])[0]
            ).abs().sum()
        return max(scores, key=scores.get), candidate_cols

    return None, candidate_cols
