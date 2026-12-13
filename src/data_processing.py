"""Build the fixed-condition, cycle-20 retrospective active-learning pool."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "reference/AL-anode-free/datasets/label_all_batches_feat.csv"
OUTPUT = ROOT / "data/processed"
TARGET = "norm_capacity_3"
CONDITIONS = {"conc_salt_1": 1, "theor_capacity": 150, "amt_electrolyte": 50}
SMILES = ["solv_comb_sm", "salt_comb_sm"]
KEY = SMILES + list(CONDITIONS)
FEATURES = [f"{kind}_ecfp_pca_{i}" for kind in ("solv", "salt") for i in range(10)]
FEATURES += ["mol_wt_solv", "mol_wt_salt", *CONDITIONS]


def load_raw_dataset(path=RAW):
    """Read the source without fitting transformations or imputing values."""
    return pd.read_csv(path)


def duplicates(frame, columns):
    """Count repeated groups and excess rows, treating missing keys as equal."""
    sizes = frame.groupby(columns, dropna=False).size()
    return {"groups": int((sizes > 1).sum()), "excess": len(frame) - len(sizes)}


def audit(frame):
    """Report finite-value statistics with sample standard deviations."""
    numeric = frame.select_dtypes(include="number")
    finite = numeric.replace([np.inf, -np.inf], np.nan)
    return {
        "rows": len(frame),
        "missing": frame.isna().sum().to_dict(),
        "infinite": np.isinf(numeric).sum().reindex(frame.columns, fill_value=0).to_dict(),
        "features": finite[FEATURES].agg(["mean", "std", "min", "max"]).T.to_dict("index"),
        "target": finite[TARGET].describe().to_dict(),
        "target_zero": int(frame[TARGET].eq(0).sum()),
        "below_zero": int((finite[TARGET] < 0).sum()),
        "above_one": int((finite[TARGET] > 1).sum()),
        "literal_key_duplicates": duplicates(frame, KEY),
        "vector_duplicates_including_missing": duplicates(frame, FEATURES),
        "complete_vector_duplicates": duplicates(finite.dropna(subset=FEATURES), FEATURES),
    }


def canonical(smiles):
    """Normalize equivalent salt or solvent SMILES before grouping."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol)


def clean_and_deduplicate(raw):
    """Return candidate means and audit. Reject ambiguous descriptor collisions."""
    summary = {"raw": audit(raw), "required_conditions": CONDITIONS,
               "conditions_by_salt": json.loads(raw.groupby(
                   [*CONDITIONS, "salt_comb_sm"], dropna=False
               ).size().reset_index(name="rows").to_json(orient="records")),
               "dropped_source_indices": {}}
    data = raw.copy()
    for reason, keep in [
        ("missing_identity", raw[SMILES].notna().all(axis=1)),
        ("nonfinite_features", np.isfinite(raw[FEATURES]).all(axis=1)),
        ("nonfinite_target", np.isfinite(raw[TARGET])),
        ("target_outside_0_1", raw[TARGET].between(0, 1)),
        ("different_conditions", raw[list(CONDITIONS)].eq(CONDITIONS).all(axis=1)),
    ]:
        valid = keep.loc[data.index]
        summary["dropped_source_indices"][reason] = data.index[~valid].tolist()
        data = data.loc[valid].copy()
    summary["dropped_counts"] = {k: len(v) for k, v in summary["dropped_source_indices"].items()}
    summary["filtered"] = audit(data)
    data["source_index"] = data.index
    for col in SMILES:
        data[col] = data[col].map(canonical)
    groups = data.groupby(KEY, sort=True)
    if groups[FEATURES].nunique().gt(1).any().any():
        raise ValueError("One canonical formulation has inconsistent descriptors")
    result = groups[FEATURES].first().drop(columns=list(CONDITIONS))
    result[TARGET] = groups[TARGET].mean()
    result["replicate_count"] = groups.size()
    for col in ["expt_test", "batch", "source_index"]:
        result[col] = groups[col].agg(lambda s: "|".join(map(str, s)))
    result = result.reset_index()
    if result.duplicated(FEATURES).any():
        raise ValueError("Distinct formulations share a feature vector")
    result.insert(0, "candidate_id", [f"C{i:04d}" for i in range(1, len(result)+1)])
    summary.update(final=audit(result), aggregated_rows=len(data)-len(result),
                   replicate_histogram=result.replicate_count.value_counts().to_dict(),
                   policy="Canonical SMILES + fixed conditions; average valid replicates. Keep zeros.",
                   scaling="Source PCA scores and physical values are not jointly standardized. Fit scaling only on observed rows per iteration.")
    return result, summary


def build_leak_free_tables(clean):
    """Only the 25 allowlisted inputs may enter the model. ID is a join key."""
    features = clean[["candidate_id", *FEATURES]].copy()
    labels = clean[["candidate_id", TARGET]].copy()
    metadata = clean[["candidate_id", *KEY, "expt_test", "batch", "replicate_count", "source_index"]].copy()
    assert len(FEATURES) == len(set(FEATURES)) == 25
    assert not any(c.startswith("norm_capacity_") or c in ("batch", "expt_test") for c in features)
    assert features.candidate_id.is_unique and not features.duplicated(FEATURES).any()
    assert not metadata.duplicated(KEY).any()
    assert np.isfinite(features[FEATURES]).all().all() and labels[TARGET].between(0, 1).all()
    return features, labels, metadata


def run(path=RAW, output=OUTPUT):
    """Write aligned tables and the machine-readable audit."""
    clean, summary = clean_and_deduplicate(load_raw_dataset(path))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("features", "labels", "metadata"), build_leak_free_tables(clean)):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "cleaning_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary


if __name__ == "__main__":
    run()
