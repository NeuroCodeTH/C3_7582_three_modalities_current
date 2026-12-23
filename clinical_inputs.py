"""Current C3-7582 clinical, CST, FDC/SDC adjustment and visit-roster inputs."""

import csv
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/data02/linzhenzong/GB2/Pan-neuro")
DEFAULT_CLINICAL = ROOT / (
    "C3/C3_clinical_cst_7582_20261213_123250_575247/"
    "C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed_7582.csv"
)
DEFAULT_MEAN_SDC = ROOT / "C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv"
DEFAULT_SOURCE_RUN = ROOT / "C3_CV/results_c3_7582/run_20261213_154153"
TIMEPOINTS = ("m3", "m6", "m12")
EXPECTED_VISITS = {"m3": 7490, "m6": 7358, "m12": 7128}
COVARIATES = (
    "gender", "age", "a_nihss", "h_mrs", "h_stroke", "log_volume",
    "d_hypt", "d_diab", "d_lipid", "cst_load(%)", "mean_fdc", "mean_sdc",
)
CATEGORICAL = ("gender", "h_mrs", "h_stroke", "d_hypt", "d_diab", "d_lipid")
CONTINUOUS = ("age", "a_nihss", "log_volume", "cst_load(%)", "mean_fdc", "mean_sdc")
MISSING = {"", "na", "n/a", "nan", "null", "none", "<na>"}


def file_reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_csv(path):
    """Use the original CSV strings to preserve numeric patient IDs exactly."""
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                header = next(csv.reader(f))
            if len(set(c.strip().casefold() for c in header)) != len(header):
                raise ValueError(f"Duplicate column headers: {path}")
            return pd.read_csv(path, dtype=str, encoding=encoding, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode CSV: {path}")


def column(frame, name):
    matches = [c for c in frame if c.strip().casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Expected one column {name!r}; found {matches}")
    return matches[0]


def normalize_ids(series, label="patient"):
    """Normalize a numeric ID without floating-point rounding or fuzzy matching."""
    def normalize(value):
        try:
            number = Decimal(str(value).strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label}: invalid numeric patient ID") from exc
        if not number.is_finite() or number != number.to_integral_value() or number <= 0:
            raise ValueError(f"{label}: missing, non-positive or noninteger patient ID")
        return str(int(number))

    result = series.map(normalize)
    if result.duplicated().any():
        raise ValueError(f"{label}: duplicate normalized patient IDs")
    return result


def clean_code(value):
    if pd.isna(value) or str(value).strip().casefold() in MISSING:
        return None
    text = str(value).strip().casefold()
    try:
        number = Decimal(text)
        if number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    except InvalidOperation:
        pass
    return text


def float_values(series):
    """Parse measurement values as floats, including the archived extreme negative SDC."""
    return series.map(lambda value: np.nan if pd.isna(value) or str(value).strip().casefold() in MISSING
                      else float(str(value).strip())).astype(float)


def load_corrected_sdc_roi(path, audit_dir=None):
    """Read all SDC patients, with canonical ROI_001..ROI_156 and negative values set to zero.

    Returns (corrected_roi_dataframe, patient_qc_dataframe), each indexed by
    normalized patient ID. Missing ROI values stay missing. QC includes each
    patient's negative ROI count, original minimum, missing and zero ROI counts.
    """
    source = read_csv(path)
    source.index = pd.Index(normalize_ids(source[column(source, "subject_id")], "SDC ROI"), name="id")
    roi = [column(source, f"ROI_{i:03d}") for i in range(1, 157)]
    extras = [c for c in source if re.fullmatch(r"ROI_\d+", c.strip(), re.I) and c not in roi]
    if extras:
        raise ValueError(f"Unexpected ROI columns in SDC table: {extras}")
    values = source[roi].apply(float_values)
    values.columns = [f"ROI_{i:03d}" for i in range(1, 157)]
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Infinite SDC ROI values")
    negative = values.lt(0)
    qc = pd.DataFrame({
        "negative_roi_count": negative.sum(axis=1),
        "minimum_before_correction": values.min(axis=1),
    })
    values = values.clip(lower=0)
    qc["n_missing_roi"] = values.isna().sum(axis=1)
    qc["n_zero_roi"] = values.eq(0).sum(axis=1)
    if audit_dir is not None:
        audit_dir = Path(audit_dir)
        audit_dir.mkdir(parents=True, exist_ok=True)
        qc.loc[qc.negative_roi_count.gt(0)].to_csv(audit_dir / "SDC_negative_correction.csv")
    return values, qc


def read_mean_sdc(path, clinical_ids, audit_dir):
    """Equal-weight mean of exactly 156 ROI values, with negative values corrected to 0."""
    values, qc = load_corrected_sdc_roi(path)
    qc["in_clinical_roster"] = values.index.isin(clinical_ids)
    qc.loc[qc.negative_roi_count.gt(0)].to_csv(audit_dir / "SDC_negative_correction.csv")
    mean = values.mean(axis=1, skipna=False).rename("mean_sdc")
    summary = pd.DataFrame({
        "mean_sdc": mean,
        "n_missing_roi": values.isna().sum(axis=1),
        "n_zero_roi": values.eq(0).sum(axis=1),
    }).reindex(clinical_ids)
    summary["sdc_id_matched"] = summary.index.isin(mean.index)
    summary.to_csv(audit_dir / "mean_SDC_4S156.csv")
    n_negative_clinical = int((qc.negative_roi_count.gt(0) & qc.in_clinical_roster).sum())
    audit = {
        **file_reference(path), "n_source": len(mean), "n_clinical": len(clinical_ids),
        "n_clinical_matched": int(summary.sdc_id_matched.sum()),
        "n_clinical_valid": int(summary.mean_sdc.notna().sum()),
        "n_negative_roi_values": int(qc.negative_roi_count.sum()),
        "n_negative_clinical_patients": n_negative_clinical,
        "min_corrected": float(summary.mean_sdc.min()), "max_corrected": float(summary.mean_sdc.max()),
        "definition": "mean of 156 ROI values including zeros; negative ROI values set to zero before mean; missing ROI makes patient mean missing",
    }
    return summary.mean_sdc, audit


def load_clinical(clinical_csv, mean_sdc_csv, audit_dir, expected_count=7582):
    """Load current clinical/CST/outcomes and recompute mean SDC from its ROI CSV."""
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    raw = read_csv(clinical_csv)
    raw.index = pd.Index(normalize_ids(raw[column(raw, "selected_id")], "clinical"), name="id")
    if len(raw) != expected_count:
        raise ValueError(f"Expected {expected_count} unique IDs in latest clinical table; got {len(raw)}")
    clinical = pd.DataFrame(index=raw.index)
    qc = []

    def values(name):
        return raw[column(raw, name)].map(clean_code)

    def number(name, lower=None, upper=None, integer=False, target=None):
        text = values(name)
        result = pd.to_numeric(text, errors="coerce").astype(float)
        good = np.isfinite(result)
        if lower is not None:
            good &= result.ge(lower)
        if upper is not None:
            good &= result.le(upper)
        if integer:
            good &= result.mod(1).eq(0)
        invalid = text.notna() & ~good
        result = result.where(good)
        key = target or name
        clinical[key] = result
        qc.append({
            "variable": key, "source": name, "n_valid": int(result.notna().sum()),
            "n_missing_raw": int(text.isna().sum()), "n_invalid": int(invalid.sum()),
            "invalid_codes": json.dumps(text[invalid].value_counts().to_dict()),
            "min": result.min(), "max": result.max(),
        })

    for name in CATEGORICAL:
        text = values(name)
        levels = set(text.dropna())
        if name == "h_mrs":
            allowed = set(map(str, range(6)))
        elif name == "h_stroke":
            # Matches the checked 12/18 latest-clinical coding exactly.
            allowed = {"1", "2"}
        else:
            allowed = levels if any(levels <= a for a in ({"0", "1"}, {"1", "2"})) else set()
        if not levels or not levels <= allowed:
            raise ValueError(f"Unexpected {name} category coding {sorted(levels)}; verify the data dictionary")
        clinical[name] = text
        qc.append({
            "variable": name, "source": name, "n_valid": int(text.notna().sum()),
            "n_missing_raw": int(text.isna().sum()), "n_invalid": 0,
            "levels": json.dumps(text.value_counts().to_dict()),
        })
    number("age", lower=0)
    number("a_nihss", lower=0, upper=42, integer=True)
    number("lesion_volume_mm3", lower=0, target="volume_mm3")
    clinical["volume_ml"] = clinical.volume_mm3 / 1000.0
    clinical["log_volume"] = np.log1p(clinical.volume_ml)
    qc.append({"variable": "log_volume", "source": "log1p(lesion_volume_mm3 / 1000)",
               "n_valid": int(clinical.log_volume.notna().sum())})
    number("cst_load(%)", lower=0, upper=100)
    for visit in TIMEPOINTS:
        number(visit + "_mrs", lower=0, upper=6, integer=True)
    clinical["mean_sdc"], sdc_audit = read_mean_sdc(mean_sdc_csv, clinical.index, audit_dir)
    qc.append({
        "variable": "mean_sdc", "source": str(mean_sdc_csv),
        "n_valid": int(clinical.mean_sdc.notna().sum()),
        "n_missing_raw": int(clinical.mean_sdc.isna().sum()), "n_invalid": 0,
        "min": clinical.mean_sdc.min(), "max": clinical.mean_sdc.max(),
    })
    pd.DataFrame(qc).to_csv(audit_dir / "clinical_source_QC.csv", index=False)
    cov = [name for name in COVARIATES if name != "mean_fdc"]
    clinical.loc[clinical[cov].isna().any(axis=1), cov].isna().astype(int).to_csv(
        audit_dir / "missing_clinical_covariates.csv"
    )
    audit = {
        "clinical_source": file_reference(clinical_csv), "n_clinical": len(clinical),
        "n_complete_clinical_covariates_without_mean_fdc": int(clinical[cov].notna().all(axis=1).sum()),
        "n_valid_cst": int(clinical["cst_load(%)"].notna().sum()),
        "n_valid_outcomes_all_7582": {t: int(clinical[t + "_mrs"].notna().sum()) for t in TIMEPOINTS},
        "mean_sdc_source": sdc_audit,
        "clinical_policy": "all clinical covariates, CST and outcomes from latest total clinical table; log1p lesion volume in mL; categorical coding preserved",
    }
    return clinical, audit


def load_fdc_rosters(source_run, features, audit_dir, expected_counts=None):
    """Read FDC imaging and original visit membership from prepared visit feature tables."""
    source_run, audit_dir = Path(source_run), Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    expected_counts = EXPECTED_VISITS if expected_counts is None else expected_counts
    names = [*features, "mean_fdc"]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate FDC feature names")
    visit_ids = {}
    audit = {"source_run": str(source_run.resolve()), "visits": {}}
    pooled = None
    for visit in TIMEPOINTS:
        path = source_run / "inputs" / f"FDNT_absFDC_FisherZ_4S156_s156_{visit}.csv"
        raw = read_csv(path)
        raw.index = pd.Index(normalize_ids(raw[column(raw, "id")], f"FDC {visit}"), name="id")
        visit_ids[visit] = raw.index.copy()
        if len(raw) != expected_counts[visit]:
            raise ValueError(f"{visit}: original visit roster expected {expected_counts[visit]} people; got {len(raw)}")
        matrix = raw[[column(raw, name) for name in names]].copy()
        matrix.columns = names
        matrix = matrix.apply(float_values)
        if np.isinf(matrix.to_numpy()).any() or matrix.mean_fdc.lt(0).any():
            raise ValueError(f"{visit}: invalid absolute FDC feature or mean FDC")
        if pooled is None:
            pooled = matrix
        else:
            overlap = pooled.index.intersection(matrix.index)
            if not np.allclose(pooled.loc[overlap], matrix.loc[overlap], rtol=1e-10, atol=1e-12, equal_nan=True):
                raise ValueError(f"{visit}: overlapping patient FDC features differ across visit files")
            pooled = pd.concat([pooled, matrix.loc[~matrix.index.isin(pooled.index)]], axis=0)
        audit["visits"][visit] = {
            **file_reference(path), "n_visit": len(matrix),
            "n_fdc_nt_complete": int(matrix[list(features)].notna().all(axis=1).sum()),
            "n_mean_fdc_valid": int(matrix.mean_fdc.notna().sum()),
        }
    if expected_counts == EXPECTED_VISITS and len(pooled) != 7523:
        raise ValueError(f"Expected 7,523 unique original imaging patients; got {len(pooled)}")
    audit["n_fdc_union"] = len(pooled)
    audit["n_fdc_union_complete"] = int(pooled.notna().all(axis=1).sum())
    pd.DataFrame([{"visit": t, **v} for t, v in audit["visits"].items()]).to_csv(
        audit_dir / "fdc_visit_input_QC.csv", index=False
    )
    return pooled, visit_ids, audit


def select_visit_ids(clinical, fdc_df, original_visit_ids, policy="original"):
    """Select visit eligibility; outcomes always come from current clinical table."""
    missing = fdc_df.index.difference(clinical.index)
    if len(missing):
        raise ValueError(f"Latest clinical table is missing {len(missing)} original imaging patients")
    if policy == "original":
        return {t: pd.Index(original_visit_ids[t], name="id") for t in TIMEPOINTS}
    if policy == "latest":
        imaging = clinical.loc[fdc_df.index]
        return {t: imaging.index[imaging[t + "_mrs"].notna()] for t in TIMEPOINTS}
    raise ValueError(f"Unsupported visit policy: {policy}")
