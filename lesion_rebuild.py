#!/usr/bin/env python3
"""Recover lesion–NT Fisher Z features for the current C3 imaging roster.

Use the current C3 nonzero mask definition before nearest-neighbour resampling to
4S156. Calculate lesion volume fraction in each parcel, correlate that vector
with each PET map on their common finite parcels, and Fisher transform. All
patients are recalculated by default, with the historical threshold-0.5 values
available for coverage and difference checks.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


DEFAULT_LESION_Z = Path("/data02/linzhenzong/c3/Lesion_NT_4S156/04_lesion_NT_Z_matrix.csv")
DEFAULT_LESION_DIR = Path("/data02/linzhenzong/c3/C3_aftercheck/LesionMNI1mm")
DEFAULT_FALLBACK_LESION_DIR = Path("/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/LesionMNI1mm")
DEFAULT_ATLAS = Path(
    "/data01/home/tanghui/4satlas/tpl-MNI152NLin6Asym/"
    "tpl-MNI152NLin6Asym_atlas-4S156Parcels_res-01_dseg.nii.gz"
)
DEFAULT_PET_DIR = Path("/data01/home/tanghui/hansen_receptors/data/PET_parcellated/atlas_4S156")
N_ROI = 156
SHORT_NAMES = ("5HT1A", "5HT1B", "5HT2A", "5HT4", "5HT6", "5HTT", "A4B2", "GABAA_BZ", "mGluR5")
FEATURES = (
    "5ht1a_way_hc36_savli",
    "5ht1b_p943_hc65_gallezot",
    "5ht2a_cimbi_hc29_beliveau",
    "5ht4_sb20_hc59_beliveau",
    "5ht6_gsk_hc30_radhakrishnan",
    "5htt_dasb_hc100_beliveau",
    "a4b2_flubatine_hc30_hillmer",
    "gabaa-bz_flumazenil_hc16_norgaard",
    "mglur5_abp_hc22_rosaneto",
)
MASK_NAME = re.compile(r"([0-9]+)_Lesion2MNI1mmNL\.nii(?:\.gz)?", re.IGNORECASE)
ID_NAME = re.compile(r"(?:(?:sub|lesion)[_-])?([0-9]+)(?:\.0+|_Lesion2MNI1mmNL(?:\.nii(?:\.gz)?)?)?", re.IGNORECASE)


def compact(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def normalize_id(value):
    """Read the original numeric or MNI-filename identifier without float conversion."""
    match = ID_NAME.fullmatch(re.split(r"[/\\]", str(value).strip())[-1])
    if match is None or int(match[1]) <= 0:
        raise ValueError(f"Invalid integer C3 ID: {value!r}")
    return str(int(match[1]))


def roster_index(ids):
    index = pd.Index([normalize_id(value) for value in ids], name="id")
    if index.empty or not index.is_unique:
        raise ValueError("Lesion target roster must be nonempty with unique patient IDs")
    return index


def find_unique_column(frame, aliases, source):
    names = {compact(alias) for alias in aliases}
    candidates = [col for col in frame if compact(col) in names]
    if len(candidates) != 1:
        raise ValueError(f"{source}: expected one column matching {sorted(names)}, found {candidates}")
    return candidates[0]


def load_pet_matrix(pet_dir=DEFAULT_PET_DIR):
    """Return the nine Hansen PET vectors, indexed by ROI 1..156, including known NaNs."""
    pet_dir = Path(pet_dir)
    files = defaultdict(list)
    for path in pet_dir.glob("*.csv"):
        files[compact(path.name)].append(path)
    result = pd.DataFrame(index=pd.Index(range(1, N_ROI + 1), name="ROI"))
    for feature in FEATURES:
        matches = files[compact(f"{feature}_parcellated.csv")]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one PET CSV for {feature} in {pet_dir}, found {len(matches)}")
        path = matches[0]
        table = pd.read_csv(path)
        roi_col = find_unique_column(table, ["ROI"], path)
        value_col = find_unique_column(table, ["mean_den", "mean_density"], path)
        labels = pd.to_numeric(table[roi_col], errors="raise")
        if (labels.isna().any() or labels.duplicated().any() or
                not labels.isin(range(1, N_ROI + 1)).all()):
            raise ValueError(f"{path}: invalid, duplicate, or out-of-range ROI labels")
        values = pd.to_numeric(table[value_col], errors="raise").replace([np.inf, -np.inf], np.nan)
        series = pd.Series(values.to_numpy(), index=labels.astype(int)).reindex(result.index)
        if series.notna().sum() < 3 or series.std(ddof=0) == 0:
            raise ValueError(f"{path}: PET map has too few finite or varying ROI values")
        result[feature] = series
    return result


def calculate_similarity(burden, nt):
    """Return signed Fisher Z and finite ROI count, preserving undefined correlations as NaN."""
    from scipy.stats import pearsonr

    x = np.asarray(burden, dtype=float)
    y = np.asarray(nt, dtype=float)
    if x.shape != (N_ROI,) or y.shape != (N_ROI,):
        raise ValueError("Lesion/PET vectors must each contain 156 ROI values")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, len(x)
    r = pearsonr(x, y)[0]
    return float(np.arctanh(np.clip(r, -0.999999, 0.999999))), len(x)


def read_archive(path, ids):
    """Read short-name or full-name historical Fisher-Z tables in canonical order."""
    if path is None or not Path(path).is_file():
        return pd.DataFrame(np.nan, index=ids, columns=FEATURES), 0
    table = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    # Historical wide table has lesion_id as the exported row index. Some newer
    # exports include an explicit subject_id, so use the preferred column first.
    normalized_headers = [compact(col) for col in table]
    id_col = None
    for header in ("id", "subjectid", "lesionid", "patientid", "selectedid", "coden", "unnamed0"):
        hits = [col for col, token in zip(table, normalized_headers) if token == header]
        if len(hits) > 1:
            raise ValueError(f"{path}: duplicate patient-ID headers")
        if hits:
            id_col = hits[0]
            break
    if id_col is None:
        raise ValueError(f"{path}: expected a patient ID column")
    source_ids = roster_index(table[id_col])
    if compact(id_col) == "unnamed0":
        ordered = sorted(int(value) for value in source_ids)
        if ordered == list(range(1, len(ordered) + 1)):
            raise ValueError(f"{path}: unnamed first column appears to be row numbers")
    columns = []
    for short, feature in zip(SHORT_NAMES, FEATURES):
        aliases = [short, feature, f"fisher_z_{short}", f"{short}_fisher_z", f"fisher_z_{feature}", f"{feature}_fisher_z"]
        columns.append(find_unique_column(table, aliases, path))
    values = table[columns].apply(pd.to_numeric, errors="raise").astype(float)
    values.columns = FEATURES
    values.index = source_ids
    return values.replace([np.inf, -np.inf], np.nan).reindex(ids), len(values)


def read_archived_coverage(lesion_csv, ids):
    """Inspect original ROI burden/voxel QC when the historical auxiliary files exist."""
    result = pd.DataFrame(index=ids)
    if lesion_csv is None:
        return result
    folder = Path(lesion_csv).parent
    roi_path = folder / "01_lesion_ROI_burden.csv"
    qc_path = folder / "07_lesion_ROI_QC.csv"
    if roi_path.is_file():
        columns = [f"ROI_{i:03d}" for i in range(1, N_ROI + 1)]
        raw = pd.read_csv(roi_path, usecols=["subject_id", *columns], dtype={"subject_id": str})
        raw.index = roster_index(raw.pop("subject_id"))
        values = raw[columns].apply(pd.to_numeric, errors="raise").reindex(ids)
        result["archive_roi_burden_sd"] = values.std(axis=1, ddof=0, skipna=False)
        result["archive_n_affected_roi"] = values.gt(0).sum(axis=1).where(values.notna().all(axis=1))
    if qc_path.is_file():
        columns = [f"ROI_{i:03d}_lesion_voxels" for i in range(1, N_ROI + 1)]
        raw = pd.read_csv(qc_path, usecols=["subject_id", "total_lesion_voxels", *columns], dtype={"subject_id": str})
        raw.index = roster_index(raw.pop("subject_id"))
        raw = raw.apply(pd.to_numeric, errors="raise").reindex(ids)
        result["archive_resampled_lesion_voxels"] = raw["total_lesion_voxels"]
        result["archive_in_atlas_voxels"] = raw[columns].sum(axis=1, skipna=False)
    return result


def load_atlas(atlas_path):
    import nibabel as nib

    image = nib.load(str(atlas_path))
    data = np.asarray(image.dataobj)
    if data.ndim != 3 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError(f"{atlas_path}: invalid 3D 4S156 label image")
    positive = data > 0
    labels = np.unique(data[positive])
    if len(labels) != N_ROI or not np.equal(labels, np.floor(labels)).all():
        raise ValueError(f"{atlas_path}: expected 156 positive integer labels, found {len(labels)}")
    # Match the historical sorted atlas-label to PET ROI-index mapping.
    roi_index = np.zeros(image.shape, dtype=np.uint8)
    roi_index[positive] = np.searchsorted(labels, data[positive]) + 1
    roi_total = np.bincount(roi_index[positive], minlength=N_ROI + 1)[1:]
    voxel_volume = float(abs(np.linalg.det(image.affine[:3, :3])))
    if not np.isfinite(voxel_volume) or voxel_volume <= 0:
        raise ValueError(f"{atlas_path}: invalid voxel volume")
    return image, roi_index, roi_total, voxel_volume


def find_masks(ids, folders):
    """The current mask directory takes priority; identify ambiguity within a directory."""
    remaining = set(ids)
    results = {}
    for folder in dict.fromkeys(Path(folder) for folder in folders if folder is not None):
        if not remaining or not folder.is_dir():
            continue
        candidates = defaultdict(list)
        for path in folder.rglob("*.nii*"):
            match = MASK_NAME.fullmatch(path.name)
            if match and path.is_file():
                subject_id = normalize_id(match[1])
                if subject_id in remaining:
                    candidates[subject_id].append(path)
        results.update({key: sorted(paths) for key, paths in candidates.items()})
        remaining.difference_update(candidates)
    return results


def extract_burden(path, atlas, roi_index, roi_total, voxel_volume, threshold=None):
    import nibabel as nib
    from nibabel.processing import resample_from_to

    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError("Lesion mask must be a 3D MNI image")
    original = np.asarray(image.dataobj)
    finite = np.isfinite(original)
    nonzero = finite & (original != 0)
    gt_half = finite & (original > 0.5)
    native = nonzero if threshold is None else (gt_half if threshold == 0.5 else finite & (original > threshold))
    source_positive = int(np.count_nonzero(native))
    # Binarize native masks first, consistent with the current C3 lesion QC. For
    # nearest-neighbour interpolation a binary mask keeps every selected voxel.
    if image.shape == atlas.shape and np.array_equal(image.affine, atlas.affine):
        mask = native
    else:
        binary_image = nib.Nifti1Image(native.astype(np.uint8), image.affine)
        resampled = resample_from_to(binary_image, (atlas.shape, atlas.affine), order=0, mode="constant", cval=0)
        mask = np.asarray(resampled.dataobj) > 0
    in_atlas = mask & (roi_index > 0)
    counts = np.bincount(roi_index[in_atlas], minlength=N_ROI + 1)[1:]
    burden = counts / roi_total
    total = int(mask.sum())
    overlap = int(counts.sum())
    qc = {
        "source_positive_voxels": source_positive,
        "native_nonzero_voxels": int(nonzero.sum()),
        "native_gt_0_5_voxels": int(gt_half.sum()),
        "native_nonfinite_voxels": int(finite.size - finite.sum()),
        "resampled_positive_voxels": total,
        "lesion_volume_ml_atlas_grid": total * voxel_volume / 1000.0,
        "in_atlas_voxels": overlap,
        "fraction_lesion_in_atlas": overlap / total if total else np.nan,
        "n_affected_roi": int(np.count_nonzero(counts)),
        "roi_burden_sd": float(np.std(burden)),
    }
    return burden, qc


def write_checkpoint(scores, rows, out_dir, threshold, *, complete):
    """Write a restart matrix and per-ID QC atomically within the run directory."""
    qc = pd.DataFrame(rows).set_index("id").reindex(scores.index) if rows else pd.DataFrame(index=scores.index)
    if "status" not in qc:
        qc["status"] = "pending"
    qc["status"] = qc["status"].fillna("pending")
    qc["n_current_valid"] = scores.notna().sum(axis=1)
    qc["complete_nine"] = qc["n_current_valid"].eq(len(FEATURES))
    for name, frame in (("lesion_nt_fisher_z_checkpoint.csv", scores), ("lesion_nt_checkpoint_qc.csv", qc)):
        path = out_dir / name
        temp = path.with_name(path.name + ".tmp")
        frame.to_csv(temp)
        temp.replace(path)
    manifest_path = out_dir / "lesion_nt_checkpoint_manifest.json"
    temp = manifest_path.with_name(manifest_path.name + ".tmp")
    manifest = {"threshold": threshold, "features": FEATURES, "n_target": len(scores),
                "n_processed": int(qc["status"].ne("pending").sum()),
                "n_complete_nine": int(qc["complete_nine"].sum()), "complete": complete}
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp.replace(manifest_path)


def rebuild_lesion_scores(
    ids, *, out_dir, lesion_csv=DEFAULT_LESION_Z, lesion_dir=DEFAULT_LESION_DIR,
    atlas_path=DEFAULT_ATLAS, pet_dir=DEFAULT_PET_DIR,
    fallback_lesion_dir=DEFAULT_FALLBACK_LESION_DIR, recalculate_all=True,
    threshold=None, archive_matches_method=False,
):
    """Return aligned fixed-nine lesion Fisher Z and matching per-patient QC.

    Recalculate all values from checked images by default. A nonempty lesion
    that overlaps no 4S156 parcel yields a constant zero burden and undefined
    Pearson correlations. It remains NaN, with the precise reason in the QC.
    A partial rebuild may reuse a compatible archived matrix. Threshold None
    selects every finite nonzero native voxel, matching the current C3 definition.
    """
    if threshold is not None and (not np.isfinite(threshold) or not 0 <= threshold < 1):
        raise ValueError("Lesion threshold must be None or a finite number in [0,1)")
    ids = roster_index(ids)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archived, n_archive = read_archive(lesion_csv, ids)
    complete = archived.notna().all(axis=1)
    if not recalculate_all and complete.any() and threshold != 0.5 and not archive_matches_method:
        raise ValueError("Partial rebuild requires threshold 0.5 (historical method) or explicit confirmation that the archive used the chosen threshold")
    scores = archived.copy()
    targets = ids if recalculate_all else ids[~complete.to_numpy()]
    # Pending cases never carry values from an incompatible historical method.
    scores.loc[targets] = np.nan
    print(f"Lesion–NT: target {len(ids)}, complete archived {int(complete.sum())}, recompute {len(targets)}", flush=True)
    rows = []
    for subject_id in ids.difference(targets, sort=False):
        rows.append({"id": subject_id, "status": "reused_valid_archive",
                     "n_archive_valid": int(archived.loc[subject_id].notna().sum())})
    write_checkpoint(scores, rows, out_dir, threshold, complete=False)
    if len(targets):
        from nibabel.filebasedimages import ImageFileError
        from nibabel.spatialimages import HeaderDataError

        atlas, roi_index, roi_total, voxel_volume = load_atlas(atlas_path)
        pet = load_pet_matrix(pet_dir)
        masks = find_masks(targets, (lesion_dir, fallback_lesion_dir))
        expected_errors = (OSError, EOFError, ValueError, ImageFileError, HeaderDataError, np.linalg.LinAlgError)
        for i, subject_id in enumerate(targets, 1):
            previous = archived.loc[subject_id]
            paths = masks.get(subject_id, [])
            row = {"id": subject_id, "n_archive_valid": int(previous.notna().sum()),
                   "n_mask_matches": len(paths), "mask_file": " | ".join(map(str, paths))}
            if len(paths) == 0:
                row["status"] = "missing_mask"
            elif len(paths) != 1:
                row["status"] = "ambiguous_mask"
            else:
                try:
                    burden, qc = extract_burden(paths[0], atlas, roi_index, roi_total, voxel_volume, threshold)
                    row.update(qc)
                    if qc["source_positive_voxels"] == 0:
                        row["status"] = "nonfinite_mask" if qc["native_nonfinite_voxels"] > 0 else "empty_source_mask"
                    elif qc["resampled_positive_voxels"] == 0:
                        row["status"] = "empty_resampled_mask"
                    elif qc["in_atlas_voxels"] == 0:
                        row["status"] = "no_lesion_overlap_4S156"
                    elif qc["roi_burden_sd"] == 0:
                        row["status"] = "constant_lesion_roi_burden"
                    else:
                        values = {}
                        for feature in FEATURES:
                            value, n_roi = calculate_similarity(burden, pet[feature])
                            values[feature] = value
                            row[f"n_roi_{feature}"] = n_roi
                        scores.loc[subject_id, list(FEATURES)] = pd.Series(values)
                        valid_values = scores.loc[subject_id].notna()
                        if valid_values.all():
                            row["status"] = "rebuilt_complete"
                        else:
                            row["status"] = "undefined_pet_correlation"
                        overlap = valid_values & previous.notna()
                        if overlap.any():
                            row["max_abs_difference_from_archive"] = float(
                                (scores.loc[subject_id, overlap] - previous[overlap]).abs().max()
                            )
                except expected_errors as exc:
                    row.update(status="invalid_mask", reason=str(exc))
            rows.append(row)
            if i % 500 == 0:
                write_checkpoint(scores, rows, out_dir, threshold, complete=False)
            if i % 100 == 0 or i == len(targets):
                print(f"Lesion–NT masks processed {i}/{len(targets)}", flush=True)
    write_checkpoint(scores, rows, out_dir, threshold, complete=True)
    qc = pd.DataFrame(rows).set_index("id", verify_integrity=True).reindex(ids)
    historical_coverage_error = ""
    try:
        qc = qc.join(read_archived_coverage(lesion_csv, ids), how="left", validate="one_to_one")
    except (OSError, ValueError, KeyError) as exc:
        # Auxiliaries diagnose the old missing values. The current image feature
        # computation remains valid when historical QC files are unavailable.
        historical_coverage_error = str(exc)
    qc["n_current_valid"] = scores.notna().sum(axis=1)
    qc["complete_nine"] = qc["n_current_valid"].eq(len(FEATURES))
    scores.to_csv(out_dir / "lesion_nt_fisher_z_current.csv")
    qc.to_csv(out_dir / "lesion_nt_rebuild_qc.csv")
    qc.loc[~qc["complete_nine"]].to_csv(out_dir / "lesion_nt_missing.csv")
    summary = {
        "lesion_archive": str(lesion_csv) if lesion_csv else None,
        "lesion_dir": str(lesion_dir), "fallback_lesion_dir": str(fallback_lesion_dir) if fallback_lesion_dir else None,
        "atlas": str(atlas_path), "pet_dir": str(pet_dir), "features": FEATURES,
        "n_archive_rows_total": n_archive, "n_target": len(ids), "n_archive_complete": int(complete.sum()),
        "n_recalculated": len(targets), "n_complete_after": int(qc["complete_nine"].sum()),
        "recalculate_all": recalculate_all, "archive_matches_method": archive_matches_method,
        "status_counts": qc["status"].value_counts().to_dict(),
        "threshold": threshold, "native_mask_definition": "finite nonzero" if threshold is None else f"finite > {threshold}",
        "historical_coverage_error": historical_coverage_error,
        "definition": "Binary native mask, nearest-neighbour MNI resampling; 4S156 parcel lesion fraction vs each PET map, Pearson r over finite paired ROI, Fisher atanh(clip(r, ±0.999999))",
        "undefined": "No-variance lesion burden or PET correlations remain NaN",
    }
    (out_dir / "lesion_nt_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Lesion–NT complete after reconstruction: {summary['n_complete_after']}/{len(ids)}", flush=True)
    return scores, qc
