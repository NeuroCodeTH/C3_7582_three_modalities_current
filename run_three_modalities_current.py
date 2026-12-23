#!/usr/bin/env python3
"""Current C3-7582 FDC–NT, SDC–NT and lesion–NT PC1 vs ordinal mRS.

Read the new clinical/CST table, rebuild the imaging panels, and fit both the
maximum-available and strictly paired modality comparisons.
"""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import warnings

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests

import clinical_inputs as ci
import c3_sdc_nt_panel as sdc_panel
import lesion_rebuild as lesion


FEATURES = tuple(sdc_panel.FIXED_NINE)
MODALITIES = ("FDC_ABS", "SDC", "LESION")
DEFAULT_SDC_Z = ci.ROOT / "C3/C3_SDC_NT/4S156/SDC_NT_FisherZ_4S156.csv"
DEFAULT_SDC_PET = ci.ROOT / "C3/C3_SDC_NT/4S156/NT_receptor_matrix_4S156.csv"
DEFAULT_OUT = ci.ROOT / "C3_CV/results_C3_7582_three_modalities_current"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical-csv", type=Path, default=ci.DEFAULT_CLINICAL)
    parser.add_argument("--source-run", type=Path, default=ci.DEFAULT_SOURCE_RUN,
                        help="Prepared FDC imaging inputs and original visit memberships")
    parser.add_argument("--mean-sdc-csv", type=Path, default=ci.DEFAULT_MEAN_SDC,
                        help="Original 156-ROI SDC matrix, not a patient-level mean table")
    parser.add_argument("--sdc-nt-csv", type=Path, default=DEFAULT_SDC_Z,
                        help="Previous SDC–NT Fisher Z for comparison with reconstructed scores")
    parser.add_argument("--sdc-pet-csv", type=Path, default=DEFAULT_SDC_PET)
    parser.add_argument("--allow-sdc-reference-mismatch", action="store_true",
                        help="Use newly computed SDC scores after confirming a real change in the ROI/PET source")
    parser.add_argument("--lesion-fisher-z", type=Path, default=lesion.DEFAULT_LESION_Z,
                        help="Previous lesion Z matrix for comparison or explicit same-method reuse")
    parser.add_argument("--lesion-dir", type=Path, default=lesion.DEFAULT_LESION_DIR)
    parser.add_argument("--fallback-lesion-dir", type=Path, default=lesion.DEFAULT_FALLBACK_LESION_DIR)
    parser.add_argument("--atlas", type=Path, default=lesion.DEFAULT_ATLAS)
    parser.add_argument("--pet-dir", type=Path, default=lesion.DEFAULT_PET_DIR)
    parser.add_argument("--lesion-threshold", type=float, default=None,
                        help="Default: finite nonzero voxels are lesions; 0.5 reproduces old threshold")
    parser.add_argument("--reuse-lesion-z", action="store_true",
                        help="Reuse complete rows of an explicitly supplied matrix calculated with the same mask rule")
    parser.add_argument("--visit-policy", choices=("original", "latest"), default="original",
                        help="Original Table 1 memberships 7490/7358/7128, or valid current outcomes in the 7523 imaging union")
    parser.add_argument("--expected-clinical-count", type=int, default=7582)
    parser.add_argument("--expected-visit-counts", type=int, nargs=3, default=(7490, 7358, 7128),
                        metavar=("N3", "N6", "N12"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Rebuild features and audit coverage before PCA/regression")
    parser.add_argument("--require-full", action="store_true",
                        help="Stop after coverage audit if any target visit lacks a common complete case")
    args = parser.parse_args()
    if args.reuse_lesion_z and args.lesion_fisher_z == lesion.DEFAULT_LESION_Z and args.lesion_threshold is None:
        parser.error("The old default lesion matrix used >0.5. Specify a newly computed same-method --lesion-fisher-z for reuse.")
    if args.reuse_lesion_z:
        if args.lesion_fisher_z.name == "lesion_nt_fisher_z_checkpoint.csv":
            manifest = args.lesion_fisher_z.with_name("lesion_nt_checkpoint_manifest.json")
        elif args.lesion_fisher_z.name == "lesion_nt_fisher_z_current.csv":
            manifest = args.lesion_fisher_z.with_name("lesion_nt_manifest.json")
        else:
            manifest = None
        if manifest is not None and manifest.is_file():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved.get("threshold") != args.lesion_threshold or tuple(saved.get("features", ())) != FEATURES:
                parser.error("The lesion checkpoint uses a different threshold or feature panel")
    return args


def save_csv(frame, path, *, index=False):
    frame.to_csv(path, index=index, encoding="utf-8-sig")


def load_sdc_pet(args):
    canonical = (lesion.load_pet_matrix(args.pet_dir).loc[:, list(FEATURES)]
                 if args.pet_dir.is_dir() else None)
    if args.sdc_pet_csv.is_file():
        table, _, audit = sdc_panel._read(args.sdc_pet_csv)
        roi = sdc_panel._key(table, audit["path"], sdc_panel.ROI_HEADERS, allow_unnamed=True)
        table = sdc_panel._roi_rows(table, roi, audit["path"])
        mapping = sdc_panel._feature_map(table, (), audit["path"], FEATURES)
        if set(mapping) != set(FEATURES):
            raise ValueError(f"Incomplete SDC PET maps: {sorted(set(FEATURES) - set(mapping))}")
        pet = sdc_panel._numeric(table[list(mapping.values())], audit["path"]).set_axis(list(mapping), axis=1)
        pet = pet.loc[:, list(FEATURES)]
        if canonical is not None:
            same = np.isclose(pet, canonical, rtol=1e-8, atol=1e-10, equal_nan=True)
            audit.update(hansen_path=str(args.pet_dir), n_roi_feature_differences=int((~same).sum()),
                         used="same Hansen individual ROI maps as lesion–NT")
            if not same.all():
                print("SDC PET export differs from Hansen maps; using the same Hansen maps as lesion–NT.", flush=True)
            return canonical, audit
        return pet, audit
    # The historical Hansen individual ROI files are another verified representation.
    if canonical is None:
        raise FileNotFoundError("Neither the SDC PET matrix nor the Hansen individual PET maps are available")
    return canonical, {"path": str(args.pet_dir), "source": "Hansen per-receptor ROI CSVs"}


def rebuild_sdc(args, roster, clinical, out):
    roi, qc = ci.load_corrected_sdc_roi(args.mean_sdc_csv)
    roi.columns = [int(column.split("_")[-1]) for column in roi.columns]
    roi = roi.reindex(roster)
    pet, pet_audit = load_sdc_pet(args)
    if list(roi.columns) != list(pet.index) or (pet.nunique() < 2).any():
        raise ValueError("SDC/PET ROI alignment or PET variation is invalid")
    means = roi.mean(axis=1, skipna=False)
    if not np.allclose(means, clinical.loc[roster, "mean_sdc"], rtol=1e-12, atol=1e-15, equal_nan=True):
        raise ValueError("Rebuilt SDC ROI values do not reproduce the corrected mean SDC covariate")
    # Historical clean-v2 method: signed Pearson across finite areas including zeros,
    # minimum 95% valid coverage on the patient and each PET support; Fisher Z.
    computed = sdc_panel._calculated_z(roi, pet, min_roi_fraction=.95).loc[:, list(FEATURES)]
    save_csv(computed, out / "SDC_NT_FisherZ_corrected_4S156.csv", index=True)
    unchanged = qc.reindex(roster).negative_roi_count.eq(0)
    comparison = []
    source = {"status": "missing_archive"}
    if args.sdc_nt_csv.is_file():
        archived, source = sdc_panel.load_panel(args.sdc_nt_csv, FEATURES)
        archived = archived.reindex(index=roster, columns=FEATURES)
        for feature in FEATURES:
            old, new = archived[feature], computed[feature]
            equal_support = unchanged & old.notna() & new.notna()
            diff = (old[equal_support] - new[equal_support]).abs()
            comparison.append({"feature": feature, "n_unchanged_compared": int(equal_support.sum()),
                               "max_abs_error_unchanged": float(diff.max()) if len(diff) else np.nan,
                               "n_unchanged_difference_gt_1e_6": int(diff.gt(1e-6).sum()),
                               "n_unchanged_archived_valid_lost": int((unchanged & old.notna() & new.isna()).sum()),
                               "n_archived_valid": int(old.notna().sum()), "n_recomputed_valid": int(new.notna().sum())})
        audit = pd.DataFrame(comparison)
        save_csv(audit, out / "SDC_NT_archived_vs_recomputed.csv")
        mismatch = (audit.n_unchanged_difference_gt_1e_6.gt(0) | audit.n_unchanged_archived_valid_lost.gt(0)).any()
        if mismatch:
            message = "SDC archive differs on uncorrected patients; see SDC_NT_archived_vs_recomputed.csv."
            if not args.allow_sdc_reference_mismatch:
                raise ValueError(message + " Verify ROI ordering and PET source. After confirming a real input change, use --allow-sdc-reference-mismatch.")
            print(message + " Using explicitly accepted reconstructed values.", flush=True)
    return computed, {"pet": pet_audit, "archive": source, "n_recomputed_complete": int(computed.notna().all(axis=1).sum()),
                      "n_negative_corrected_roster": int(qc.reindex(roster).negative_roi_count.gt(0).sum()),
                      "method": "negative ROI values set to zero; 95% finite-support signed Pearson/Fisher Z"}


def coverage_tables(clinical, matrices, visit_ids, lesion_qc):
    roster = pd.Index(sorted(set().union(*map(set, visit_ids.values())), key=int), name="id")
    valid = pd.DataFrame({mode: matrices[mode].reindex(roster).notna().all(axis=1) for mode in MODALITIES})
    valid["common"] = valid.all(axis=1)
    per_id = valid.rename(columns=lambda col: "complete_" + col)
    if lesion_qc is not None and not lesion_qc.empty:
        per_id = per_id.join(lesion_qc.add_prefix("lesion_"), how="left", validate="one_to_one")
    rows = []
    for timepoint, ids in visit_ids.items():
        base = clinical.loc[ids, [timepoint + "_mrs", *ci.COVARIATES]]
        complete_base = base.notna().all(axis=1)
        per_id[f"in_{timepoint}"] = per_id.index.isin(ids)
        per_id[f"base_complete_{timepoint}"] = complete_base.reindex(roster, fill_value=False)
        row = {"timepoint": timepoint, "n_reference": len(ids), "n_valid_mrs": int(base.iloc[:, 0].notna().sum()),
               "n_valid_cst": int(base["cst_load(%)"].notna().sum()), "n_complete_mrs_and_covariates": int(complete_base.sum())}
        for mode in (*MODALITIES, "common"):
            has_feature = valid.loc[ids, mode]
            row[f"n_complete_{mode}"] = int(has_feature.sum())
            row[f"n_model_{mode}"] = int((complete_base & has_feature).sum())
        rows.append(row)
    return valid, pd.DataFrame(rows), per_id


def fit_pc1(matrix, ids, mode, analysis):
    """Equivalent to StandardScaler + full-SVD PCA, oriented toward equal-positive maps."""
    frame = matrix.loc[ids, list(FEATURES)]
    x = frame.to_numpy(float)
    if len(x) < 20 or not np.isfinite(x).all():
        raise ValueError(f"{analysis}/{mode}: insufficient complete PCA observations")
    center, scale = x.mean(axis=0), x.std(axis=0, ddof=0)
    if (scale <= 0).any():
        raise ValueError(f"{analysis}/{mode}: constant map in PCA cohort")
    standardized = (x - center) / scale
    pca_center = standardized.mean(axis=0)
    _, singular, vt = np.linalg.svd(standardized - pca_center, full_matrices=False)
    weight = vt[0].copy()
    if weight.sum() < 0:
        weight *= -1
    raw = (standardized - pca_center) @ weight
    score_center, score_sd = raw.mean(), raw.std(ddof=1)
    if score_sd <= 0 or not np.isfinite(score_sd):
        raise ValueError(f"{analysis}/{mode}: invalid PC1 SD")
    score = pd.Series((raw - score_center) / score_sd, index=frame.index, name=mode)
    unit_weight = weight / scale / score_sd
    intercept = -(np.dot(center, unit_weight) + np.dot(pca_center, weight) / score_sd + score_center / score_sd)
    if not np.allclose(x @ unit_weight + intercept, score, atol=1e-10):
        raise ValueError("Frozen PC1 formula does not reproduce scores")
    variance = singular ** 2
    summary = {"analysis": analysis, "modality": mode, "n_pca": len(x),
               "explained_ratio": float(variance[0] / variance.sum()), "raw_pc1_sd_ddof1": float(score_sd),
               "orientation_cosine_equal_positive": float(weight.sum() / np.sqrt(len(weight)))}
    formula = pd.DataFrame({"analysis": analysis, "modality": mode, "feature": FEATURES,
                            "training_mean": center, "training_scale": scale, "pca_center": pca_center,
                            "pc1_loading": weight, "unit_pc1_fisher_z_weight": unit_weight,
                            "unit_pc1_intercept": intercept})
    return score, summary, formula


def build_baseline(frame, outcome):
    y = frame[outcome].astype(int)
    if len(y) < 20 or y.nunique() < 2:
        raise ValueError("Insufficient complete ordinal outcome observations")
    numeric = frame[list(ci.CONTINUOUS)].astype(float)
    scale = numeric.std(ddof=1)
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Constant or invalid continuous baseline covariate")
    numeric = (numeric - numeric.mean()) / scale
    categorical = pd.get_dummies(frame[list(ci.CATEGORICAL)].astype("category"), drop_first=True, dtype=float)
    if any(frame[name].nunique() < 2 for name in ci.CATEGORICAL):
        raise ValueError("A categorical baseline covariate has one observed level")
    return y, pd.concat([numeric, categorical], axis=1)


def fit_ordinal(y, x):
    augmented = np.column_stack([np.ones(len(x)), x.to_numpy()])
    if np.linalg.matrix_rank(augmented) != augmented.shape[1]:
        raise ValueError("Rank-deficient proportional-odds design")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = OrderedModel(y, x, distr="logit").fit(method="bfgs", maxiter=500, disp=False)
    if (not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.params).all() or
            not np.isfinite(fit.llf) or not np.isfinite(fit.bse).all()):
        raise ValueError("Ordinal model did not converge to finite estimates")
    return fit, " | ".join(sorted({str(w.message) for w in caught}))


def model_row(frame, outcome, score, baseline):
    y, x, base, warn0 = baseline
    if not y.index.equals(frame.index) or not score.index.equals(frame.index):
        raise ValueError("Mismatched baseline and extended-model patient IDs")
    sd = score.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Constant PC1 in model sample")
    fit, warn1 = fit_ordinal(y, x.assign(pc1=(score - score.mean()) / sd))
    lr = 2 * (fit.llf - base.llf)
    if len(fit.params) != len(base.params) + 1 or lr < -1e-4:
        raise ValueError("Invalid nested likelihood comparison")
    beta, se = float(fit.params["pc1"] / sd), float(fit.bse["pc1"] / sd)
    if se <= 0:
        raise ValueError("Invalid PC1 standard error")
    lo, hi = np.exp([beta - norm.ppf(.975) * se, beta + norm.ppf(.975) * se])
    return {"status": "ok", "n_model": len(frame), "n_mrs_levels": y.nunique(),
            "base_terms": len(ci.COVARIATES), "score_sd_model": sd,
            "beta_per_input_unit": beta, "se_per_input_unit": se,
            "or_per_input_unit": np.exp(beta), "or_per_input_unit_wald_low": lo, "or_per_input_unit_wald_high": hi,
            "llf_base": base.llf, "llf_extended": fit.llf, "aic_base": base.aic, "aic_extended": fit.aic,
            "delta_aic": fit.aic - base.aic, "lr_chi2": max(0, lr), "p_lrt": chi2.sf(max(0, lr), 1),
            "p_wald": 2 * norm.sf(abs(beta / se)), "warnings_base": warn0, "warnings_extended": warn1}


def run_models(analysis, clinical, matrices, visit_ids, valid, out):
    out.mkdir(exist_ok=False)
    scores, summaries, formulas = {}, [], []
    for mode in MODALITIES:
        ids = valid.index[valid["common" if analysis == "common_sample" else mode]]
        score, summary, formula = fit_pc1(matrices[mode], ids, mode, analysis)
        scores[mode] = score
        summaries.append(summary)
        formulas.append(formula)
    save_csv(pd.DataFrame(summaries), out / "pca_summary.csv")
    save_csv(pd.concat(formulas, ignore_index=True), out / "pca_formula.csv")
    save_csv(pd.concat(scores, axis=1), out / "pca_scores.csv", index=True)
    rows = []
    for timepoint, ids in visit_ids.items():
        outcome = timepoint + "_mrs"
        reference = clinical.loc[ids, [outcome, *ci.COVARIATES]].dropna()
        baselines = {}
        for mode in MODALITIES:
            eligible = reference.index[reference.index.isin(scores[mode].index)]
            frame = reference.loc[eligible]
            row = {"analysis": analysis, "modality": mode, "timepoint": timepoint,
                   "n_reference": len(ids), "n_model": len(frame)}
            try:
                sample = tuple(eligible)
                if sample not in baselines:
                    y, x = build_baseline(frame, outcome)
                    fit, warning_text = fit_ordinal(y, x)
                    baselines[sample] = (y, x, fit, warning_text)
                row.update(model_row(frame, outcome, scores[mode].loc[eligible], baselines[sample]))
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
                row.update(status="failed", reason=str(error))
            rows.append(row)
            print(f"{analysis} {timepoint} {mode}: N={len(frame)} {row['status']}", flush=True)
    results = pd.DataFrame(rows)
    for column in ("p_wald", "p_lrt"):
        values = results.reindex(columns=[column])[column]
        results[column + "_holm_9_tests"] = pd.Series(multipletests(values.fillna(1), method="holm")[1]).where(values.notna())
    if analysis == "common_sample":
        passed = results[results.status.eq("ok")]
        if not results.groupby("timepoint").n_model.nunique().eq(1).all() or not passed.groupby("timepoint").aic_base.nunique().eq(1).all():
            raise ValueError("Paired modality samples or fitted baselines disagree")
    save_csv(results, out / "pc1_mrs_ordinal.csv")
    return results


def main():
    args = parse_args()
    out = args.out_dir or DEFAULT_OUT / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    audit = {"status": "started", "visit_policy": args.visit_policy, "features": FEATURES,
             "covariates": ci.COVARIATES, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             "versions": {"python": sys.version.split()[0], **{k: version(k) for k in ("numpy", "pandas", "scipy", "statsmodels")}}}
    print(f"Results: {out}", flush=True)
    try:
        qc_dir = out / "input_qc"
        clinical, audit["clinical"] = ci.load_clinical(args.clinical_csv, args.mean_sdc_csv, qc_dir, args.expected_clinical_count)
        counts = dict(zip(ci.TIMEPOINTS, args.expected_visit_counts))
        fdc, original_ids, audit["fdc"] = ci.load_fdc_rosters(args.source_run, FEATURES, qc_dir, counts)
        visit_ids = ci.select_visit_ids(clinical, fdc, original_ids, args.visit_policy)
        clinical = clinical.join(fdc["mean_fdc"], validate="one_to_one")
        roster = pd.Index(sorted(set().union(*map(set, visit_ids.values())), key=int), name="id")
        print(f"Clinical n={len(clinical)}; pooled imaging n={len(roster)}; visits " +
              ", ".join(f"{t}={len(ids)}" for t, ids in visit_ids.items()), flush=True)
        sdc, audit["sdc"] = rebuild_sdc(args, roster, clinical, qc_dir)
        lesion_matrix, lesion_qc = lesion.rebuild_lesion_scores(
            roster, out_dir=qc_dir, lesion_csv=args.lesion_fisher_z, lesion_dir=args.lesion_dir,
            atlas_path=args.atlas, pet_dir=args.pet_dir, fallback_lesion_dir=args.fallback_lesion_dir,
            recalculate_all=not args.reuse_lesion_z, threshold=args.lesion_threshold,
            archive_matches_method=args.reuse_lesion_z,
        )
        matrices = {"FDC_ABS": fdc.loc[roster, list(FEATURES)], "SDC": sdc, "LESION": lesion_matrix.reindex(roster)}
        valid, coverage, patient_coverage = coverage_tables(clinical, matrices, visit_ids, lesion_qc)
        save_csv(coverage, out / "sample_counts.csv")
        save_csv(patient_coverage, qc_dir / "patient_coverage.csv", index=True)
        print(coverage.to_string(index=False), flush=True)
        audit["coverage"] = coverage.to_dict("records")
        audit["n_common_pca"] = int(valid.common.sum())
        audit["n_union"] = len(roster)
        audit["lesion_policy"] = "finite nonzero mask" if args.lesion_threshold is None else f"mask > {args.lesion_threshold}"
        audit["pca"] = "Separate nine-map PC1 for each modality; fit on unique pooled available or common patients; equal-positive sign; one pooled score SD"
        audit["models"] = "Proportional-odds regressions, 12 covariates, per-analysis Holm nine tests separately for Wald/LRT"
        if args.require_full and not coverage.n_model_common.eq(coverage.n_reference).all():
            raise ValueError("Full paired sample is unavailable; see sample_counts.csv and lesion QC")
        if args.check_only:
            audit["status"] = "checked"
            return 0
        available = run_models("full_available", clinical, matrices, visit_ids, valid, out / "full_available")
        common = run_models("common_sample", clinical, matrices, visit_ids, valid, out / "common_sample")
        audit["status"] = "complete" if pd.concat([available, common]).status.eq("ok").all() else "model_failure"
        return 0 if audit["status"] == "complete" else 2
    except Exception as exc:
        audit.update(status="failed", error=str(exc))
        raise
    finally:
        (out / "run_manifest.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
