"""Recompute descriptive EER from saved trial scores; never fit or alter thresholds."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

from .sampling import read_json, sha, write_json


def eer(y, score):
    if not set(y) == {0, 1} or not np.isfinite(score).all():
        raise ValueError("EER requires finite scores and both genuine/impostor trials")
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    fnr = 1-tpr
    d = fpr-fnr
    upper = int(np.searchsorted(d, 0))
    if d[upper] == 0:
        value = fpr[upper]
    else:
        lower = upper-1
        fraction = -d[lower] / (d[upper]-d[lower])
        value = fpr[lower] + fraction*(fpr[upper]-fpr[lower])
    return {"eer_interpolated": float(value), "roc_auc": float(roc_auc_score(y, score)),
            "distinct_thresholds_including_full_rejection": len(fpr),
            "genuine": int(np.count_nonzero(y)), "impostor": int(len(y)-np.count_nonzero(y))}


def evaluate(path, unseen):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["owner"], r["query_subject"], r["character"], r["path"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate paired test trials")
    a = {}
    for subset, samples in (("all", rows), ("unseen_characters", [r for r in rows if r["character"] in unseen])):
        y = np.asarray([int(r["genuine"]) for r in samples])
        arms = {arm: eer(y, np.asarray([float(r[field]) for r in samples])) for arm, field in
                (("real_only", "real_only_score"), ("augmented", "augmented_score"))}
        a[subset] = {**arms, "eer_delta_augmented_minus_real_only":
                     arms["augmented"]["eer_interpolated"]-arms["real_only"]["eer_interpolated"]}
    return a


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired-trials", required=True, type=Path)
    p.add_argument("--protocol", default="verification/multitemplate_protocol.json", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    if a.out.exists():
        p.error("Use a new output path")
    unseen = set(read_json(a.protocol)["unseen_test_characters"])
    results = evaluate(a.paired_trials, unseen)
    write_json(a.out, {"trial_csv_sha256": sha(a.paired_trials), "protocol_sha256": sha(a.protocol),
                       "method": "all ROC thresholds, linear FPR/FNR intersection with tie groups intact",
                       "results": results, "limits": "Offline descriptive EER only. Original Dev threshold "
                       "and operating-point acceptance decisions were not recalibrated."})


if __name__ == "__main__":
    main()
