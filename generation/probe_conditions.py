"""Train only on real generator Train and audit label information in saved signals."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from itertools import chain

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .diagnostic_data import add_inputs, canonical, paired_inputs
from .sampling import write_json


def phase_features(x, points=64):
    """No original point count, original-rate frequency, timestamps or padding."""
    source = np.linspace(0, 1, len(x))
    target = np.linspace(0, 1, points)
    return np.stack([np.interp(target, source, x[:, i]) for i in range(6)], axis=1).ravel()


def arrays(items, key):
    values = [r["signal"] for r in items]
    return (np.stack([phase_features(x) for x in values]),
            np.log1p([len(x) for x in values])[:, None],
            np.asarray([r["key"][key] for r in items]))


def classifier():
    # Fixed before observing any Dev or generated scores.
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=2500, solver="lbfgs", random_state=42))


def metrics(y, predicted, labels, majority):
    conf = confusion_matrix(y, predicted, labels=labels)
    support = conf.sum(1)
    supported = support > 0
    acc = float(np.mean(y == predicted))
    return {"n": len(y), "accuracy": acc,
            "balanced_accuracy_supported_classes": float(np.mean(
                conf.diagonal()[supported] / support[supported])),
            "macro_f1_supported_classes": float(f1_score(
                y, predicted, labels=labels[supported], average="macro", zero_division=0)),
            "macro_f1_all_trained_classes": float(f1_score(
                y, predicted, labels=labels, average="macro", zero_division=0)),
            "class_support": support.tolist(), "label_order": labels.tolist(),
            "confusion_true_rows_predicted_columns": conf.tolist(),
            "uniform_random_accuracy": 1/len(labels),
            "train_majority_label": str(majority), "train_majority_accuracy": float(np.mean(y == majority))}


def score_input(signal_clf, length_clf, items, task_index, majority, predictions,
                task, split, source, pool=False):
    waveform, length, y = arrays(items, task_index)
    labels = signal_clf.classes_
    if not set(y) <= set(labels):
        raise ValueError("Evaluation has a class absent from real generator Train")
    wave_probs = signal_clf.predict_proba(waveform)
    length_probs = length_clf.predict_proba(length)
    if pool:
        groups = {}
        for i, r in enumerate(items):
            groups.setdefault(r["key"], []).append(i)
        how = [(key, indices) for key, indices in sorted(groups.items())]
    else:
        how = [(r["key"], [i]) for i, r in enumerate(items)]
    targets, wp, lp = [], [], []
    for key, ids in how:
        k = key[task_index]
        # Equal weight per pair, average class probabilities across its saved draws.
        w, l = (labels[np.argmax(probs[ids].mean(0))] for probs in (wave_probs, length_probs))
        targets.append(k)
        wp.append(w)
        lp.append(l)
        first = items[ids[0]]
        predictions.append({"task": task, "generator_split": split, "source": source,
                            "subject": key[0], "character": key[1],
                            "record_or_draw": "" if pool else first.get("replicate", first.get("file_path", "")),
                            "draws": len(ids), "truth": k,
                            "waveform_prediction": str(w), "length_only_prediction": str(l)})
    return {"phase_waveform": metrics(np.asarray(targets), np.asarray(wp), labels, majority),
            "length_only": metrics(np.asarray(targets), np.asarray(lp), labels, majority)}


def probe(a):
    manifest, _, real, by_key, run, selection = paired_inputs(a)
    train = real["train"]
    outputs, predictions = {}, []
    for task_index, task in enumerate(("subject", "character")):
        x, lengths, y = arrays(train, task_index)
        labels = manifest["dataset"]["subject_ids" if task == "subject" else "character_ids"]
        if len(set(y)) < 2 or set(y) != set(labels):
            raise ValueError(f"Real generator Train does not have the full {task} label inventory")
        counts = Counter(y)
        majority = min(counts, key=lambda label: (-counts[label], label))
        sc, lc = classifier().fit(x, y), classifier().fit(lengths, y)

        def assess(items, split, source, pool=False):
            return score_input(sc, lc, items, task_index, majority, predictions, task, split, source, pool)

        cohorts = {}
        for split, rows in real.items():
            split_result = {"real_all": assess(rows, split, "real_all"),
                            "real_records": len(rows),
                            "pair_status": "seen_in_probe_training" if split == "train" else "unseen_pair"}
            plants = canonical(rows)
            matched = [plants[key] for key in sorted(plants) if key in by_key]
            draws = [{**r, "key": key} for key in sorted(plants) for r in by_key.get(key, [])]
            split_result.update(matched_pairs=len(matched), generated_draws=len(draws),
                                draws_per_pair_histogram={str(k): v for k, v in
                                    Counter(len(by_key[r["key"]]) for r in matched).items()})
            if matched:
                split_result.update(real_matched=assess(matched, split, "real_matched"),
                                    generated_each_draw=assess(draws, split, "generated_each_draw"),
                                    generated_equal_weight_pair=assess(
                                        draws, split, "generated_equal_weight_pair", pool=True))
            cohorts[split] = split_result
        # Descriptive guardrail, not a statistical significance test.
        dev = cohorts["dev"]["real_all"]
        wd, ld = dev["phase_waveform"], dev["length_only"]
        simple_baseline = max(wd["uniform_random_accuracy"], wd["train_majority_accuracy"], ld["accuracy"])
        outputs[task] = {
            "training_records": len(train), "train_classes": len(labels),
            "real_dev_baseline_gate": {
                "waveform_accuracy": wd["accuracy"], "strongest_simple_baseline_accuracy": simple_baseline,
                "passes_descriptive_gate": bool(wd["accuracy"] >= simple_baseline+.05
                        and wd["balanced_accuracy_supported_classes"] > wd["uniform_random_accuracy"]),
                "rule": "Real Dev waveform accuracy >= strongest simple baseline + 5 pp, "
                        "and balanced accuracy on supported classes > uniform chance. "
                        "If false, generated results are weak evidence for this probe.",
            },
            "generator_split_results": cohorts,
        }
    a.output_dir.mkdir(parents=True)
    with (a.output_dir / "condition_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    write_json(a.output_dir / "condition_probes.json", {
        "sample_manifest_sha256": run["samples_sha256"], "selection": selection,
        "test_included": a.include_test, "training_scope": "real_generator_train_only",
        "tasks": outputs,
        "limits": [
            "Fixed multinomial logistic probes are fitted only on real generator Train, including their scalers. No sample or probe setting chosen on generated signals.",
            "Phase-waveform inputs resample the valid waveform to 64 points; they exclude recording length and padding but can retain dynamics correlated with duration.",
            "Length-only probe uses log(1+point count). Uniform and train-majority baselines are reported separately.",
            "Train pair scores are in-sample diagnostics, not evidence of generalization. Matched generator Dev is the primary condition comparison.",
            "Synthetic draws sharing one pair are correlated, not independent trials. Equal-weight pair pooling is also reported.",
            "Missing label classes in Dev are disclosed; both supported-class and all-trained-class macro F1 are available.",
            "Probe scores are condition diagnostics, not proof of perceptual realism or identity verification security.",
        ],
    })
    print(f"Saved real-Train-only condition probes to {a.output_dir}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    probe(p.parse_args(argv))


if __name__ == "__main__":
    main()
