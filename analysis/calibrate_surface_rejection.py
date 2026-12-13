"""Fit and validate the first-second support check without changing the trained Transformer.

Example: python analysis/calibrate_surface_rejection.py /path/to/tabular.npy
The file hash must match the archived training run. Only first seconds are used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/training-transformer-1s-20261007"
ASSETS = ROOT / "app/src/main/assets"
REPORT = ROOT / "artifacts/rejection-20261127"
# The support check uses mean spectral shape and time-domain acceleration. The
# field recordings showed large changes in frame-to-frame variance and motion
# spectral power on the same desk. The unchanged Transformer uses all 108 inputs.
COLUMNS = np.r_[0:32, 72:78, 84:88]
LABELS = ["bed", "clothes", "computerIron", "desk", "plasticChair", "sofa", "stone"]
MODEL = "vibeplace_transformer_1s_fp32.onnx"
DESIRED_POSITIVE_QUANTILE = .95
IMPOSTOR_QUANTILE = .05
MARGIN_QUANTILE = .025


def fingerprint(features108):
    values = features108[:, COLUMNS].astype(np.float64, copy=True)
    values[:, :32] -= values[:, :32].mean(axis=1, keepdims=True)
    return values


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def templates(features, y, groups):
    scale = np.maximum(features.std(axis=0), 1e-6)
    centers = []
    for group in np.unique(groups):
        idx = groups == group
        cls, = np.unique(y[idx])
        centers.append({"class_index": int(cls), "group": int(group), "values": np.median(features[idx], axis=0).tolist()})
    return {"scale": scale.tolist(), "prototypes": centers}


def distances(features, bank):
    by_class = np.full((len(features), len(LABELS)), np.inf)
    scale = np.asarray(bank["scale"])
    for center in bank["prototypes"]:
        delta = np.abs((features - center["values"]) / scale)
        d = (delta[:, :32].mean(axis=1) + delta[:, 32:].mean(axis=1)) / 2
        c = center["class_index"]
        by_class[:, c] = np.minimum(by_class[:, c], d)
    return by_class


def winners(scores):
    order = np.sort(scores, axis=1)
    return scores.argmax(axis=1), order[:, -1] - order[:, -2]


def fit(features, y, groups, pose, crossfit_logits):
    d = np.empty((len(features), len(LABELS)))
    for hold in np.unique(pose):
        current = pose == hold
        bank = templates(features[~current], y[~current], groups[~current])
        d[current] = distances(features[current], bank)
    pred, gap = winners(crossfit_logits)
    cuts, gaps, local_cuts = [], [], []
    for c in range(len(LABELS)):
        positive = d[y == c, c]
        impostor = d[y != c, c]
        # Use other surfaces to tighten the limit while retaining at least 90%
        # of same-surface distances in the calibration poses.
        limit = np.clip(np.quantile(impostor, IMPOSTOR_QUANTILE),
                        np.quantile(positive, .90), np.quantile(positive, DESIRED_POSITIVE_QUANTILE))
        cuts.append(float(limit))
        local_cuts.append(float(min(limit, np.quantile(impostor, .025))))
        gaps.append(float(np.quantile(gap[(pred == c) & (y == c)], MARGIN_QUANTILE)))
    return {**templates(features, y, groups), "max_distance": cuts, "local_max_distance": local_cuts,
            "min_logit_gap": gaps, "local_distance_ratio": .8}


def decide(features108, scores, bank):
    classes, gap = winners(scores)
    d = distances(fingerprint(features108), bank)[np.arange(len(classes)), classes]
    pass_d = d <= np.asarray(bank["max_distance"])[classes]
    pass_gap = gap >= np.asarray(bank["min_logit_gap"])[classes]
    return classes, gap, d, pass_d, pass_gap


def counts(y, pred, accepted):
    right = y == pred
    return {"n": len(y), "closed_correct": int(right.sum()), "correct_accepted": int((accepted & right).sum()),
            "wrong_accepted": int((accepted & ~right).sum()), "rejected": int((~accepted).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tabular", type=Path)
    args = parser.parse_args()
    manifest = json.loads((RUN / "cache_manifest.json").read_text(encoding="utf-8"))
    model_info = json.loads((RUN / "mobile/model_package.json").read_text(encoding="utf-8"))
    model_hash = hashlib.sha256((ASSETS / MODEL).read_bytes()).hexdigest()
    if (model_hash != model_info["sha256"] or model_info["classes"] != LABELS or
            hashlib.sha256(args.tabular.read_bytes()).hexdigest() != manifest["arrays"]["tabular"]["sha256"]):
        raise ValueError("Classifier, class order or feature cache differs from the archived run")
    oof = np.load(RUN / "oof_predictions.npz")
    index = oof["indices"][oof["segment_index"] == 0]
    n = len(oof["indices"])
    if not np.array_equal(np.sort(oof["indices"]), np.arange(n)):
        raise ValueError("Invalid outer-fold coverage")
    first = oof["segment_index"] == 0
    y, groups, pose, logits = [oof[k][first] for k in ("y", "groups", "pose", "logits")]
    all_features = np.load(args.tabular, mmap_mode="r")[index].astype(np.float64)
    x = fingerprint(all_features)
    if len(np.unique(oof["parent_index"][first])) != len(index) or len(np.unique(groups)) != 28:
        raise ValueError("Expected one first second per recording across 28 physical placements")
    model_pred, _ = winners(logits)
    accepts = np.zeros(len(y), dtype=bool)
    for hold in np.unique(pose):
        # Each inner model and its validation predictions exclude the entire outer pose.
        inner = np.full((n, len(LABELS)), np.nan)
        other = pose != hold
        for p in np.unique(pose[other]):
            with np.load(RUN / f"outer_{hold}/inner_{p}/ft64/validation_outputs.npz") as val:
                if not np.all(val["pose"] == p):
                    raise ValueError("Unexpected inner split")
                inner[val["indices"]] = val["logits"]
        training_logits = inner[index[other]]
        if not np.isfinite(training_logits).all() or np.isfinite(inner[index[~other]]).any():
            raise ValueError("Incorrect inner/outer separation")
        bank = fit(x[other], y[other], groups[other], pose[other], training_logits)
        _, _, _, support, margin = decide(all_features[~other], logits[~other], bank)
        accepts[~other] = support & margin
    report = {"protocol": "one first second per source recording; four nested held-out poses; all seven placements of the outer pose held out from classifier, support templates and thresholds",
              "summed": counts(y, model_pred, accepts),
              "per_surface": {name: counts(y[y == i], model_pred[y == i], accepts[y == i]) for i, name in enumerate(LABELS)},
              "per_pose": {str(p): counts(y[pose == p], model_pred[pose == p], accepts[pose == p]) for p in np.unique(pose)}}
    deployed = {"schema": 2, "model_sha256": model_hash, "class_ids": LABELS, "columns": COLUMNS.tolist(),
                **fit(x, y, groups, pose, logits)}
    write_json(ASSETS / "surface_support_1s.json", deployed)
    write_json(REPORT / "known_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
