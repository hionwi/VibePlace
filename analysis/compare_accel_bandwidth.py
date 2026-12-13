"""Compare acceleration spectral bandwidths with the original two-second FT64 evaluation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import train_surface_2s as original
import train_surface_transformer as train
from surface_transformer import SurfaceTransformer, preset_config
from train_surface_transformer_first_1500ms import FeatureBank

VARIANTS = ("wide20", "wide50", "original20")


def normalization(x, rows):
    total = np.zeros(x.shape[1], np.float64)
    square = np.zeros_like(total)
    for selected in train.chunks(rows, 256):
        value = np.asarray(x[selected], dtype=np.float64)
        total += value.sum(0)
        square += (value * value).sum(0)
    mean = total / len(rows)
    std = np.maximum(np.sqrt(np.maximum(square / len(rows) - mean * mean, 0)), 1e-6)
    return {"tabular_mean": mean.astype(np.float32), "tabular_std": std.astype(np.float32)}


def fit(x, y, groups, bank, cfg, training, validation, seed, epochs, out, signature):
    out.mkdir(parents=True, exist_ok=True)
    if train.verify_marker(out, "COMPLETED.json", signature):
        return train.read_json(out / "fit.json")["selected_epoch"]
    start = time.monotonic()
    train_groups = np.unique(groups[training])
    if validation is not None and np.intersect1d(train_groups, groups[validation]).size:
        raise ValueError("Placement overlaps training and validation")
    norm = normalization(x, training)
    train.seed_everything(seed)
    rng = np.random.default_rng(seed)
    bank.set_normalization(norm)
    model = SurfaceTransformer(cfg).to(bank.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.SETTINGS["learning_rate"],
                                  weight_decay=train.SETTINGS["weight_decay"])
    weights = train.group_weights(groups[training])
    best, selected_epoch, history = None, epochs, []
    for epoch in range(1, epochs + 1):
        loss = train.train_epoch(model, optimizer, bank, training, weights, rng)
        row = {"epoch": epoch, "training_loss": loss}
        if validation is not None:
            score, _ = train.evaluate(model, bank, validation, y, groups)
            row.update(validation_accuracy=score["group_balanced_accuracy"], validation_loss=score["group_balanced_cross_entropy"])
            if train.better(score, best):
                best, selected_epoch = score, epoch
        history.append(row)
        if validation is not None and epoch - selected_epoch >= train.SETTINGS["patience"]:
            break
    files = ["fit.json"]
    if validation is None:
        train.save_torch(out / "model.pt", {"state_dict":model.state_dict(), "train_groups":train_groups.tolist(),
                          "normalization":{k:torch.tensor(v) for k,v in norm.items()},
                          "model_config":cfg, "signature":signature})
        files.append("model.pt")
    train.write_json(out / "fit.json", {"seed":seed, "selected_epoch":selected_epoch, "history":history,
                     "train_groups":train_groups.tolist(), "validation_groups":[] if validation is None else np.unique(groups[validation]).tolist()})
    train.marker(out, "COMPLETED.json", signature, files)
    print(f"{out.parent.parent.name}/{out.parent.name}/{out.name}: epoch {selected_epoch} of {len(history)}, {time.monotonic()-start:.1f}s", flush=True)
    return selected_epoch


def evaluate_variant(x, y, groups, pose, dest, signature):
    if train.verify_marker(dest, "COMPLETED.json", signature):
        return
    bank = FeatureBank({"tabular":x, "y":y}, torch.device("cuda"))
    cfg = preset_config("ft64", tabular_features=x.shape[1])
    seeds = train.SETTINGS["seed_base"]
    epochs_by_fold = []
    for outer in range(4):
        selected = []
        for inner in range(4):
            if inner == outer:
                continue
            rows = np.flatnonzero((pose != outer) & (pose != inner))
            selected.append(fit(x, y, groups, bank, cfg, rows, np.flatnonzero(pose == inner),
                                seeds+100*outer+10*inner, train.SETTINGS["maximum_epochs"],
                                dest/f"outer_{outer}"/f"inner_{inner}", signature))
        epochs = math.ceil(np.median(selected))
        epochs_by_fold.append(epochs)
        fit(x, y, groups, bank, cfg, np.flatnonzero(pose != outer), None, seeds+100*outer+99,
            epochs, dest/f"outer_{outer}"/"refit", signature)

    logits = np.full((len(y), len(train.EXPECTED_CLASSES)), np.nan, np.float32)
    seen = np.zeros(len(y), dtype=bool)
    for outer in range(4):
        test = np.flatnonzero(pose == outer)
        cp = torch.load(dest/f"outer_{outer}"/"refit"/"model.pt", map_location="cpu", weights_only=True)
        if set(cp["train_groups"]) & set(groups[test].tolist()) or cp["signature"] != signature or seen[test].any():
            raise ValueError("Test fold overlap or unexpected checkpoint")
        model = SurfaceTransformer(cp["model_config"]).to(bank.device)
        model.load_state_dict(cp["state_dict"])
        bank.set_normalization(cp["normalization"])
        _, logits[test] = train.evaluate(model, bank, test, y, groups)
        seen[test] = True
    if not seen.all() or not np.isfinite(logits).all():
        raise ValueError("Invalid out-of-fold coverage")
    scores = train.metrics(y, logits, groups)
    scores.update(correct=int((logits.argmax(1)==y).sum()), refit_epochs=epochs_by_fold,
                  feature_count=int(x.shape[1]), model_parameters=model.learned_parameter_count())
    np.savez_compressed(dest/"oof_predictions.npz", logits=logits, y=y, groups=groups, pose=pose, parent_index=np.arange(len(y)))
    train.write_json(dest/"metrics.json", scores)
    train.marker(dest, "COMPLETED.json", signature, ["oof_predictions.npz", "metrics.json"])
    print(f"{dest.name}: {scores['correct']}/{len(y)}, {scores['accuracy']:.6f}", flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--archived-run", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.enabled=False
    torch.use_deterministic_algorithms(True)
    data, m = original.load_data(args.baseline_cache)
    original_run = train.read_json(args.archived_run/"run.json")
    if train.digest(args.baseline_cache/"manifest.json")!=original_run["cache_sha256"]:
        raise ValueError("Unexpected original feature cache")
    if not train.verify_marker(args.archived_run,"COMPLETED.json",original_run["signature"]):
        raise ValueError("Archived baseline is incomplete")
    for filename, checksum in original_run["source_sha256"].items():
        if train.digest(Path(original.__file__).parent / filename) != checksum:
            raise ValueError(f"Unexpected original source {filename}")
    features = train.read_json(args.features/"features.json")
    if features["band_file_sha256"] != train.digest(args.features/"motion-bands.npz"):
        raise ValueError("Motion cache hash mismatch")
    if features["baseline_manifest_sha256"]!=original_run["cache_sha256"] or features["min_raw_event_rate_hz"]<=200:
        raise ValueError("Mismatched source cache or insufficient observed event rate for 100 Hz")
    with np.load(args.features/"motion-bands.npz",allow_pickle=False) as inp:
        coarse, fine = inp["coarse"], inp["fine"]
    ref, y, groups, pose = (data[k] for k in ("tabular","y","groups","pose"))
    if coarse.shape!=(len(y),20) or fine.shape!=(len(y),50) or not np.array_equal(ref[:,88:], fine[:,:20]):
        raise ValueError("Original low-frequency bands or dimensions differ")
    inputs = {"wide20":np.column_stack([ref[:,:88], coarse]), "wide50":np.column_stack([ref, fine[:,20:]]), "original20":ref}
    comparison_settings = {"variants":list(VARIANTS),"base_model":"FT64","settings":train.SETTINGS,
        "interval_seconds":[0,2], "test":"entire pose held out; three rotating inner validation poses; median inner best epoch per outer fold",
        "variant_definitions":{"wide20":"20 x 5 Hz 0-100 Hz; keeps 108 inputs", "wide50":"50 x 2 Hz 0-100 Hz; preserves all 108 old inputs plus 30 new bands", "original20":"20 x 2 Hz 0-40 Hz; unchanged original cache"},
        "original_run_signature":original_run["signature"], "legacy_source_hashes":original_run["source_sha256"],
        "motion_features":features["band_file_sha256"],"source":train.digest(Path(__file__)),
        "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"classes":m["classes"]}
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=args.output/"protocol.json"
    if protocol.exists() and train.read_json(protocol)!=comparison_settings:
        raise ValueError("Run directory already has a different protocol")
    train.write_json(protocol,comparison_settings)
    print(f"Starting matched evaluation on {comparison_settings['gpu']}; {len(y)} records",flush=True)
    for variant in VARIANTS:
        signature=hashlib.sha256((variant+train.digest(protocol)).encode()).hexdigest()
        if not np.array_equal(inputs[variant][:,:88],ref[:,:88]):
            raise ValueError("Audio/time-domain motion columns changed")
        evaluate_variant(inputs[variant], y, groups, pose, args.output/variant, signature)
    with np.load(args.archived_run/"oof_predictions.npz",allow_pickle=False) as old:
        for k, val in (("y",y),("groups",groups),("pose",pose),("parent_index",np.arange(len(y)))):
            if not np.array_equal(old[k],val):
                raise ValueError("Archived test row order mismatch")
        old_pred=old["logits"].argmax(1)
    report={"records":len(y),"placement_groups":int(len(np.unique(groups))),"features":features,
            "classes":m["classes"],"pose_order":m["pose_order"],"archived_correct":int((old_pred==y).sum()),
            "protocol_sha256":train.digest(protocol),"variants":{}}
    for variant in VARIANTS:
        loc=args.output/variant
        stats=train.read_json(loc/"metrics.json")
        with np.load(loc/"oof_predictions.npz",allow_pickle=False) as pred_file:
            pred=pred_file["logits"].argmax(1)
        ok, old_ok=pred==y,old_pred==y
        def counts(mask):
            return {"n":int(mask.sum()),"correct":int(ok[mask].sum()),"archived_correct":int(old_ok[mask].sum()),
                    "fixed":int((ok[mask]&~old_ok[mask]).sum()),"lost":int((~ok[mask]&old_ok[mask]).sum())}
        report["variants"][variant]={k:stats[k] for k in ("correct","accuracy","macro_f1","model_parameters","feature_count","refit_epochs")}
        report["variants"][variant].update(paired=counts(np.ones(len(y),bool)),by_class={c:counts(y==i) for i,c in enumerate(m["classes"])},
            by_pose=[counts(pose==i) for i in range(4)], by_placement=[counts(groups==i) for i in range(28)],
            predictions_differ_from_archive=int((pred!=old_pred).sum()),oof_sha256=train.digest(loc/"oof_predictions.npz"))
    train.write_json(args.output/"comparison.json",report)
    print("All three full evaluations complete",flush=True)


if __name__=="__main__":
    main()

