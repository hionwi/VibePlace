"""Train the original two-second FT64 on one 75/25 record split within each surface and pose."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import train_surface_2s as original
from train_surface_2s import FeatureBank, SurfaceTransformer, base, preset_config, torch


SPLIT_SEED = 20261129


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=original.CACHE)
    parser.add_argument("--baseline", type=Path, default=original.RUN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)

    data, manifest = original.load_data(args.cache)
    y, groups, poses = (data[k] for k in ("y", "groups", "pose"))
    run = base.read_json(args.baseline / "run.json")
    if base.digest(args.cache / "manifest.json") != run["cache_sha256"]:
        raise ValueError("Feature cache differs from the original run")
    for name, expected in run["source_sha256"].items():
        if base.digest(Path(original.__file__).parent / name) != expected:
            raise ValueError(f"Original training module differs: {name}")
    with (args.cache / "records.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["parent_record_id"] for r in rows]
    assert len(rows) == len(y) == len(set(ids))
    for i, row in enumerate(rows):
        assert (int(row["row_index"]), int(row["group"]), int(row["class_index"]), int(row["pose"])) == (i, groups[i], y[i], poses[i])

    rng = np.random.default_rng(SPLIT_SEED)
    is_test = np.zeros(len(rows), dtype=bool)
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        test_count = (len(members) + 3) // 4
        is_test[rng.permutation(members)[:test_count]] = True
    train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    assert (len(train), len(test)) == (20999, 7000)
    assert np.array_equal(np.bincount(groups[test]), np.full(28, 250))
    assert np.array_equal(np.bincount(y[test]), np.full(7, 1000))
    old_fit = base.read_json(args.baseline / "deployment/fit.json")
    epochs, seed = int(old_fit["selected_epoch"]), int(old_fit["seed"])
    assert epochs == 7 and run["architecture"] == preset_config("ft64")
    protocol = {"split_seed":SPLIT_SEED, "split_rng":"NumPy PCG64, group IDs ascending; take first ceil(n/4) shuffled rows as test",
                "input_window_seconds":[0,2], "features":data["tabular"].shape[1],
                "classes":manifest["classes"], "architecture":run["architecture"], "settings":base.SETTINGS,
                "model_seed":seed, "epochs_fixed_before_test":epochs,
                "normalization":"Training rows only", "initialization":"Fresh random weights",
                "cache_manifest_sha256":run["cache_sha256"], "original_run_signature":run["signature"],
                "train_rows":len(train), "test_rows":len(test), "code_sha256":base.digest(__file__),
                "split_sha256":hashlib.sha256(is_test.tobytes()).hexdigest()}
    if (out / "protocol.json").exists() and base.read_json(out/"protocol.json") != protocol:
        raise ValueError("Output directory belongs to a different experiment")
    base.write_json(out / "protocol.json", protocol)
    signature = base.digest(out / "protocol.json")
    with (out / "split.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["row_index","record_id","surface","pose","placement_group","split"])
        for i,row in enumerate(rows):
            writer.writerow([i,ids[i],row["surface"],poses[i],groups[i],"test" if is_test[i] else "train"])
    print(f"Split: {len(train)} train, {len(test)} test, 28 strata; fitting for {epochs} epochs", flush=True)
    bank = FeatureBank(data, torch.device("cuda"))
    original.train_split(data, bank, train, None, seed, epochs, out/"fit", signature)
    ckpt=torch.load(out/"fit/model.pt",map_location="cpu",weights_only=True)
    assert ckpt["run_signature"]==signature and ckpt["epochs"]==epochs
    model=SurfaceTransformer(ckpt["model_config"]).to(bank.device)
    model.load_state_dict(ckpt["state_dict"])
    bank.set_normalization(ckpt["normalization"])
    stats, logits=base.evaluate(model,bank,test,y,groups)
    predicted=logits.argmax(1)
    correct=int(np.sum(predicted==y[test]))

    old_path=args.baseline/"oof_predictions.npz"
    if base.digest(old_path) != base.read_json(args.baseline/"COMPLETED.json")["files"]["oof_predictions.npz"]:
        raise ValueError("Archived held-out predictions failed checksum")
    with np.load(old_path) as previous:
        assert np.array_equal(previous["parent_index"],np.arange(len(y)))
        for field in ("y","groups","pose"):
            assert np.array_equal(previous[field],data[field])
        old_pred=previous["logits"].argmax(1)
    old_correct=(old_pred==y)
    matched_correct=int(old_correct[test].sum())
    new_ok=predicted==y[test]
    stats.update({"correct":correct,"incorrect":len(test)-correct,
                  "report_baseline":{"records":len(y),"correct":int(old_correct.sum()),"accuracy":float(old_correct.mean())},
                  "matched_baseline":{"records":len(test),"correct":matched_correct,"accuracy":float(old_correct[test].mean())},
                  "delta_percentage_points_full":100*(stats["accuracy"]-old_correct.mean()),
                  "delta_percentage_points_matched":100*(stats["accuracy"]-old_correct[test].mean()),
                  "old_wrong_new_correct":int((~old_correct[test]&new_ok).sum()),
                  "old_correct_new_wrong":int((old_correct[test]&~new_ok).sum())})
    np.savez_compressed(out/"predictions.npz",rows=test,y=y[test],groups=groups[test],pose=poses[test],logits=logits,prior_oof_pred=old_pred[test])
    base.write_json(out/"metrics.json",stats)
    base.marker(out,"COMPLETED.json",signature,["protocol.json","split.csv","fit/fit.json","fit/model.pt","metrics.json","predictions.npz"])
    print(f"Test {correct}/{len(test)}. Old test subset {matched_correct}/{len(test)}. Difference from original pooled accuracy {stats['delta_percentage_points_full']:.5f} pp.",flush=True)


if __name__=="__main__":
    main()
