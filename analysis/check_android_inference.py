"""Compare an installed VibePlace debug APK to the archived desktop model on one raw capture.

Install the app and instrumentation for the chosen model duration. Pass a directory containing
audio.wav, accelerometer.csv and metadata.json with a full aligned model window.
Requires numpy and onnxruntime. USB debugging is used only for this verification.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import uuid
import zipfile

import numpy as np
import onnxruntime as ort

from probe_baselines import accel_features, audio_features, read_accelerometer, read_audio
from calibrate_surface_rejection import ASSETS, decide


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    1: ROOT / "artifacts/training-transformer-1s-20261007/mobile/vibeplace_transformer_1s_fp32.onnx",
    2: ASSETS / "vibeplace_guided_20261127_2s_fp32.onnx",
}


def reference(files, seconds=1, model=None):
    timing = json.loads(files["metadata.json"])["timing"]
    with zipfile.ZipFile(io.BytesIO(), "w") as capture:
        for name in ("audio.wav", "accelerometer.csv"):
            capture.writestr(name, files[name])
        signal, rate = read_audio(capture, "audio.wav")
        time, xyz = read_accelerometer(capture, "accelerometer.csv", timing["excitation_request_boottime_ns"])
    start = math.ceil(timing["excitation_request_frame_estimate"])
    end = start + rate * seconds
    if rate != 44100 or start < 0 or end > len(signal):
        raise ValueError(f"Expected {seconds} full aligned seconds at 44100 Hz")
    audio = audio_features(signal[start:end], rate)
    motion, _ = accel_features(time, xyz, float(seconds))
    features = np.concatenate((audio, motion)).astype(np.float32)
    path = model or MODELS[seconds]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    logits = session.run(None, {"tabular": features[None, :]})[0][0]
    decision = int(logits.argmax())
    if seconds == 1:
        bank = json.loads((ASSETS / "surface_support_1s.json").read_text(encoding="utf-8"))
        class_ids = bank["class_ids"]
        cls, _, _, support, margin = decide(features[None], logits[None], bank)
        decision = int(cls[0]) if support[0] and margin[0] else -1
    else:
        sidecar = path.with_name(path.name + ".json")
        if not sidecar.exists():
            sidecar = path.parent / "model_package.json"
        package = json.loads(sidecar.read_text(encoding="utf-8"))
        if package["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Reference model and label file disagree")
        class_ids = package["classes"]
    return {"features": features.tolist(), "logits": logits.tolist(), "argmax": int(logits.argmax()), "class_ids": class_ids,
            "decision_without_local_examples": decision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--serial")
    parser.add_argument("--seconds", type=int, choices=(1, 2), default=1)
    parser.add_argument("--model", type=Path, help="Reference ONNX from the training run")
    parser.add_argument("--seven", action="store_true", help="Replay the previous seven-surface 2-second model")
    args = parser.parse_args()
    adb = [args.adb] + (["-s", args.serial] if args.serial else [])
    files = {name: (args.capture / name).read_bytes() for name in ("audio.wav", "accelerometer.csv", "metadata.json")}
    package = "com.vibeplace.collector." + ("twosecond" if args.seconds == 2 else "recognizer")
    runner = package + ".test/com.vibeplace.collector.SurfaceParityInstrumentation"
    if args.seven and args.seconds != 2:
        parser.error("--seven requires --seconds 2")
    model = args.model or (ASSETS / "vibeplace_transformer_first_2s_fp32.onnx" if args.seven else MODELS[args.seconds])
    expected = reference(files, args.seconds, model)
    profile = "CALIBRATED"
    if args.seconds == 2:
        profile = "SEVEN" if len(expected["class_ids"]) == 7 else "DAILY"
        if args.seven and profile != "SEVEN":
            parser.error("--seven and the supplied model disagree")
    files["expected.json"] = json.dumps(expected, allow_nan=False).encode()
    fixture = "vp-parity-" + uuid.uuid4().hex
    dest = "cache/" + fixture
    paths = [dest + "/" + name for name in files]
    private = adb + ["shell", "-T", "run-as", package]
    subprocess.run(private + ["mkdir", dest], check=True)
    staging = "/data/local/tmp/" + fixture
    try:
        subprocess.run(adb + ["shell", "mkdir", "-m", "700", staging], check=True)
        # Android's sync protocol transports binary WAVs unchanged, including on Windows.
        with tempfile.TemporaryDirectory() as tmp:
            expected_path = Path(tmp) / "expected.json"
            expected_path.write_bytes(files["expected.json"])
            for name, path in zip(files, paths):
                source = expected_path if name == "expected.json" else args.capture / name
                subprocess.run(adb + ["push", str(source), staging + "/" + name], check=True, stdout=subprocess.DEVNULL)
                subprocess.run(adb + ["shell", f"cat {staging}/{name} | run-as {package} tee {path} > /dev/null"],
                               check=True)
                checksum = subprocess.check_output(private + ["sha256sum", path], text=True).split()[0]
                if checksum != hashlib.sha256(files[name]).hexdigest():
                    raise ValueError(f"Incomplete transfer of {name}")
        report = subprocess.check_output(adb + ["shell", "am", "instrument", "-w", "-e", "fixture", fixture,
                                                "-e", "model_profile", profile, runner],
                                         text=True, encoding="utf-8")
        print(report.strip())
        if "INSTRUMENTATION_CODE: -1" not in report or "max_abs_logit_error=" not in report:
            raise SystemExit("Android parity check failed")
    finally:
        subprocess.run(adb + ["shell", "rm", "-f", *(staging + "/" + name for name in files)], check=True)
        subprocess.run(adb + ["shell", "rmdir", staging], check=True)
        subprocess.run(private + ["rm", "-f", *paths], check=True)
        subprocess.run(private + ["rmdir", dest], check=True)


if __name__ == "__main__":
    main()
