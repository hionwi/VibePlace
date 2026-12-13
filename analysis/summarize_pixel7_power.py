"""Integrate USB, battery and Perfetto rail measurements on the benchmark boot clock."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rails(path):
    trace = Trace.FromString(path.read_bytes())
    names, samples = {}, defaultdict(dict)
    for packet in trace.packet:
        if not packet.HasField("power_rails"):
            continue
        for rail in packet.power_rails.rail_descriptor:
            names[rail.index] = rail.rail_name
        for sample in packet.power_rails.energy_data:
            points = samples[sample.index]
            t = sample.timestamp_ms
            if t in points and points[t] != sample.energy:
                raise ValueError("Inconsistent rail snapshot at the same timestamp")
            points[t] = sample.energy
    if not names or names.keys() != samples.keys():
        raise ValueError("Incomplete rail descriptors")
    rails = {}
    for index, points in samples.items():
        tm, energy = np.asarray(sorted(points.items()), dtype=np.float64).T
        if np.any(np.diff(energy) < 0):
            raise ValueError("Energy counter reset: " + names[index])
        rails[names[index]] = (tm / 1000, (energy - energy[0]) / 1e6)
    return rails


def bounds(t, start, end):
    if not (t[0] <= start < end <= t[-1]):
        raise ValueError(f"Window {start} to {end} extends beyond the power samples")
    return t[(t > start) & (t < end)]


def integrate(t, values, start, end):
    points = np.r_[start, bounds(t, start, end), end]
    return float(np.trapezoid(np.interp(points, t, values), points))


def read_session(folder, battery_only=False):
    with (folder / "electrical.csv").open(encoding="ascii", newline="") as stream:
        gauge = list(csv.DictReader(stream))
    def column(key):
        return np.array([float(r[key]) for r in gauge], dtype=np.float64)
    t = column("uptime_s")
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("Out-of-order gauge samples")
    current, voltage = column("battery_ua"), column("battery_uv")
    if not np.isfinite(current).all() or not np.all((voltage > 2e6) & (voltage < 5e6)):
        raise ValueError("Invalid battery gauge readings")
    if battery_only:
        if not all(r["usb_online"] == r["dc_online"] == "0" and r["status"] == "Discharging" for r in gauge):
            raise ValueError("External power or a non-discharging state during the battery recording")
        if np.median(current) >= 0:
            raise ValueError("The current sensor did not confirm discharge")
        usb = np.zeros_like(t)
    else:
        usb = column("usb_ua") * column("usb_uv") / 1e12
    battery = current * voltage / 1e12
    q = column("charge_uah")
    temp = column("battery_deci_c") / 10
    reliable = np.diff(t) <= 2
    quality = {"gauge_samples": len(gauge), "gauge_median_period_s": float(np.median(np.diff(t))),
               "gauge_status": sorted({r["status"] for r in gauge}),
               "charge_counter_change_mah": float((q[-1] - q[0]) / 1000),
               "integrated_charge_change_mah": float(np.trapezoid(current, t) / 3.6e6) if reliable.all() else None,
               "battery_temp_c_range": [float(temp.min()), float(temp.max())]}
    if battery_only:
        steps = np.abs(np.diff(q.astype(np.int64)))
        quality.update(usb_online_values=[0], dc_online_values=[0],
                       charge_step_uah=int(np.gcd.reduce(steps)),
                       raw_voltage_range_v=[float(voltage.min()/1e6), float(voltage.max()/1e6)],
                       elapsed_s=float(t[-1]-t[0]), dense_sample_duration_s=float(np.diff(t)[reliable].sum()))
    return (t, usb, battery, load_rails(folder / "power.pftrace")), quality


def battery_windows(raw):
    """Validate the instrument and independent system source reports before using their timestamps."""
    if (raw / "state").read_text().strip() != "complete":
        raise ValueError("On-device battery experiment did not complete")
    for name in ("battery-start.txt", "battery-after-foreground.txt", "battery-end.txt"):
        dump = (raw / name).read_text()
        if ("updates stopped" in dump.lower() or not re.search(r"(?m)^\s*status:\s*3\s*$", dump)
                or not all(re.search(rf"(?m)^\s*{s} powered: false\s*$", dump)
                           for s in ("AC", "USB", "Wireless", "Dock"))):
            raise ValueError("Unexpected external power in " + name)
    def result(name, key):
        dump = (raw / name).read_text(encoding="utf-8")
        match = re.search(rf"(?m)^INSTRUMENTATION_RESULT: {key}=(.+)$", dump)
        if not match or "INSTRUMENTATION_CODE: -1" not in dump:
            raise ValueError("Unsuccessful on-device run in " + name)
        return json.loads(match[1])
    windows = result("foreground.txt", "power_windows")
    standby = result("standby.txt", "battery_standby")
    if standby["alarm_smoke"] or standby["state"] != "screen_off":
        raise ValueError("Expected the off-battery standby test")
    if (standby["start_ns"] != standby["initial"]["boot_ns"] or standby["end_ns"] != standby["ending"]["boot_ns"]
            or standby["end_ns"] - standby["start_ns"] < 359e9):
        raise ValueError("Standby endpoints do not cover the requested six-minute window")
    if (windows["pairs"] != 6 or len(windows["blocks"]) != 12 or windows["recognitions_per_block"] != 4
            or any(len(b.get("trials", [])) != (4 if b["state"] == "recognition" else 0) for b in windows["blocks"])):
        raise ValueError("The six-pair foreground protocol did not finish")
    for snap in (standby["initial"], standby["ending"]):
        if snap["plugged"] != 0 or snap["interactive"] or not snap["screen_off"] or snap["status"] != 3:
            raise ValueError("Standby endpoint on external power or with screen on")
    windows["screen_off"] = standby
    return windows


def counter_standby(block, quality):
    a, z = block["initial"], block["ending"]
    seconds = (z["boot_ns"] - a["boot_ns"]) / 1e9
    suspended = seconds - (z["uptime_ms"] - a["uptime_ms"]) / 1000
    if seconds <= 0 or suspended < -0.01 or suspended > seconds or min(a["charge_uah"], z["charge_uah"]) <= 0:
        raise ValueError("Invalid standby endpoints")
    delta = a["charge_uah"] - z["charge_uah"]
    volts = (a["voltage_mv"] + z["voltage_mv"]) / 2000
    step = quality["charge_step_uah"]
    if delta < 0 or not 2 < volts < 5 or step <= 0:
        raise ValueError("Invalid charge or voltage for standby")
    joules = delta * 0.0036 * volts
    return {"duration_s": seconds, "suspended_s": max(0, suspended), "charge_drop_uah": delta,
            "endpoint_mean_voltage_v": volts, "charge_step_uah": step,
            "one_charge_step_w": step * 0.0036 * volts / seconds,
            "counter_j": joules, "counter_w": joules / seconds}


def rail_at(t, energy, point):
    """Coulomb/rail counters accumulate through suspend. Snap to a nearby observed edge across a gap."""
    i = int(np.searchsorted(t, point))
    if i == 0 or i == len(t) or t[i] - t[i - 1] <= 2:
        return float(np.interp(point, t, energy))
    near = min((i - 1, i), key=lambda j: abs(t[j] - point))
    if abs(t[near] - point) > 2:
        return None
    return float(energy[near])


def aggregate(rows):
    seconds = sum(r["duration_s"] for r in rows)
    return {"blocks": len(rows), "duration_s": seconds,
            "phone_w": sum(r["phone_j"] for r in rows) / seconds,
            "rails_w": (sum(r["rails_j"] for r in rows) / seconds
                        if all(r["rails_j"] is not None for r in rows) else None),
            "usb_w": sum(r["usb_j"] for r in rows) / seconds,
            "battery_charging_w": sum(r["battery_j"] for r in rows) / seconds,
            "phone_block_w_range": [min(r["phone_w"] for r in rows), max(r["phone_w"] for r in rows)]}


def plot_power(path, states, pairs, battery_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [key for key in ("screen_off", "idle", "recognition") if key in states]
    pos = {key: i for i, key in enumerate(keys)}
    labels = {"screen_off": "Screen-off standby", "idle": "Idle recognition screen", "recognition": "Identifying a surface"}
    colors = {"screen_off": "#54637a", "idle": "#366797", "recognition": "#007c63"}
    fig, ax = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
    for p in pairs:
        ax.plot([pos["idle"], pos["recognition"]], [p["idle_w"], p["active_w"]],
                color="#9eabb6", linewidth=1.2, marker="o", markersize=4, alpha=0.75)
    for key in keys:
        x, y = pos[key], states[key]["phone_w"]
        ax.scatter([x], [y], marker="D", s=70, color=colors[key], edgecolor="white", linewidth=1, zorder=4)
        ax.annotate(f"{y:.2f} W", (x, y), xytext=(0, 12), textcoords="offset points", ha="center",
                    fontsize=11, weight="bold", color=colors[key],
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.83, pad=1.2))
    ax.set_xticks(range(len(keys)), [labels[k] for k in keys])
    ax.set_xlim(-0.43, len(keys) - 0.57)
    ax.set_ylim(0, max(states[k]["phone_block_w_range"][1] for k in keys) * 1.27)
    ax.set_ylabel("Battery discharge power (W)" if battery_only else "Estimated phone power (W)")
    title = "VibePlace power on battery · Pixel 7" if battery_only else "Pixel 7 power during VibePlace recognition"
    ax.set_title(title, loc="left", weight="bold", pad=22)
    ax.text(0, 1.015, "Diamonds show time-weighted means. Lines connect matching foreground blocks.",
            transform=ax.transAxes, fontsize=9, color="#465360")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--standby-dir", type=Path, help="Separate screen-off recording from the same device")
    parser.add_argument("--battery-only", action="store_true", help="Analyze the unplugged run in directory/raw")
    args = parser.parse_args()
    root = args.directory
    if args.battery_only and args.standby_dir:
        parser.error("The battery worker already includes its standby measurement")
    if args.battery_only:
        windows = battery_windows(root / "raw")
        (root / "windows.json").write_text(json.dumps(windows, indent=2) + "\n", encoding="utf-8")
    else:
        windows = json.loads((root / "windows.json").read_text(encoding="utf-8"))
    foreground, fg_quality = read_session(root / "raw" if args.battery_only else root, args.battery_only)
    quality = {"foreground_recording": fg_quality}
    blocks = [(b, foreground) for b in windows["blocks"]]
    if "screen_off" in windows:
        blocks.append((windows["screen_off"], foreground))
    if args.standby_dir:
        if "screen_off" in windows:
            raise ValueError("Two standby windows supplied")
        other = json.loads((args.standby_dir / "windows.json").read_text(encoding="utf-8"))
        standby, quality["screen_off_recording"] = read_session(args.standby_dir)
        if standby[3].keys() != foreground[3].keys():
            raise ValueError("Rail inventory differs between recordings")
        blocks.append((other["screen_off"], standby))
    rows, by_rail, trials = [], [], []
    standby_details = None
    for b, (t, usb, battery, rails) in blocks:
        start, end = b["start_ns"] / 1e9, b["end_ns"] / 1e9
        duration = end - start
        sampled = np.r_[start, bounds(t, start, end), end]
        gauge_gap = float(np.max(np.diff(sampled)))
        is_battery_standby = args.battery_only and b["state"] == "screen_off"
        if is_battery_standby:
            standby_details = counter_standby(b, fg_quality)
        use_counter = is_battery_standby and (gauge_gap > 2 or standby_details["suspended_s"] > 0.05 * duration)
        if use_counter:
            # The CPU can be fully suspended between successive software current readings.
            usb_j, bat_j = 0.0, -standby_details["counter_j"]
        elif gauge_gap > 2.0:
            raise ValueError(f"Gauge sampling gap of {gauge_gap:.2f} seconds in {b['state']}")
        else:
            usb_j, bat_j = (integrate(t, val, start, end) for val in (usb, battery))
        if args.battery_only and bat_j >= 0 and not (use_counter and bat_j == 0):
            raise ValueError("Battery did not supply positive net energy in " + b["state"])
        if is_battery_standby:
            standby_details.update(method="charge_counter" if use_counter else "current_voltage_integral",
                                   gauge_max_gap_s=gauge_gap)
        rail_j = {}
        for name, (rail_t, energy) in rails.items():
            if is_battery_standby and (start < rail_t[0] or end > rail_t[-1]):
                a, z = None, None
            else:
                interior = bounds(rail_t, start, end)
                if not is_battery_standby and np.max(np.diff(np.r_[start, interior, end])) > 2:
                    raise ValueError("Sparse hardware counter: " + name)
                a, z = rail_at(rail_t, energy, start), rail_at(rail_t, energy, end)
            rail_j[name] = None if a is None or z is None else z - a
            by_rail.append({"pair": b.get("pair", ""), "state": b["state"], "rail": name,
                            "energy_j": rail_j[name], "duration_s": duration})
        es = sum(rail_j.values()) if all(v is not None for v in rail_j.values()) else None
        reps = b.get("trials", [])
        for trial in reps:
            match = re.fullmatch(r"Capture to result ([\d.]+) s · Features ([\d.]+) ms · Model ([\d.]+) ms",
                                 trial["timing"])
            if not match or not (start <= trial["start_ns"] / 1e9 < trial["end_ns"] / 1e9 <= end):
                raise ValueError("Incomplete recognition")
            trials.append({"pair": b["pair"], "result": trial["result"],
                           "click_to_result_s": (trial["end_ns"] - trial["start_ns"]) / 1e9,
                           "capture_to_result_s": float(match[1]), "features_ms": float(match[2]),
                           "model_ms": float(match[3])})
        rows.append({"pair": b.get("pair", ""), "state": b["state"], "trials": len(reps),
                     "start_s": start, "end_s": end, "duration_s": duration, "usb_j": usb_j,
                     "battery_j": bat_j, "phone_j": usb_j - bat_j, "phone_w": (usb_j - bat_j) / duration,
                     "rails_j": es, "rails_w": es / duration if es is not None else None, "gauge_max_gap_s": gauge_gap})
    idle = {r["pair"]: r for r in rows if r["state"] == "idle"}
    active = {r["pair"]: r for r in rows if r["state"] == "recognition"}
    if set(idle) != set(active) or len(active) != windows["pairs"] or not trials:
        raise ValueError("Unmatched measurement blocks")
    total_time = sum(r["duration_s"] for r in active.values())
    pair_rows = []
    for k, a in active.items():
        diff = a["phone_w"] - idle[k]["phone_w"]
        pair_rows.append({"pair": k, "recognitions": a["trials"], "active_s": a["duration_s"],
                          "idle_w": idle[k]["phone_w"], "active_w": a["phone_w"], "increment_w": diff,
                          "extra_j_per_recognition": diff * a["duration_s"] / a["trials"],
                          "rail_increment_w": a["rails_w"] - idle[k]["rails_w"]})
    extra = sum(p["extra_j_per_recognition"] * p["recognitions"] for p in pair_rows)
    states = {s: aggregate([r for r in rows if r["state"] == s]) for s in dict.fromkeys(r["state"] for r in rows)}
    if args.battery_only:
        for state in states.values():
            state["battery_discharge_w"] = -state.pop("battery_charging_w")
    summary = {
        "basis": "USB terminal input power minus power entering the battery terminals, including conversion losses.",
        "rails_basis": "Sum of the device's reported ODPM rails, independent of the two-terminal estimate.",
        "brightness_window": windows["brightness_window"], "warmup_excluded": True,
        "pairs": len(active), "successful_recognitions": len(trials), "states": states,
        "click_to_result_s": float(np.mean([x["click_to_result_s"] for x in trials])),
        "capture_to_result_s": float(np.mean([x["capture_to_result_s"] for x in trials])),
        "phone_total_j_per_recognition": sum(r["phone_j"] for r in active.values()) / len(trials),
        "paired_extra_j_per_recognition": extra / len(trials),
        "paired_increment_w": extra / total_time,
        "paired_increment_pct": 100 * extra / (sum(r["phone_j"] for r in active.values()) - extra),
        "paired_increment_w_range": [min(p["increment_w"] for p in pair_rows),
                                     max(p["increment_w"] for p in pair_rows)],
        "rail_count": len(foreground[3]), "recording_quality": quality,
    }
    if args.battery_only:
        summary["basis"] = ("Battery-terminal discharge with all external inputs off. Foreground power is the "
                            "time integral of signed battery current times voltage, divided by elapsed time.")
        summary["screen_off_measurement"] = standby_details
        summary["recording_quality"] = {"unplugged_session": fg_quality}
    write_csv(root / "blocks.csv", rows)
    write_csv(root / "pairs.csv", pair_rows)
    write_csv(root / "rails.csv", by_rail)
    write_csv(root / "trials.csv", trials)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot_power(root / "pixel7-power.png", states, pair_rows, args.battery_only)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
