"""Record matched foreground recognition and idle windows on a USB-connected Pixel 7."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import uuid


PACKAGE = "com.vibeplace.collector.twosecond"
RUNNER = PACKAGE + ".test/com.vibeplace.collector.SurfaceParityInstrumentation"
CONFIG = """
buffers { size_kb: 8192 fill_policy: RING_BUFFER }
duration_ms: 900000
write_into_file: true
file_write_period_ms: 2500
data_sources { config { name: "android.power" android_power_config {
  battery_poll_ms: 250
  collect_power_rails: true
  battery_counters: BATTERY_COUNTER_CURRENT
  battery_counters: BATTERY_COUNTER_VOLTAGE
  battery_counters: BATTERY_COUNTER_CHARGE
} } }
"""
GAUGE = """
set -eu
root=/sys/class/power_supply
echo uptime_s,usb_ua,usb_uv,battery_ua,battery_uv,charge_uah,battery_deci_c,status
while [ ! -f "$1" ]; do
    read -r t rest < /proc/uptime
    read -r ui < "$root/usb/current_now"
    read -r uv < "$root/usb/voltage_now"
    read -r bi < "$root/battery/current_now"
    read -r bv < "$root/battery/voltage_now"
    read -r q < "$root/battery/charge_counter"
    read -r temp < "$root/battery/temp"
    read -r status < "$root/battery/status"
    echo "$t,$ui,$uv,$bi,$bv,$q,$temp,$status"
    sleep 0.25
done
"""


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def screen_off(shell):
    """Let the display time out normally, then restore the owner's two power settings."""
    if int(shell("settings", "get", "secure", "lock_screen_lock_after_timeout")) < 120000:
        raise RuntimeError("Screen-off trial would exceed the configured lock grace period")
    settings = [("global", "stay_on_while_plugged_in", "0"), ("system", "screen_off_timeout", "15000")]
    before = {k: shell("settings", "get", area, k).strip() for area, k, _ in settings}

    def state():
        power = shell("dumpsys", "power")
        display = shell("dumpsys", "display")
        return {"wakefulness": re.search(r"mWakefulness=(\w+)", power)[1],
                "display": re.search(r"mScreenState=(\w+)", display)[1],
                "last_wake_ms": int(re.search(r"mLastWakeTime=(\d+)", power)[1])}

    def is_off(snapshot):
        return snapshot["display"] == "OFF" and snapshot["wakefulness"] in {"Asleep", "Dozing"}

    def boot_ns():
        return round(float(shell("cat", "/proc/uptime").split()[0]) * 1e9)

    try:
        for area, k, val in settings:
            shell("settings", "put", area, k, val)
        shell("input", "keyevent", "KEYCODE_HOME")
        for attempt in range(14):
            time.sleep(3)
            current = state()
            if is_off(current):
                break
        else:
            raise RuntimeError(f"Display did not enter screen-off standby: {current}")
        time.sleep(12)
        initial = state()
        if not is_off(initial):
            raise RuntimeError("Standby was interrupted before the measurement")
        time.sleep(2)
        start = boot_ns()
        time.sleep(60)
        end = boot_ns()
        ending = state()
        if not is_off(ending) or initial["last_wake_ms"] != ending["last_wake_ms"]:
            raise RuntimeError("Standby was interrupted during the measurement")
        return {"start_ns": start, "end_ns": end, "state": "screen_off", "initial": initial,
                "ending": ending, "settings_before": before}
    finally:
        for area, k, _ in settings:
            if before[k] == "null":
                shell("settings", "delete", area, k)
            else:
                shell("settings", "put", area, k, before[k])
        shell("input", "keyevent", "KEYCODE_WAKEUP")
        shell("wm", "dismiss-keyguard")
        shell("am", "start", "-W", "-n", PACKAGE + "/com.vibeplace.collector.MainActivity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--serial", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=6, choices=range(1, 13))
    parser.add_argument("--screen-off", action="store_true")
    parser.add_argument("--standby-only", action="store_true", help="Record a separate screen-off session")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    adb = [args.adb, "-s", args.serial]

    def shell(*command, stdin=None):
        return subprocess.run(adb + ["shell", "-T", *command], input=stdin, text=True, encoding="utf-8",
                              capture_output=True, check=True).stdout

    key = "vp_power_" + uuid.uuid4().hex
    trace = "/data/misc/perfetto-traces/" + key + ".pftrace"
    stop = "/data/local/tmp/" + key + ".stop"
    battery = shell("dumpsys", "battery")
    if "USB powered: true" not in battery or "Wireless powered: true" in battery:
        raise RuntimeError("This protocol requires USB as the single external power source")
    before = {"model": shell("getprop", "ro.product.model").strip(), "battery": battery,
              "automatic_brightness": shell("settings", "get", "system", "screen_brightness_mode").strip(),
              "display_brightness": shell("cmd", "display", "get-brightness").strip(),
              "system_release": shell("getprop", "ro.build.version.release").strip()}
    save(out / "device.json", before)
    shell("perfetto", "--txt", "--detach=" + key, "-c", "-", "-o", trace, stdin=CONFIG)
    try:
        with (out / "electrical.csv").open("wb") as csv_file:
            gauge = subprocess.Popen(adb + ["shell", "-T", "sh", "-s", "--", stop], stdin=subprocess.PIPE,
                                     stdout=csv_file, stderr=subprocess.PIPE)
            gauge.stdin.write(GAUGE.encode())
            gauge.stdin.close()
            try:
                time.sleep(2)
                if gauge.poll() is not None:
                    raise RuntimeError(gauge.stderr.read().decode())
                windows = {"blocks": []}
                if not args.standby_only:
                    print(f"Recording {args.pairs} pairs in the foreground", flush=True)
                    result = shell("am", "instrument", "-w", "-e", "power_pairs", str(args.pairs), RUNNER)
                    (out / "instrumentation.txt").write_text(result, encoding="utf-8")
                    match = re.search(r"^INSTRUMENTATION_RESULT: power_windows=(.+)$", result, re.M)
                    if "INSTRUMENTATION_CODE: -1" not in result or not match:
                        raise RuntimeError("Recognition benchmark failed: " + result[-1400:])
                    windows = json.loads(match[1])
                    save(out / "windows.json", windows)
                    print("Completed", sum(len(b.get("trials", [])) for b in windows["blocks"]), "actual recognitions", flush=True)
                if args.screen_off or args.standby_only:
                    print("Measuring screen-off standby", flush=True)
                    windows["screen_off"] = screen_off(shell)
                    save(out / "windows.json", windows)
                time.sleep(2)
            finally:
                shell("touch", stop)
                gauge.wait(timeout=10)
                shell("rm", "-f", stop)
                if gauge.returncode:
                    raise RuntimeError(gauge.stderr.read().decode())
    finally:
        shell("perfetto", "--attach=" + key, "--stop")
        subprocess.run(adb + ["pull", trace, str(out / "power.pftrace")], check=True, capture_output=True)
        shell("rm", "-f", trace)
    before["after_battery"] = shell("dumpsys", "battery")
    save(out / "device.json", before)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
