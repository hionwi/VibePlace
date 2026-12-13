#!/system/bin/sh
# Run as the existing adb shell user. All data and phase markers stay on the phone when USB is removed.
set -eu
umask 077
cd "$1"
key=${PWD##*/}
package=com.vibeplace.collector.twosecond
runner=$package.test/com.vibeplace.collector.SurfaceParityInstrumentation
supply=/sys/class/power_supply
tracing=0
sampling=0
changed_timeout=0
started=0

phase() {
    printf '%s\n' "$1" > state.tmp
    mv state.tmp state
}

external_off() {
    [ "$(cat "$supply/usb/online")" = 0 ] &&
    [ "$(cat "$supply/dc/online")" = 0 ] &&
    [ "$(cat "$supply/battery/status")" = Discharging ] &&
    [ "$(cat "$supply/battery/current_now")" -lt 0 ]
}

verify_sources() {
    dumpsys battery > "$1"
    for source in AC USB Wireless Dock; do
        grep -q "$source powered: false" "$1" || return 1
    done
    ! grep -qi 'updates stopped' "$1"
}

sample() {
    trap - EXIT INT TERM
    echo uptime_s,battery_ua,battery_uv,charge_uah,battery_deci_c,status,usb_online,dc_online
    while [ ! -e stop-gauge ]; do
        read -r t rest < /proc/uptime
        read -r bi < "$supply/battery/current_now"
        read -r bv < "$supply/battery/voltage_now"
        read -r q < "$supply/battery/charge_counter"
        read -r temp < "$supply/battery/temp"
        read -r status < "$supply/battery/status"
        read -r usb < "$supply/usb/online"
        read -r dc < "$supply/dc/online"
        printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$t" "$bi" "$bv" "$q" "$temp" "$status" "$usb" "$dc"
        sleep 0.25
    done
}

cleanup() {
    code=$?
    trap - EXIT
    set +e
    if [ "$sampling" = 1 ]; then
        touch stop-gauge
        wait "$gauge_pid" || code=1
    fi
    if [ "$tracing" = 1 ]; then
        perfetto --attach="$key" --stop >> trace.log 2>&1 || code=1
        cp "/data/misc/perfetto-traces/$key.pftrace" power.pftrace && rm -f "/data/misc/perfetto-traces/$key.pftrace"
        [ -s power.pftrace ] || code=1
    fi
    if [ "$changed_timeout" = 1 ]; then
        if [ "$old_timeout" = null ]; then settings delete system screen_off_timeout
        else settings put system screen_off_timeout "$old_timeout"; fi
    fi
    if [ "$code" = 0 ]; then phase complete; else phase failed; fi
    if [ "$started" = 1 ]; then
        input keyevent KEYCODE_WAKEUP
        wm dismiss-keyguard
        am start -W -n "$package/com.vibeplace.collector.MainActivity" >/dev/null
        if [ "$code" = 0 ]; then message='Battery test complete. Reconnect the USB cable.'
        else message='Battery test interrupted. Reconnect the USB cable to check the recording.'; fi
        cmd notification post -t 'VibePlace power test' "$key" "$message" >/dev/null 2>&1
    fi
    exit "$code"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
printf '%s\n' "$$" > worker.pid
phase waiting_for_battery
while ! external_off; do sleep 2; done
started=1
phase settling
sleep 12
external_off && verify_sources battery-start.txt || exit 1
perfetto --txt --detach="$key" -c trace.cfg -o "/data/misc/perfetto-traces/$key.pftrace" >trace.log 2>&1
tracing=1
sample > electrical.csv &
gauge_pid=$!
sampling=1
sleep 2
phase foreground
am instrument -w -e power_pairs 6 "$runner" > foreground.txt
grep -q '^INSTRUMENTATION_CODE: -1' foreground.txt
grep -q '^INSTRUMENTATION_RESULT: power_windows=' foreground.txt
external_off && verify_sources battery-after-foreground.txt || exit 1
phase standby
old_timeout=$(settings get system screen_off_timeout)
printf '%s\n' "$old_timeout" > original-timeout.txt
changed_timeout=1
settings put system screen_off_timeout 15000
input keyevent KEYCODE_HOME
am instrument -w -e battery_standby_seconds 360 "$runner" > standby.txt
grep -q '^INSTRUMENTATION_CODE: -1' standby.txt
grep -q '^INSTRUMENTATION_RESULT: battery_standby=' standby.txt
verify_sources battery-end.txt || exit 1
sleep 2
