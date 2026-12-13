package com.vibeplace.collector;

import android.Manifest;
import android.app.AlarmManager;
import android.app.Instrumentation;
import android.app.UiAutomation;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.hardware.display.DisplayManager;
import android.os.BatteryManager;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import android.view.Display;

import org.json.JSONObject;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/** Read the fuel gauge across real screen-off time, including any CPU suspend. */
final class BatteryStandbyProbe {
    private static JSONObject snapshot(Context c) throws Exception {
        BatteryManager battery = c.getSystemService(BatteryManager.class);
        Intent info = c.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (info == null) throw new IllegalStateException("Battery service unavailable");
        Display panel = c.getSystemService(DisplayManager.class).getDisplay(Display.DEFAULT_DISPLAY);
        return new JSONObject().put("boot_ns", SystemClock.elapsedRealtimeNanos())
                .put("uptime_ms", SystemClock.uptimeMillis())
                .put("screen_off", panel.getState() == Display.STATE_OFF)
                .put("interactive", c.getSystemService(PowerManager.class).isInteractive())
                .put("plugged", info.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1))
                .put("status", info.getIntExtra(BatteryManager.EXTRA_STATUS, -1))
                .put("voltage_mv", info.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1))
                .put("charge_uah", battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER))
                .put("current_ua", battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW));
    }

    private static void requireStandby(JSONObject s) throws Exception {
        if (s.getBoolean("interactive") || !s.getBoolean("screen_off") || s.getInt("plugged") != 0
                || s.getInt("status") != BatteryManager.BATTERY_STATUS_DISCHARGING
                || s.getInt("charge_uah") <= 0 || s.getInt("voltage_mv") <= 0)
            throw new IllegalStateException("Expected a discharging phone with the panel off: " + s);
    }

    static JSONObject measure(Instrumentation instrument, int seconds, boolean smoke) throws Exception {
        if (seconds < 1 || seconds > 1200) throw new IllegalArgumentException("Invalid standby duration");
        Context c = instrument.getTargetContext();
        UiAutomation automation = instrument.getUiAutomation();
        automation.adoptShellPermissionIdentity(Manifest.permission.WAKE_LOCK);
        PowerManager pm = c.getSystemService(PowerManager.class);
        PowerManager.WakeLock boundaryLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VibePlace:StandbyBoundary");
        boundaryLock.setReferenceCounted(false);
        AlarmManager alarms = c.getSystemService(AlarmManager.class);
        Handler handler = new Handler(Looper.getMainLooper());
        CountDownLatch done = new CountDownLatch(1);
        AtomicReference<JSONObject> end = new AtomicReference<>();
        AtomicReference<String> interruption = new AtomicReference<>();
        AlarmManager.OnAlarmListener alarm = () -> {
            try {
                boundaryLock.acquire(15000);
                end.set(snapshot(c));
            } catch (Exception e) {
                interruption.set(e.toString());
            } finally {
                done.countDown();
            }
        };
        BroadcastReceiver watch = new BroadcastReceiver() {
            @Override public void onReceive(Context context, Intent event) {
                interruption.set(event.getAction());
                done.countDown();
            }
        };
        boolean watching = false;
        try {
            boundaryLock.acquire(120000);
            if (!smoke) {
                Display panel = c.getSystemService(DisplayManager.class).getDisplay(Display.DEFAULT_DISPLAY);
                long deadline = SystemClock.elapsedRealtime() + 65000;
                while (pm.isInteractive() || panel.getState() != Display.STATE_OFF) {
                    if (SystemClock.elapsedRealtime() > deadline) throw new IllegalStateException("Screen stayed on");
                    SystemClock.sleep(500);
                }
                SystemClock.sleep(12000);
                IntentFilter filter = new IntentFilter(Intent.ACTION_SCREEN_ON);
                filter.addAction(Intent.ACTION_POWER_CONNECTED);
                c.registerReceiver(watch, filter, Context.RECEIVER_EXPORTED);
                watching = true;
            }
            JSONObject start = snapshot(c);
            if (!smoke) requireStandby(start);
            alarms.setExact(AlarmManager.ELAPSED_REALTIME_WAKEUP, start.getLong("boot_ns") / 1000000 + seconds * 1000L,
                    "VibePlace standby end", alarm, handler);
            boundaryLock.release();
            if (!done.await(seconds + 120L, TimeUnit.SECONDS)) throw new IllegalStateException("End alarm timed out");
            if (interruption.get() != null) throw new IllegalStateException("Window interrupted: " + interruption.get());
            if (!smoke) requireStandby(end.get());
            return new JSONObject().put("state", "screen_off").put("alarm_smoke", smoke)
                    .put("start_ns", start.getLong("boot_ns")).put("end_ns", end.get().getLong("boot_ns"))
                    .put("initial", start).put("ending", end.get());
        } finally {
            alarms.cancel(alarm);
            if (watching) c.unregisterReceiver(watch);
            if (boundaryLock.isHeld()) boundaryLock.release();
            automation.dropShellPermissionIdentity();
        }
    }
}
