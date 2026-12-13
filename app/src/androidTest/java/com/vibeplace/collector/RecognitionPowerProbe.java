package com.vibeplace.collector;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Intent;
import android.os.SystemClock;
import android.view.View;
import android.view.ViewTreeObserver;
import android.view.WindowManager;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.Arrays;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** Times the normal recognition UI on the same boot clock as Perfetto and the power samples. */
final class RecognitionPowerProbe {
    private static final float BRIGHTNESS = 0.10f;
    private static final int REPS = 4;

    static JSONObject measure(Instrumentation instrument, int pairs) throws Exception {
        if (pairs < 1 || pairs > 20) throw new IllegalArgumentException("Invalid number of pairs");
        Activity activity = instrument.startActivitySync(new Intent(instrument.getTargetContext(), MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        float original = activity.getWindow().getAttributes().screenBrightness;
        JSONArray blocks = new JSONArray();
        try {
            instrument.runOnMainSync(() -> setBrightness(activity, BRIGHTNESS));
            instrument.waitForIdleSync();
            TextView caption = activity.findViewById(R.id.recognition_caption);
            if (!RecognitionModel.DAILY.title.contentEquals(caption.getText()))
                throw new IllegalStateException("Select the daily three-surface model");
            SystemClock.sleep(2500);
            JSONObject warmup = recognize(instrument, activity);
            for (int pair = 0; pair < pairs; pair++) {
                for (int phase = 0; phase < 2; phase++) {
                    SystemClock.sleep(4000);
                    boolean active = (pair + phase) % 2 == 1;
                    JSONObject block = new JSONObject().put("pair", pair + 1)
                            .put("state", active ? "recognition" : "idle");
                    if (active) {
                        JSONArray trials = new JSONArray();
                        for (int i = 0; i < REPS; i++) trials.put(recognize(instrument, activity));
                        block.put("trials", trials);
                        block.put("start_ns", trials.getJSONObject(0).getLong("start_ns"));
                        block.put("end_ns", trials.getJSONObject(REPS - 1).getLong("end_ns"));
                    } else {
                        block.put("start_ns", SystemClock.elapsedRealtimeNanos());
                        SystemClock.sleep(18000);
                        block.put("end_ns", SystemClock.elapsedRealtimeNanos());
                    }
                    blocks.put(block);
                }
            }
            return new JSONObject().put("brightness_window", BRIGHTNESS).put("pairs", pairs)
                    .put("recognitions_per_block", REPS).put("warmup", warmup).put("blocks", blocks);
        } finally {
            instrument.runOnMainSync(() -> setBrightness(activity, original));
        }
    }

    private static void setBrightness(Activity activity, float brightness) {
        WindowManager.LayoutParams p = activity.getWindow().getAttributes();
        p.screenBrightness = brightness;
        activity.getWindow().setAttributes(p);
    }

    private static JSONObject recognize(Instrumentation instrument, Activity activity) throws Exception {
        View start = activity.findViewById(R.id.recognition_start);
        View change = activity.findViewById(R.id.recognition_switch_model);
        TextView result = activity.findViewById(R.id.recognition_result);
        TextView time = activity.findViewById(R.id.recognition_time);
        CountDownLatch finished = new CountDownLatch(1);
        long[] bounds = new long[2];
        String[] text = new String[2];
        ViewTreeObserver.OnPreDrawListener watch = () -> {
            if (finished.getCount() == 1 && change.isEnabled()) {
                bounds[1] = SystemClock.elapsedRealtimeNanos();
                text[0] = result.getText().toString();
                text[1] = time.getText().toString();
                finished.countDown();
            }
            return true;
        };
        try {
            instrument.runOnMainSync(() -> {
                start.getViewTreeObserver().addOnPreDrawListener(watch);
                bounds[0] = SystemClock.elapsedRealtimeNanos();
                if (!start.performClick()) throw new IllegalStateException("Identify control unavailable");
            });
            if (!finished.await(16, TimeUnit.SECONDS)) throw new IllegalStateException("Recognition timed out");
        } finally {
            instrument.runOnMainSync(() -> start.getViewTreeObserver().removeOnPreDrawListener(watch));
        }
        if (!Arrays.asList(RecognitionModel.DAILY.labels).contains(text[0]) || !text[1].startsWith("Capture to result"))
            throw new IllegalStateException("Recognition did not complete: " + text[0] + " " + text[1]);
        return new JSONObject().put("start_ns", bounds[0]).put("end_ns", bounds[1])
                .put("result", text[0]).put("timing", text[1]);
    }
}
