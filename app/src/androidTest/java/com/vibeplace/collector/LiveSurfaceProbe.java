package com.vibeplace.collector;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Context;
import android.content.Intent;
import android.os.SystemClock;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.nio.file.Files;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/** Live diagnostic for comparing a real placement to archived captures. Only feature vectors leave the app. */
final class LiveSurfaceProbe {
    static JSONObject measure(Instrumentation instrument, int duration) throws Exception {
        if (duration != 1000 && duration != 3000) throw new IllegalArgumentException("Expected 1000 or 3000 ms");
        Context context = instrument.getTargetContext();
        Activity activity = instrument.startActivitySync(new Intent(context, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        instrument.waitForIdleSync();
        File dir = new File(context.getCacheDir(), "vp-probe-" + UUID.randomUUID());
        Files.createDirectory(dir.toPath());
        CaptureEngine engine = new CaptureEngine(context);
        try {
            SystemClock.sleep(1100);
            CountDownLatch done = new CountDownLatch(1);
            AtomicReference<JSONObject> result = new AtomicReference<>();
            AtomicReference<String> failure = new AtomicReference<>();
            CaptureEngine.Config config = new CaptureEngine.Config();
            config.directory = dir;
            config.durationMs = duration;
            config.requireAccelerometer = true;
            instrument.runOnMainSync(() -> engine.start(config, new CaptureEngine.Listener() {
                public void onProgress(int ms, int total, double rms, double peak) {}
                public void onComplete(JSONObject metadata) { result.set(metadata); done.countDown(); }
                public void onError(String message) { failure.set(message); done.countDown(); }
            }));
            if (!done.await(15, TimeUnit.SECONDS)) {
                engine.cancel();
                done.await(5, TimeUnit.SECONDS);
                throw new IllegalStateException("Capture timed out");
            }
            if (failure.get() != null) throw new IllegalStateException(failure.get());
            JSONObject meta = result.get();
            JSONObject timing = meta.getJSONObject("timing");
            double anchor = timing.getDouble("excitation_request_frame_estimate");
            long onset = timing.getLong("excitation_request_boottime_ns");
            JSONArray windows = new JSONArray();
            try (SurfaceClassifier model = new SurfaceClassifier(context.getAssets())) {
                for (int s = 0; s < duration / 1000; s++) {
                    timing.put("excitation_request_frame_estimate", anchor + s * SurfaceFeatures.AUDIO_RATE);
                    timing.put("excitation_request_boottime_ns", onset + s * 1_000_000_000L);
                    float[] vector = RecognitionSample.features(dir, meta);
                    SurfaceClassifier.Prediction p = model.predict(vector);
                    windows.put(new JSONObject().put("features", new JSONArray(vector)).put("scores", new JSONArray(p.logits)));
                }
            }
            double meanZ = 0;
            int nz = 0;
            for (String line : Files.readAllLines(new File(dir, "accelerometer.csv").toPath())) {
                if (line.startsWith("event_")) continue;
                String[] fields = line.split(",");
                meanZ += Double.parseDouble(fields[3]);
                nz++;
            }
            JSONObject audio = meta.getJSONObject("audio");
            return new JSONObject().put("duration_ms", duration).put("windows", windows)
                    .put("audio_source", audio.getString("source")).put("rate", audio.getInt("sample_rate_hz"))
                    .put("mean_z", meanZ / nz).put("anchor_frame", anchor)
                    .put("vibration_policy", meta.getJSONObject("vibration").getJSONObject("policy_at_start"));
        } finally {
            instrument.runOnMainSync(activity::finish);
            for (String name : new String[]{"audio.wav", "accelerometer.csv"}) Files.deleteIfExists(new File(dir, name).toPath());
            Files.deleteIfExists(dir.toPath());
        }
    }
}
