package com.vibeplace.collector;

import android.app.Activity;
import android.app.Instrumentation;
import android.os.Bundle;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;

/** Replays the raw capture prepared by analysis/check_android_inference.py, on the target CPU. */
public final class SurfaceParityInstrumentation extends Instrumentation {
    private String fixture;
    private String requestedModel;
    private int liveDurationMs;
    private int powerPairs;
    private int standbySeconds;
    private boolean alarmSmoke;

    @Override public void onCreate(Bundle args) {
        super.onCreate(args);
        fixture = args.getString("fixture", "");
        requestedModel = args.getString("model_profile", "");
        liveDurationMs = Integer.parseInt(args.getString("live_duration_ms", "0"));
        powerPairs = Integer.parseInt(args.getString("power_pairs", "0"));
        standbySeconds = Integer.parseInt(args.getString("battery_standby_seconds", "0"));
        alarmSmoke = Boolean.parseBoolean(args.getString("battery_alarm_smoke", "false"));
        start();
    }

    @Override public void onStart() {
        Bundle report = new Bundle();
        try {
            if (standbySeconds != 0) {
                report.putString("battery_standby", BatteryStandbyProbe.measure(this, standbySeconds, alarmSmoke).toString());
                finish(Activity.RESULT_OK, report);
                return;
            }
            if (powerPairs != 0) {
                report.putString("power_windows", RecognitionPowerProbe.measure(this, powerPairs).toString());
                finish(Activity.RESULT_OK, report);
                return;
            }
            if (liveDurationMs != 0) {
                report.putString("probe", LiveSurfaceProbe.measure(this, liveDurationMs).toString());
                finish(Activity.RESULT_OK, report);
                return;
            }
            if (!fixture.matches("vp-parity-[a-f0-9]{32}")) throw new IllegalArgumentException("Missing parity capture");
            File dir = new File(getTargetContext().getCacheDir(), fixture);
            JSONObject expected = read(dir, "expected.json");
            RecognitionModel profile = requestedModel.isEmpty() ? RecognitionModel.available()[0]
                    : RecognitionModel.valueOf(requestedModel);
            if (!Arrays.asList(RecognitionModel.available()).contains(profile)) throw new AssertionError("Unsupported model");
            JSONArray order = expected.getJSONArray("class_ids");
            if (order.length() != profile.ids.length) throw new AssertionError("Class count mismatch");
            for (int i = 0; i < order.length(); i++)
                if (!profile.ids[i].equals(order.getString(i))) throw new AssertionError("Class order mismatch");
            float[] values = RecognitionSample.features(dir, read(dir, "metadata.json"), profile.seconds);
            double featureError = error(values, expected.getJSONArray("features"));
            double logitError;
            try (SurfaceClassifier model = new SurfaceClassifier(getTargetContext().getAssets(), profile)) {
                SurfaceClassifier.Prediction first = model.predict(values);
                logitError = error(first.logits, expected.getJSONArray("logits"));
                if (featureError > 0.00002 || logitError > 0.0001 || first.best() != expected.getInt("argmax"))
                    throw new AssertionError("Parity error: features=" + featureError + " logits=" + logitError
                            + " argmax=" + first.best());
                for (int i = 0; i < 30; i++) model.predict(values);
                double[] times = new double[200];
                for (int i = 0; i < times.length; i++) times[i] = model.predict(values).inferenceMs;
                Arrays.sort(times);
                report.putDouble("model_median_ms", (times[99] + times[100]) / 2);
                report.putDouble("model_p95_ms", times[189] + 0.05 * (times[190] - times[189]));
                report.putInt("argmax", first.best());
                report.putString("surface", profile.labels[first.best()]);
                report.putString("profile", profile.name());
                int accepted = profile.seconds == 2 ? first.best()
                        : model.matcher.classify(values, first, Collections.emptyList()).label;
                if (accepted != expected.getInt("decision_without_local_examples"))
                    throw new AssertionError("Reference matcher disagreement: " + accepted);
                report.putInt("decision_without_local_examples", accepted);
            }
            report.putDouble("max_abs_feature_error", featureError);
            report.putDouble("max_abs_logit_error", logitError);
            finish(Activity.RESULT_OK, report);
        } catch (Throwable error) {
            report.putString("error", Log.getStackTraceString(error));
            finish(Activity.RESULT_CANCELED, report);
        }
    }

    private static JSONObject read(File dir, String file) throws Exception {
        return new JSONObject(new String(Files.readAllBytes(new File(dir, file).toPath()), StandardCharsets.UTF_8));
    }

    private static double error(float[] actual, JSONArray expected) throws Exception {
        if (actual.length != expected.length()) throw new AssertionError("Output shape mismatch");
        double max = 0;
        for (int i = 0; i < actual.length; i++)
            max = Math.max(max, Math.abs(actual[i] - expected.getDouble(i)));
        if (!Double.isFinite(max)) throw new AssertionError("Nonfinite output");
        return max;
    }
}
