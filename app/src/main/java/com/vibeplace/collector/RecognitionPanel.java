package com.vibeplace.collector;

import android.Manifest;
import android.app.AlertDialog;
import android.content.pm.PackageManager;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Foreground capture, classification and ephemeral storage for the recognition tab. */
final class RecognitionPanel {
    static final int MIC_REQUEST = 43;
    private final RecognitionModel model;
    private final MainActivity host;
    private final CaptureEngine engine;
    private final SurfaceCalibration calibration;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private SurfaceClassifier classifier; // accessed only on worker
    private SurfaceClassifier firstSecondControl;
    private Run current;
    private boolean closed;
    private final Runnable startAfterSettling = this::capture;
    private View panel;
    private String result = "Ready to identify", detail = "Use the same phone case you used for collection.", timing = "";
    private boolean hasResult;
    private double[] unlabelled;
    private String calibrationNote = "";

    private enum Phase { SETTLING, CAPTURING, ANALYZING }
    private static final class Run {
        Phase phase = Phase.SETTLING;
        File directory;
        boolean cancelled;
        long captureStart;
    }

    RecognitionPanel(MainActivity host, CaptureEngine engine, RecognitionModel model) {
        this.host = host;
        this.engine = engine;
        this.model = model;
        calibration = new SurfaceCalibration(host);
    }

    void attach(LinearLayout parent) {
        panel = host.getLayoutInflater().inflate(R.layout.recognition, parent, false);
        parent.addView(panel);
        ((TextView) panel.findViewById(R.id.recognition_caption)).setText(model.title);
        if (model.seconds == 2) {
            ((TextView) panel.findViewById(R.id.recognition_intro)).setText("Place the phone face up with its back on the surface. Once it is steady, tap Identify surface.");
            panel.findViewById(R.id.recognition_footer).setVisibility(View.GONE);
        }
        panel.findViewById(R.id.recognition_start).setOnClickListener(v -> {
            if (isBusy()) cancel(); else requestStart();
        });
        panel.findViewById(R.id.recognition_calibrate).setOnClickListener(v -> labelLast());
        panel.findViewById(R.id.recognition_manage).setOnClickListener(v -> manageCalibration());
        Button change = panel.findViewById(R.id.recognition_switch_model);
        if (RecognitionModel.available().length > 1) {
            change.setVisibility(View.VISIBLE);
            change.setText("Change model");
            change.setOnClickListener(v -> host.chooseRecognitionModel());
        }
        draw();
    }

    boolean isBusy() { return current != null; }

    private void draw() {
        if (closed || panel == null) return;
        ((TextView) panel.findViewById(R.id.recognition_result)).setText(result);
        TextView details = panel.findViewById(R.id.recognition_detail);
        details.setText(detail);
        details.setVisibility(detail.isEmpty() ? View.GONE : View.VISIBLE);
        TextView time = panel.findViewById(R.id.recognition_time);
        time.setText(timing);
        time.setVisibility(timing.isEmpty() ? View.GONE : View.VISIBLE);
        Button button = panel.findViewById(R.id.recognition_start);
        button.setText(isBusy() ? "Cancel measurement" : (hasResult ? "Measure again" : "Identify surface"));
        button.setEnabled(current == null || !current.cancelled);
        panel.findViewById(R.id.recognition_switch_model).setEnabled(!isBusy());
        panel.findViewById(R.id.recognition_calibrate).setVisibility(!isBusy() && unlabelled != null ? View.VISIBLE : View.GONE);
        int stored = 0;
        for (int c = 0; c < SurfaceMatcher.IDS.length; c++) stored += calibration.count(c);
        Button manage = panel.findViewById(R.id.recognition_manage);
        manage.setVisibility(model == RecognitionModel.CALIBRATED && stored > 0 && !isBusy() ? View.VISIBLE : View.GONE);
        TextView note = panel.findViewById(R.id.recognition_calibration_note);
        note.setText(calibrationNote);
        note.setVisibility(calibrationNote.isEmpty() ? View.GONE : View.VISIBLE);
        ProgressBar progress = panel.findViewById(R.id.recognition_progress);
        progress.setVisibility(current != null && !current.cancelled && current.phase == Phase.CAPTURING
                ? View.VISIBLE : View.GONE);
        progress.setProgress(0);
        host.updateRecognitionNavigation();
    }

    private void labelLast() {
        final double[] sample = unlabelled;
        if (sample == null || isBusy()) return;
        new AlertDialog.Builder(host).setTitle("Which surface was the phone on?")
                .setItems(SurfaceClassifier.LABELS, (dialog, c) -> {
                    if (unlabelled != sample || isBusy()) return;
                    try {
                        int count = calibration.add(c, sample);
                        unlabelled = null;
                        calibrationNote = "Labeled as " + SurfaceClassifier.LABELS[c] + ". Samples saved: " + count + "."
                                + (count == 1 ? " Lift and replace the phone, then measure and label it again." : " These examples will be used in future measurements.");
                        draw();
                    } catch (org.json.JSONException e) {
                        Toast.makeText(host, "Could not save this calibration sample.", Toast.LENGTH_LONG).show();
                    }
                }).setNegativeButton("Cancel", null).show();
    }

    private void manageCalibration() {
        String[] names = new String[SurfaceMatcher.IDS.length];
        for (int c = 0; c < names.length; c++)
            names[c] = SurfaceClassifier.LABELS[c] + " · " + calibration.count(c);
        new AlertDialog.Builder(host).setTitle("Calibration samples on this phone").setItems(names, (list, c) -> {
            if (calibration.count(c) == 0) return;
            new AlertDialog.Builder(host).setTitle("Clear samples for " + SurfaceClassifier.LABELS[c] + "?")
                    .setMessage("Future measurements will use the original training references for this surface.")
                    .setNegativeButton("Cancel", null).setPositiveButton("Clear", (dialog, which) -> {
                        calibration.clear(c);
                        calibrationNote = "Cleared calibration samples for " + SurfaceClassifier.LABELS[c] + ".";
                        draw();
                    }).show();
        }).setNegativeButton("Close", null).show();
    }

    private boolean batchActive() {
        BatchService service = BatchService.instance;
        if (service == null) return false;
        JSONObject snapshot = service.snapshot();
        return snapshot.optBoolean("running") || snapshot.optBoolean("stopping")
                || BatchActivity.isActiveStatus(snapshot.optString("status"));
    }

    private void requestStart() {
        if (closed || isBusy()) return;
        if (batchActive() || engine.isRunning()) {
            finish("Recording in progress", "Finish collection before testing a surface.", "", false);
            return;
        }
        if (host.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            host.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MIC_REQUEST);
            return;
        }
        current = new Run();
        unlabelled = null;
        calibrationNote = "";
        result = "Release the phone";
        detail = "Keep the phone still for the " + model.seconds + "-second vibration.";
        hasResult = false;
        timing = "";
        draw();
        main.postDelayed(startAfterSettling, 1500);
    }

    void onPermission(boolean granted) {
        if (granted) requestStart();
        else finish("Microphone access required", "Allow recording in app permissions, then tap Identify surface.", "", false);
    }

    private void capture() {
        Run run = current;
        if (closed || run == null || run.cancelled) return;
        if (batchActive() || engine.isRunning()) {
            finish("Recording in progress", "Finish collection before testing a surface.", "", false);
            return;
        }
        run.directory = new File(host.getCacheDir(), "vp-surface-" + UUID.randomUUID());
        if (!run.directory.mkdir()) {
            finish("Could not start the measurement", "Check available storage and try again.", "", false);
            return;
        }
        run.phase = Phase.CAPTURING;
        result = "Measuring";
        detail = "Recording sound and acceleration. Keep the phone still.";
        draw();
        CaptureEngine.Config config = new CaptureEngine.Config();
        config.directory = run.directory;
        config.vibration = true;
        config.durationMs = model.seconds * 1000;
        config.requireAccelerometer = true;
        config.requireFaceUp = model.seconds == 2;
        run.captureStart = SystemClock.elapsedRealtimeNanos();
        engine.start(config, new CaptureEngine.Listener() {
            @Override public void onProgress(int elapsed, int total, double rms, double peak) {
                if (!closed && current == run && !run.cancelled)
                    ((ProgressBar) panel.findViewById(R.id.recognition_progress)).setProgress(1000 * elapsed / Math.max(1, total));
            }
            @Override public void onError(String message) {
                discardFiles(run);
                if (!closed && current == run) {
                    if (run.cancelled) finishCancelled();
                    else finish("Measure again", message, "", false);
                }
            }
            @Override public void onComplete(JSONObject metadata) {
                if (closed || run.cancelled || current != run) {
                    discardFiles(run);
                    if (!closed && current == run) finishCancelled();
                    return;
                }
                run.phase = Phase.ANALYZING;
                result = "Identifying surface";
                detail = "Comparing the signal with the " + model.labels.length + " trained surfaces.";
                draw();
                worker.execute(() -> analyze(run, metadata));
            }
        });
    }

    private void analyze(Run run, JSONObject metadata) {
        try {
            long featureStart = SystemClock.elapsedRealtimeNanos();
            float[] features = RecognitionSample.features(run.directory, metadata, model.seconds);
            double featureMs = (SystemClock.elapsedRealtimeNanos() - featureStart) / 1e6;
            if (classifier == null) classifier = new SurfaceClassifier(host.getAssets(), model);
            SurfaceClassifier.Prediction p = classifier.predict(features);
            final String label, description;
            final double[] signature;
            if (model == RecognitionModel.DAILY) {
                label = model.labels[p.best()];
                description = "";
                signature = null;
                if (BuildConfig.DEBUG) Log.d("VibePlaceDaily", "class=" + model.ids[p.best()] + " scores=" + Arrays.toString(p.logits));
            } else if (model == RecognitionModel.SEVEN) {
                if (firstSecondControl == null) firstSecondControl = new SurfaceClassifier(host.getAssets());
                float[] first = RecognitionSample.features(run.directory, metadata, 1);
                SurfaceClassifier.Prediction control = firstSecondControl.predict(first);
                label = model.labels[p.best()];
                description = "1-second comparison model: " + SurfaceClassifier.LABELS[control.best()] + ".";
                signature = null;
                Log.d("VibePlace2sTrial", "two=" + Arrays.toString(p.logits) + " one=" + Arrays.toString(control.logits)
                        + " log10_audio_rms=" + features[64] + " log10_motion_rms=" + Arrays.toString(Arrays.copyOfRange(features, 72, 75)));
            } else {
                SurfaceMatcher.Result match = classifier.matcher.classify(features, p, calibration.snapshot());
                label = match.label < 0 ? "Unable to confirm" : SurfaceClassifier.LABELS[match.label];
                description = match.message;
                signature = match.signature;
                if (BuildConfig.DEBUG)
                    Log.d("VibePlaceInfer", "model=" + SurfaceMatcher.IDS[p.best()] + " decision="
                            + (match.label < 0 ? "unknown" : SurfaceMatcher.IDS[match.label]) + " local=" + match.local);
            }
            main.post(() -> {
                if (closed || current != run) return;
                if (run.cancelled) { finishCancelled(); return; }
                double totalSeconds = (SystemClock.elapsedRealtimeNanos() - run.captureStart) / 1e9;
                String times = String.format(Locale.US, "Capture to result %.2f s · Features %.0f ms · Model %.1f ms",
                        totalSeconds, featureMs, p.inferenceMs);
                unlabelled = signature;
                finish(label, description, times, true);
            });
        } catch (Exception | LinkageError error) {
            Log.w("VibePlaceInfer", "Surface inference failed", error);
            String message = error instanceof IOException ? error.getMessage() : "Could not finish identifying the surface. Try again.";
            main.post(() -> {
                if (closed || current != run) return;
                if (run.cancelled) finishCancelled(); else finish("Measure again", message, "", false);
            });
        } finally { discardFiles(run); }
    }

    private void finish(String title, String description, String times, boolean success) {
        current = null;
        if (!success) unlabelled = null;
        result = title;
        detail = description;
        timing = times;
        hasResult = success;
        draw();
    }

    void cancel() {
        Run run = current;
        if (run == null || run.cancelled) return;
        run.cancelled = true;
        if (run.phase == Phase.SETTLING) {
            main.removeCallbacks(startAfterSettling);
            finishCancelled();
        } else {
            result = "Canceling";
            detail = "";
            draw();
            if (run.phase == Phase.CAPTURING) engine.cancel();
        }
    }

    private void finishCancelled() { finish("Canceled", "Set the phone down and try again.", "", false); }

    private static void discardFiles(Run run) {
        if (run.directory == null) return;
        for (String name : new String[]{"audio.wav", "accelerometer.csv"}) {
            File file = new File(run.directory, name);
            if (file.exists() && !file.delete()) Log.w("VibePlaceInfer", "Could not remove cached " + name);
        }
        if (!run.directory.delete()) Log.w("VibePlaceInfer", "Could not remove capture cache directory");
    }

    void close() {
        closed = true;
        cancel();
        panel = null;
        worker.execute(() -> {
            try {
                if (classifier != null) classifier.close();
                if (firstSecondControl != null) firstSecondControl.close();
            }
            catch (Exception error) { Log.w("VibePlaceInfer", "Could not close model", error); }
        });
        worker.shutdown();
    }
}
