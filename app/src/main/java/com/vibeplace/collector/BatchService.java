package com.vibeplace.collector;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.os.BatteryManager;
import android.os.Binder;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Checkpointed batches. Each guided placement requires a new foreground confirmation. */
public final class BatchService extends Service {
    public static final String ACTION_BOOT = "com.vibeplace.collector.BATCH_BOOT";
    public static final String ACTION_PAUSE = "com.vibeplace.collector.BATCH_PAUSE";
    public static final String ACTION_CHANGED = "com.vibeplace.collector.BATCH_CHANGED";
    public static volatile BatchService instance;
    private static final String PROGRESS_CHANNEL = "vibeplace_batch_progress";
    private static final String FINISHED_CHANNEL = "vibeplace_batch_finished";
    private static final int PROGRESS_NOTIFICATION = 2101;
    private static final int FINISHED_NOTIFICATION = 2102;
    private static final long MIN_FREE_BYTES = 130L * 1024 * 1024;

    public interface Observer { void onBatchChanged(JSONObject state); }
    public final class LocalBinder extends Binder { public BatchService getService() { return BatchService.this; } }

    private final LocalBinder binder = new LocalBinder();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private CaptureEngine engine;
    private RecordStore records;
    private BatchStore batches;
    private NotificationManager notifications;
    private PowerManager.WakeLock wakeLock;
    private JSONObject state = new JSONObject();
    private Observer observer;
    private TransferSettings transferSettings;
    private volatile TransferClient transferClient;
    private volatile Thread deliveryThread;
    private volatile boolean workerActive;
    private volatile boolean operating, destroyed;
    private boolean foreground;
    private volatile int generation;
    private long lastProgressEventMs, lastBroadcastMs;

    @Override public void onCreate() {
        super.onCreate();
        instance = this;
        engine = new CaptureEngine(this);
        records = new RecordStore(this);
        batches = new BatchStore(this);
        notifications = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        NotificationChannel progress = new NotificationChannel(PROGRESS_CHANNEL,
                "Collection progress", NotificationManager.IMPORTANCE_LOW);
        progress.setSound(null, null);
        progress.enableVibration(false);
        NotificationChannel finished = new NotificationChannel(FINISHED_CHANNEL,
                "Batch updates", NotificationManager.IMPORTANCE_HIGH);
        finished.enableVibration(false);
        // No completion vibration: the phone may remain on a measurement surface.
        if (notifications != null) {
            notifications.createNotificationChannel(progress);
            notifications.createNotificationChannel(finished);
        }
        PowerManager power = (PowerManager) getSystemService(POWER_SERVICE);
        if (power != null) {
            wakeLock = power.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VibePlace:Batch");
            wakeLock.setReferenceCounted(false);
        }
        try {
            JSONObject latest = batches.loadLatest();
            if (latest != null) {
                state = latest;
                reconcile();
                String status = state.optString("status");
                boolean locallyFinished = PlacementProtocol.matches(state.optJSONObject("context"))
                        && !state.optBoolean("auto_upload", true)
                        && state.optInt("completed_count") == state.optInt("target_count");
                if (locallyFinished && (isActiveStatus(status) || "awaiting_placement".equals(status) || "paused".equals(status))
                        && !state.has("collection_finished_at_ms")) {
                    put("status", "complete");
                    put("last_error", "");
                    put("progress_text", "All placements in this batch are saved. Export them from Records.");
                    batches.save(state);
                } else if (isActiveStatus(status)) {
                    put("status", "paused");
                    put("last_error", "Recovered the completed recordings after an interruption. Open the app to resume.");
                    batches.save(state);
                }
            }
        } catch (Exception error) {
            put("status", "paused");
            put("last_error", "Could not load the batch status: " + message(error));
        }
    }

    @Override public IBinder onBind(Intent intent) { return binder; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_PAUSE.equals(intent.getAction())) pauseBatch();
        else if (intent != null && ACTION_BOOT.equals(intent.getAction())) {
            // Satisfy startForegroundService's deadline immediately. Microphone use starts
            // only in an explicit start/resume call while the Activity is visible.
            try {
                if (!foreground) ensureForeground(false);
                // A UI preflight can fail after ACTION_BOOT was sent. Retire that
                // idle foreground notification once the start/resume call has returned.
                main.postDelayed(() -> {
                    if (!operating && !workerActive && !engine.isRunning()) stopForegroundWork();
                }, 1000);
            }
            catch (RuntimeException error) { pauseWithReason("Could not start the recording service: " + message(error)); }
        }
        return START_NOT_STICKY;
    }

    public void setObserver(Observer value) {
        observer = value;
        if (value != null) value.onBatchChanged(snapshot());
    }

    public JSONObject snapshot() {
        JSONObject copy = copy(state);
        try {
            copy.put("running", operating).put("stopping", !operating && (workerActive || engine.isRunning()));
        } catch (Exception ignored) { }
        return copy;
    }

    /** All public operations are called on Android's main thread by the bound Activity. */
    public void startNew(JSONObject context, int targetCount, boolean autoUpload, TransferSettings settings,
                         String position, int angle) throws Exception {
        requireIdle();
        requireMicrophone();
        if (targetCount < 1 || targetCount > 1000) throw new IOException("Choose a batch size from 1 to 1,000.");
        if (context == null || context.optString("surface_id").trim().isEmpty()) {
            throw new IOException("Register and select a surface first.");
        }
        requireHealthyDevice();
        requireBatchSpace(targetCount, 0, false);
        String previous = state.optString("status");
        boolean previousNeedsDelivery = state.has("batch_id") && state.optInt("completed_count")==state.optInt("target_count");
        if ((PlacementProtocol.matches(state.optJSONObject("context")) || previousNeedsDelivery)
                && !"uploaded_awaiting_move".equals(previous) && !"complete".equals(previous)) {
            throw new IOException("Resume or upload the current batch first. Your records are saved.");
        }
        state = batches.create(context, targetCount, autoUpload);
        replaceSettings(settings);
        startConfirmedPlacement(position, angle);
    }

    public void resumeLatest(TransferSettings settings, String position, int angle) throws Exception {
        requireIdle();
        if (!state.has("batch_id")) {
            JSONObject latest = batches.loadLatest();
            if (latest == null) throw new IOException("There is no batch to resume.");
            state = latest;
        }
        // onCreate reconciles persisted state. A waiting checkpoint in this live service
        // already reflects the last atomic commit; a paused/error checkpoint may not.
        if (!"awaiting_placement".equals(state.optString("status"))) reconcile();
        if (state.optInt("completed_count") >= state.optInt("target_count")) {
            retryDelivery(settings);
            return;
        }
        if (!PlacementProtocol.matches(state.optJSONObject("context")))
            throw new IOException("Export the earlier batch from Records, then start a new 2-second placement batch.");
        requireMicrophone();
        requireHealthyDevice();
        requireBatchSpace(state.optInt("target_count"), state.optInt("completed_count"), false);
        replaceSettings(settings);
        startConfirmedPlacement(position, angle);
    }

    public void retryDelivery(TransferSettings settings) throws Exception {
        requireIdle();
        if (!state.has("batch_id")) throw new IOException("There is no batch to upload.");
        reconcile();
        if (state.optInt("completed_count") != state.optInt("target_count")) {
            throw new IOException("Finish recording this batch before uploading.");
        }
        replaceSettings(settings);
        generation++;
        operating = true;
        try {
            ensureForeground(false);
            acquireWakeLock();
            beginDelivery(generation);
        } catch (Exception error) {
            pauseWithReason(message(error));
            throw error;
        }
    }

    public void pauseBatch() {
        if (operating || workerActive || engine.isRunning()) pauseWithReason("Batch paused. Completed recordings are saved.");
        else stopForegroundWork();
    }

    private void startConfirmedPlacement(String position, int angle) throws Exception {
        try {
            JSONObject captureContext = copy(state.getJSONObject("context"));
            PlacementProtocol.apply(captureContext);
            captureContext.put("placement", position);
            captureContext.put("orientation_degrees", angle < 0 ? JSONObject.NULL : angle);
            if (notifications != null) notifications.cancel(FINISHED_NOTIFICATION);
            ensureForeground(true);
            acquireWakeLock();
            generation++;
            operating = true;
            put("last_error", "");
            state.remove("countdown_remaining");
            captureNext(generation, captureContext);
        } catch (Exception error) {
            pauseWithReason(message(error));
            throw error;
        }
    }

    private void captureNext(int token, JSONObject context) {
        if (!current(token)) return;
        int completed = state.optInt("completed_count");
        if (completed >= state.optInt("target_count")) { collectionFinished(token); return; }
        final File pending;
        try {
            requireHealthyDevice();
            pending = records.createPlacementPending();
            context.put("batch_id", state.getString("batch_id"))
                    .put("sample_index", completed + 1).put("trial_number", completed + 1)
                    .put("batch_target_count", state.getInt("target_count"));
            CaptureEngine.Config config = new CaptureEngine.Config();
            config.directory = pending;
            config.durationMs = PlacementProtocol.DURATION_MS;
            config.vibration = true;
            config.requireAccelerometer = true;
            config.context = context;
            put("status", "recording");
            put("current_sample_index", completed + 1);
            put("capture_elapsed_ms", 0);
            put("progress_text", "Recording placement " + (completed + 1) + " of " + state.optInt("target_count"));
            saveCheckpoint();
            changed(true);
            engine.start(config, new CaptureEngine.Listener() {
                @Override public void onProgress(int elapsedMs, int totalMs, double rms, double peak) {
                    if (!current(token)) return;
                    put("capture_elapsed_ms", elapsedMs);
                    put("capture_total_ms", totalMs);
                    put("capture_rms", rms);
                    if (SystemClock.elapsedRealtime() - lastProgressEventMs > 300) {
                        lastProgressEventMs = SystemClock.elapsedRealtime();
                        changed(false);
                    }
                }
                @Override public void onComplete(JSONObject metadata) {
                    if (!current(token)) { records.discard(pending); return; }
                    try {
                        File saved = records.commit(pending, metadata);
                        int now = state.optInt("completed_count") + 1;
                        put("completed_count", now);
                        put("last_record_id", saved.getName());
                        put("last_placement_number", metadata.getInt("placement_number"));
                        JSONArray ids = state.optJSONArray("record_ids");
                        if (ids == null) { ids = new JSONArray(); put("record_ids", ids); }
                        ids.put(saved.getName());
                        if (now == state.optInt("target_count")) collectionFinished(token);
                        else {
                            String prompt = "Placement #" + now + " saved. Lift the phone, choose another spot and set it down face up.";
                            put("status", "awaiting_placement");
                            put("progress_text", prompt);
                            saveCheckpoint();
                            operating = false;
                            clearSettings();
                            stopForegroundWork();
                            postNotice("Lift the phone and choose a new spot", prompt);
                            changed(false);
                        }
                    } catch (Exception error) {
                        pauseWithReason("Could not save the recording or batch progress: " + message(error));
                    }
                }
                @Override public void onError(String error) {
                    records.discard(pending);
                    if (current(token)) pauseWithReason(error);
                    else changed(false);
                }
            });
        } catch (Exception error) { pauseWithReason(message(error)); }
    }

    private void collectionFinished(int token) {
        if (!current(token)) return;
        try {
            put("collection_finished_at_ms", System.currentTimeMillis());
            if (!state.optBoolean("auto_upload", true)) {
                put("status", "complete");
                put("progress_text", "All placements saved. Choose another surface or export this batch from Records.");
                saveCheckpoint();
                operating = false;
                clearSettings();
                stopForegroundWork();
                postNotice("Placements saved", state.optString("progress_text"));
                changed(false);
                return;
            }
            put("progress_text", "Placements saved. Uploading now. You can choose another surface for the next batch.");
            if (!state.optBoolean("move_notification_posted")) {
                postNotice("Batch recording complete", "Saved " + state.optInt("completed_count")
                        + " records. Choose the next surface and keep the screen face up.");
                put("move_notification_posted", true);
            }
            saveCheckpoint();
            // Release the microphone foreground type for the upload phase.
            ensureForeground(false);
            beginDelivery(token);
        } catch (Exception error) { pauseWithReason(message(error)); }
    }

    private void beginDelivery(int token) {
        if (!current(token)) return;
        if (transferSettings == null || transferSettings.sshPassword == null || transferSettings.sshPassword.length == 0) {
            deliveryFailed(token, "Recording complete. Enter your SSH password and retry the upload.");
            return;
        }
        final JSONObject batch = copy(state);
        final TransferSettings settings = transferSettings.copy();
        final TransferClient client = new TransferClient();
        transferClient = client;
        put("status", "packaging");
        put("last_error", "");
        put("progress_text", "Packing the completed recordings");
        try { saveCheckpoint(); }
        catch (Exception error) { settings.clearSecrets(); pauseWithReason(message(error)); return; }
        changed(true);
        workerActive = true;
        worker.submit(() -> {
            deliveryThread = Thread.currentThread();
            try {
                if (!current(token)) return;
                File archive = batches.buildArchive(batch.getString("batch_id"), records);
                if (!current(token) || Thread.currentThread().isInterrupted()) throw new IOException("Upload paused");
                main.post(() -> {
                    if (!current(token)) return;
                    put("archive_path", archive.getAbsolutePath());
                    put("status", "uploading");
                    put("progress_text", "Uploading over SSH and checking the data");
                    try { saveCheckpoint(); } catch (Exception error) { pauseWithReason(message(error)); }
                    changed(true);
                });
                JSONObject receipt = client.upload(settings, archive, batch, (phase, transferred, total) -> {
                    main.post(() -> {
                        if (!current(token)) return;
                        put("upload_phase", phase);
                        put("upload_bytes", transferred);
                        put("upload_total_bytes", total);
                        if (SystemClock.elapsedRealtime() - lastProgressEventMs > 500) {
                            lastProgressEventMs = SystemClock.elapsedRealtime();
                            changed(true);
                        }
                    });
                });
                main.post(() -> deliverySucceeded(token, receipt));
            } catch (Exception error) {
                final String reason = message(error);
                main.post(() -> deliveryFailed(token, reason));
            } finally {
                settings.clearSecrets();
                if (transferClient == client) transferClient = null;
                deliveryThread = null;
                workerActive = false;
                main.post(() -> { if (!operating) changed(false); });
            }
        });
    }

    private void deliverySucceeded(int token, JSONObject receipt) {
        if (!current(token)) return;
        if (!receipt.optBoolean("upload_verified")) {
            deliveryFailed(token, "The server did not confirm file integrity. The recordings are saved on this phone.");
            return;
        }
        put("delivery", copy(receipt));
        put("status", "uploaded_awaiting_move");
        put("last_error", "");
        put("progress_text", "Upload verified. Choose the next surface and start a new batch with the phone face up.");
        try { saveCheckpoint(); }
        catch (Exception error) { pauseWithReason("Upload succeeded. Could not save the local status: " + message(error)); return; }
        operating = false;
        clearSettings();
        stopForegroundWork();
        postNotice("Batch uploaded", "Server verified " + state.optInt("completed_count")
                + " records. Choose a new surface and start the next batch in the app.");
        changed(true);
    }

    private void deliveryFailed(int token, String error) {
        if (!current(token)) return;
        put("status", "upload_failed");
        put("last_error", error);
        put("progress_text", "Recordings saved. Open the app to retry the upload.");
        try { saveCheckpoint(); }
        catch (Exception saveError) { put("last_error", error + ". Could not save the status: " + message(saveError)); }
        operating = false;
        clearSettings();
        stopForegroundWork();
        postNotice("Batch saved. Upload needs attention.", error);
        changed(true);
    }

    private void pauseWithReason(String error) {
        generation++;
        operating = false;
        main.removeCallbacksAndMessages(null);
        engine.cancel();
        TransferClient client = transferClient;
        if (client != null) client.cancel();
        // Interrupt a running worker. A queued worker still enters its finally block,
        // preventing a cancelled-before-start task from leaving workerActive stuck.
        Thread delivering = deliveryThread;
        if (delivering != null) delivering.interrupt();
        put("status", "paused");
        put("last_error", error);
        put("progress_text", error);
        if (state.has("batch_id")) {
            try { saveCheckpoint(); }
            catch (Exception saveError) { put("last_error", error + ". Could not save the status: " + message(saveError)); }
        }
        clearSettings();
        stopForegroundWork();
        postNotice("Collection paused", error);
        changed(true);
    }

    private void reconcile() throws Exception {
        String batchId = state.getString("batch_id");
        List<JSONObject> saved = records.listForBatch(batchId);
        int target = state.getInt("target_count");
        JSONArray ids = new JSONArray();
        int expected = 1;
        for (JSONObject record : saved) {
            JSONObject context = record.optJSONObject("context");
            int index = record.optInt("sample_index", context == null ? -1 : context.optInt("sample_index", -1));
            if (index != expected || index > target) {
                throw new IOException("Batch record numbers are out of order or exceed the target. Check the saved recordings before resuming.");
            }
            ids.put(record.getString("record_id"));
            expected++;
        }
        put("completed_count", saved.size());
        put("record_ids", ids);
        put("current_sample_index", Math.min(saved.size() + 1, target));
        batches.save(state);
    }

    private void requireIdle() throws IOException {
        if (destroyed) throw new IOException("The recording service stopped. Reopen the app.");
        if (operating) throw new IOException("A batch is running. Pause it first.");
        if (workerActive || engine.isRunning()) throw new IOException("The previous action is stopping. Try again in a moment.");
    }

    private void requireMicrophone() throws IOException {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            throw new IOException("Allow microphone access first.");
        }
    }

    private void requireHealthyDevice() throws IOException {
        File storage = getExternalFilesDir("recordings");
        if (storage == null || !storage.isDirectory()) storage = getFilesDir();
        if (storage.getUsableSpace() < MIN_FREE_BYTES) throw new IOException("Less than 130 MiB of storage is available. Free up space to resume the batch.");
        Intent battery = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (battery == null) return;
        int temperature = battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1);
        int level = battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
        int scale = battery.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
        int plugged = battery.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0);
        put("battery_temperature_c", temperature < 0 ? JSONObject.NULL : temperature / 10.0);
        put("battery_percent", level < 0 || scale <= 0 ? JSONObject.NULL : level * 100.0 / scale);
        put("power_plugged", plugged != 0);
        if (temperature >= 450) throw new IOException("The battery reached 45°C. Let it cool before resuming.");
        if (plugged == 0 && level >= 0 && scale > 0 && level * 100.0 / scale < 15) {
            throw new IOException("Battery below 15%. Charge the phone before resuming and note any change in cable contact.");
        }
    }

    /** Reserve the remaining raw recordings plus a complete ZIP before an unattended run. */
    private void requireBatchSpace(int target, int completed, boolean hasArchive) throws IOException {
        File storage = getExternalFilesDir("recordings");
        if (storage == null || !storage.isDirectory()) storage = getFilesDir();
        // A fresh run budgets 800,000 bytes per trial for raw data plus its archive copy.
        // On resume the committed raw data already occupies disk; only the remaining
        // recordings and the complete archive need additional free space.
        long needed = MIN_FREE_BYTES + Math.max(0, target - completed) * 400_000L
                + (hasArchive ? 0L : target * 400_000L);
        long available = storage.getUsableSpace();
        if (available < needed) {
            long neededMb = (needed + 999_999L) / 1_000_000L;
            long availableMb = available / 1_000_000L;
            throw new IOException("Recording and packing this batch needs at least " + neededMb + " MB of free space. Available: "
                    + availableMb + " MB. Free up space to continue.");
        }
    }

    private void replaceSettings(TransferSettings settings) {
        clearSettings();
        transferSettings = settings == null ? null : settings.copy();
        if (transferSettings != null) put("transfer", transferSettings.toJson());
    }

    private void clearSettings() {
        if (transferSettings != null) transferSettings.clearSecrets();
        transferSettings = null;
    }

    private void saveCheckpoint() throws IOException { batches.save(state); }
    private boolean current(int token) { return !destroyed && operating && generation == token; }
    private static boolean isActiveStatus(String value) {
        return "countdown".equals(value) || "recording".equals(value) || "between_records".equals(value)
                || "packaging".equals(value) || "uploading".equals(value);
    }

    private void changed(boolean refreshNotification) {
        if (destroyed) return;
        if (observer != null) observer.onBatchChanged(snapshot());
        long now = SystemClock.elapsedRealtime();
        if (now - lastBroadcastMs > 1000) {
            lastBroadcastMs = now;
            sendBroadcast(new Intent(ACTION_CHANGED).setPackage(getPackageName()));
        }
        if (refreshNotification && foreground && notifications != null) {
            notifications.notify(PROGRESS_NOTIFICATION, progressNotification());
        }
    }

    private PendingIntent contentIntent() {
        Intent open = new Intent(this, BatchActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        try {
            JSONObject context = state.optJSONObject("context");
            open.putExtra("context", context == null ? "{}" : RecordStore.sanitizedCopy(context, true).toString());
        } catch (Exception ignored) { open.putExtra("context", "{}"); }
        return PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
    }

    private Notification progressNotification() {
        int target = state.optInt("target_count", 1000);
        int complete = state.optInt("completed_count");
        String title = "VibePlace · " + complete + " / " + target;
        String detail = LegacyCollectionText.batchMessage(this, state.optString("progress_text", "Preparing collection"));
        Notification.Builder builder = new Notification.Builder(this, PROGRESS_CHANNEL)
                .setSmallIcon(R.drawable.ic_launcher).setContentTitle(title).setContentText(detail)
                .setStyle(new Notification.BigTextStyle().bigText(detail)).setContentIntent(contentIntent())
                .setOnlyAlertOnce(true).setOngoing(true).setCategory(Notification.CATEGORY_PROGRESS)
                .setProgress(target, complete, "packaging".equals(state.optString("status")));
        if (operating) {
            Intent pause = new Intent(this, BatchService.class).setAction(ACTION_PAUSE);
            PendingIntent action = PendingIntent.getService(this, 1, pause,
                    PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
            builder.addAction(new Notification.Action.Builder(null, "Pause", action).build());
        }
        return builder.build();
    }

    private void postNotice(String title, String detail) {
        if (notifications == null) return;
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            put("notification_permission_missing", true);
            return;
        }
        Notification notification = new Notification.Builder(this, FINISHED_CHANNEL)
                .setSmallIcon(R.drawable.ic_launcher).setContentTitle(title).setContentText(detail)
                .setStyle(new Notification.BigTextStyle().bigText(detail)).setContentIntent(contentIntent())
                .setAutoCancel(true).setCategory(Notification.CATEGORY_STATUS).build();
        notifications.notify(FINISHED_NOTIFICATION, notification);
    }

    private void ensureForeground(boolean microphone) {
        Notification notification = progressNotification();
        if (Build.VERSION.SDK_INT >= 29) {
            int types = ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC;
            if (microphone && Build.VERSION.SDK_INT >= 30) types |= ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE;
            startForeground(PROGRESS_NOTIFICATION, notification, types);
        } else startForeground(PROGRESS_NOTIFICATION, notification);
        foreground = true;
    }

    private void acquireWakeLock() {
        if (wakeLock != null && !wakeLock.isHeld()) wakeLock.acquire();
    }

    private void stopForegroundWork() {
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        if (foreground) stopForeground(STOP_FOREGROUND_REMOVE);
        foreground = false;
        stopSelf();
    }

    @Override public void onTimeout(int startId, int fgsType) {
        pauseWithReason("Android reached its foreground service time limit. Recordings are saved. Open the app to resume.");
    }

    @Override public void onDestroy() {
        if (operating || engine.isRunning() || workerActive) pauseWithReason("The service stopped. Completed recordings are saved. Open the app to resume.");
        destroyed = true;
        main.removeCallbacksAndMessages(null);
        engine.cancel();
        clearSettings();
        worker.shutdownNow();
        stopForegroundWork();
        observer = null;
        if (instance == this) instance = null;
        super.onDestroy();
    }

    private void put(String key, Object value) {
        try { state.put(key, value); } catch (Exception ignored) { }
    }

    private static JSONObject copy(JSONObject value) {
        try { return value == null ? new JSONObject() : new JSONObject(value.toString()); }
        catch (Exception ignored) { return new JSONObject(); }
    }

    private static String message(Exception error) {
        String value = error.getMessage();
        return value == null || value.trim().isEmpty() ? error.getClass().getSimpleName() : value;
    }
}
