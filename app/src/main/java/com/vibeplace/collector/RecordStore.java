package com.vibeplace.collector;

import android.content.Context;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TimeZone;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/** Stores complete captures, keeping interrupted recordings out of datasets. */
public final class RecordStore {
    private static final String TAG = "VibePlaceStore";
    private static final String PENDING_PREFIX = ".pending-";
    private static final String PLACEMENT_SUFFIX = "_p2";
    private static final String DIRECTORY_KEY = "recordDirectory";
    private static final int MAX_METADATA_BYTES = 1024 * 1024;
    private static final Object COMMIT_LOCK = new Object();
    private static final Map<String, Set<Integer>> COMMITTED_BATCH_INDICES = new HashMap<>();
    private static final Map<File, Map<String, Integer>> PLACEMENT_NUMBERS = new HashMap<>();
    private final File root;
    private final String applicationId;

    public RecordStore(Context context) {
        Context app = context.getApplicationContext();
        applicationId = app.getPackageName();
        File external = app.getExternalFilesDir("recordings");
        root = external != null && (external.isDirectory() || external.mkdirs())
                ? external : new File(app.getFilesDir(), "recordings");
    }

    public synchronized File createPlacementPending() throws IOException {
        if (!root.isDirectory() && !root.mkdirs()) {
            throw new IOException("Cannot create recording storage: " + root);
        }
        String id = formatUtc("yyyyMMdd'T'HHmmssSSS'Z'", new Date())
                + "_" + UUID.randomUUID() + PLACEMENT_SUFFIX;
        File pending = new File(root, PENDING_PREFIX + id);
        if (!pending.mkdir()) throw new IOException("Cannot create pending recording");
        return pending;
    }

    /** Writes metadata before publishing the recording under its permanent ID. */
    public synchronized File commit(File pending, JSONObject metadata) throws IOException {
        synchronized (COMMIT_LOCK) {
            return commitLocked(pending, metadata);
        }
    }

    private File commitLocked(File pending, JSONObject metadata) throws IOException {
        requirePending(pending);
        if (metadata == null) throw new IOException("Recording metadata is missing");
        String batchId = contextValue(metadata, "batch_id");
        Set<Integer> batchIndices = null;
        int sampleIndex = 0;
        if (!batchId.isEmpty()) {
            requireSafeIdentifier(batchId);
            try { sampleIndex = Integer.parseInt(contextValue(metadata, "sample_index")); }
            catch (NumberFormatException error) { throw new IOException("Batch sample index is missing", error); }
            if (sampleIndex < 1) throw new IOException("Batch sample index must be positive");
            String cacheKey = root.getCanonicalPath() + File.separator + batchId;
            batchIndices = COMMITTED_BATCH_INDICES.get(cacheKey);
            if (batchIndices == null) {
                batchIndices = new HashSet<>();
                for (JSONObject record : listForBatch(batchId)) {
                    try { batchIndices.add(Integer.parseInt(contextValue(record, "sample_index"))); }
                    catch (NumberFormatException ignored) { }
                }
                COMMITTED_BATCH_INDICES.put(cacheKey, batchIndices);
            }
            if (batchIndices.contains(sampleIndex)) throw new IOException("Batch sample index already committed");
        }
        File audio = new File(pending, "audio.wav");
        if (!containedFile(pending, audio) || audio.length() <= 44) {
            throw new IOException("Recording has no complete audio payload");
        }
        String id = pending.getName().substring(PENDING_PREFIX.length());
        File destination = new File(root, id);
        if (destination.exists()) throw new IOException("Recording ID already exists");
        File temporary = new File(pending, "metadata.json.tmp");
        File metadataFile = new File(pending, "metadata.json");
        if (metadataFile.exists() || temporary.exists()) {
            throw new IOException("Pending metadata already exists; preserve it for recovery");
        }
        try {
            Map<String, Integer> numbers = null;
            String placementKey = "";
            int placementNumber = 0;
            if (PlacementProtocol.matches(metadata)) {
                if (contextValue(metadata, "surface_id").isEmpty() || !id.endsWith(PLACEMENT_SUFFIX))
                    throw new IOException("Missing placement identity");
                numbers = placementNumbers();
                placementKey = placementKey(metadata);
                placementNumber = numbers.getOrDefault(placementKey, 0) + 1;
                JSONObject ctx = metadata.getJSONObject("context");
                for (JSONObject object : new JSONObject[]{ctx, metadata}) {
                    object.put("placement_number", placementNumber);
                    object.put("placement_group_id", id);
                    if (batchId.isEmpty()) object.put("trial_number", placementNumber);
                }
            }
            JSONObject saved = sanitizedCopy(metadata, false);
            saved.remove(DIRECTORY_KEY);
            saved.put("record_id", id);
            if (!saved.has("schema_version")) saved.put("schema_version", 1);
            saved.put("status", "complete");
            saved.put("saved_at_utc", formatUtc("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", new Date()));
            try (FileOutputStream output = new FileOutputStream(temporary)) {
                output.write(saved.toString(2).getBytes(StandardCharsets.UTF_8));
                output.getFD().sync();
            }
            if (!temporary.renameTo(metadataFile)) {
                throw new IOException("Cannot finalize recording metadata");
            }
            if (!pending.renameTo(destination)) {
                throw new IOException("Cannot publish recording; pending data has been retained");
            }
            if (batchIndices != null) batchIndices.add(sampleIndex);
            if (numbers != null) numbers.put(placementKey, placementNumber);
            return destination;
        } catch (JSONException error) {
            throw new IOException("Cannot serialize recording metadata", error);
        }
    }

    /** Only a direct, unpublished pending folder can be discarded. */
    public synchronized void discard(File pending) {
        try {
            requirePending(pending);
            deletePendingTree(pending, pending.getCanonicalFile());
        } catch (IOException error) {
            Log.w(TAG, "Pending recording retained: " + error.getMessage());
        }
    }

    /** The returned recordDirectory field is local-only and never exported. */
    public synchronized List<JSONObject> list() {
        return scanCompleted(null, false);
    }

    private List<JSONObject> scanCompleted(String batchId, boolean guidedOnly) {
        List<JSONObject> records = new ArrayList<>();
        File[] folders = root.listFiles();
        if (folders == null) return records;
        for (File directory : folders) {
            if (guidedOnly && !directory.getName().endsWith(PLACEMENT_SUFFIX)) continue;
            if (!directory.isDirectory() || directory.getName().startsWith(".")) continue;
            try {
                if (!isDirectChild(directory)) continue;
                File metadataFile = new File(directory, "metadata.json");
                File audioFile = new File(directory, "audio.wav");
                if (!containedFile(directory, metadataFile)
                        || !containedFile(directory, audioFile) || audioFile.length() <= 44) continue;
                JSONObject metadata = readMetadata(metadataFile);
                if (!"complete".equals(metadata.optString("status"))
                        || !directory.getName().equals(metadata.optString("record_id"))) continue;
                if (batchId != null && !batchId.equals(contextValue(metadata, "batch_id"))) continue;
                metadata.put(DIRECTORY_KEY, directory.getAbsolutePath());
                records.add(metadata);
            } catch (IOException | JSONException error) {
                Log.w(TAG, "Skipping unreadable recording " + directory.getName(), error);
            }
        }
        Collections.sort(records, (left, right) ->
                right.optString("record_id").compareTo(left.optString("record_id")));
        return records;
    }

    private static String placementKey(JSONObject record) {
        return contextValue(record, "surface_id") + "/" + record.optBoolean("is_test");
    }

    // Rebuild once after process restart from atomically published records. Older stationary
    // batches have different IDs and never enter the new placement counters.
    private Map<String, Integer> placementNumbers() throws IOException {
        File key = root.getCanonicalFile();
        Map<String, Integer> numbers = PLACEMENT_NUMBERS.get(key);
        if (numbers != null) return numbers;
        numbers = new HashMap<>();
        File[] dirs = root.listFiles((dir, name) -> !name.startsWith(".") && name.endsWith(PLACEMENT_SUFFIX));
        if (dirs == null && root.exists()) throw new IOException("Could not read the placement count. Check available storage.");
        if (dirs != null) for (File dir : dirs) {
            if (!dir.isDirectory()) continue;
            try {
                JSONObject record = readMetadata(new File(dir, "metadata.json"));
                if (PlacementProtocol.matches(record) && "complete".equals(record.optString("status"))
                        && dir.getName().equals(record.optString("record_id"))) {
                    String group = placementKey(record);
                    numbers.put(group, Math.max(numbers.getOrDefault(group, 0), record.getInt("placement_number")));
                }
            } catch (JSONException error) { throw new IOException("Could not read placement record " + dir.getName(), error); }
        }
        PLACEMENT_NUMBERS.put(key, numbers);
        return numbers;
    }

    public int placementCount(String surfaceId, boolean isTest) throws IOException {
        synchronized (COMMIT_LOCK) {
            return placementNumbers().getOrDefault(surfaceId + "/" + isTest, 0);
        }
    }

    /** Only committed records are returned; the current .pending capture never counts. */
    public synchronized List<JSONObject> listForBatch(String batchId) {
        if (batchId == null || batchId.isEmpty()) return new ArrayList<>();
        List<JSONObject> result = scanCompleted(batchId, false);
        Collections.sort(result, (left, right) -> {
            int comparison = Integer.compare(sampleIndex(left), sampleIndex(right));
            return comparison != 0 ? comparison
                    : left.optString("record_id").compareTo(right.optString("record_id"));
        });
        return result;
    }

    public synchronized int getRecordCountForBatch(String batchId) {
        return listForBatch(batchId).size();
    }

    public synchronized int maximumSampleIndexForBatch(String batchId) {
        int maximum = 0;
        for (JSONObject record : listForBatch(batchId)) maximum = Math.max(maximum, sampleIndex(record));
        return maximum;
    }

    private static int sampleIndex(JSONObject record) {
        try { return Integer.parseInt(contextValue(record, "sample_index")); }
        catch (NumberFormatException ignored) { return 0; }
    }

    /** Exports a consistent completed-record snapshot without closing caller's stream. */
    public synchronized void exportZip(OutputStream output) throws IOException {
        exportSnapshot(output, list(), null, false);
    }

    public synchronized void exportPlacements(OutputStream output) throws IOException {
        List<JSONObject> guided = scanCompleted(null, true);
        guided.removeIf(record -> !PlacementProtocol.matches(record) || record.optBoolean("is_test"));
        exportSnapshot(output, guided, null, true);
    }

    /** Batch archives contain exactly the committed records carrying this batch ID. */
    public synchronized void exportBatchZip(OutputStream output, String batchId, JSONObject state)
            throws IOException {
        requireSafeIdentifier(batchId);
        if (state == null || !batchId.equals(state.optString("batch_id"))) {
            throw new IOException("Batch archive metadata does not match batch ID");
        }
        exportSnapshot(output, listForBatch(batchId), state, false);
    }

    private void exportSnapshot(OutputStream output, List<JSONObject> records, JSONObject batch, boolean formalPlacements)
            throws IOException {
        JSONObject manifest = new JSONObject();
        JSONArray entries = new JSONArray();
        try {
            manifest.put("format", "vibeplace-dataset");
            manifest.put("schema_version", 1);
            manifest.put("application_id", applicationId);
            manifest.put("exported_at_utc", formatUtc("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", new Date()));
            manifest.put("record_count", records.size());
            manifest.put("index_file", "index.csv");
            manifest.put("records", entries);
            if (formalPlacements) manifest.put("collection_mode", PlacementProtocol.MODE).put("formal_only", true);
            if (batch != null) {
                manifest.put("batch_id", batch.optString("batch_id"));
                manifest.put("batch_file", "batch.json");
                manifest.put("split_note", "Keep each placement_group_id and its derived windows in one partition. Hold out complete sessions or collection days for evaluation.");
            }
            manifest.put("timing_note", "Raw WAV includes pre/post roll. Excitation frame offsets are estimates; vibration actuator onset is not directly measured.");
            manifest.put("test_note", formalPlacements ? "Formal guided placements only." : "Use is_test to identify diagnostic recordings.");
            try (ZipOutputStream zip = new ZipOutputStream(new BufferedOutputStream(
                    new FilterOutputStream(output) {
                        @Override public void close() throws IOException { flush(); }
                    }))) {
                for (JSONObject record : records) {
                    if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException("Dataset export paused");
                    File directory = new File(record.getString(DIRECTORY_KEY));
                    String id = directory.getName();
                    requireSafeIdentifier(id);
                    if (!isDirectChild(directory) || !id.equals(record.optString("record_id"))) {
                        throw new IOException("Invalid recording directory in export");
                    }
                    JSONObject entry = new JSONObject();
                    entry.put("record_id", id);
                    entry.put("directory", id + "/");
                    entry.put("metadata", id + "/metadata.json");
                    entry.put("audio", id + "/audio.wav");
                    addFile(zip, id + "/audio.wav", directory, new File(directory, "audio.wav"));
                    // Serialize a copy to guarantee the local directory is absent from exports.
                    JSONObject exported = sanitizedCopy(record, false);
                    exported.remove(DIRECTORY_KEY);
                    addText(zip, id + "/metadata.json", exported.toString(2));
                    File accelerometer = new File(directory, "accelerometer.csv");
                    if (containedFile(directory, accelerometer)) {
                        addFile(zip, id + "/accelerometer.csv", directory, accelerometer);
                        entry.put("accelerometer", id + "/accelerometer.csv");
                    }
                    entries.put(entry);
                }
                addText(zip, "dataset_manifest.json", manifest.toString(2));
                addText(zip, "index.csv", buildIndex(records));
                if (batch != null) {
                    JSONObject exportedBatch = sanitizedCopy(batch, true);
                    exportedBatch.put("data_status", "complete");
                    exportedBatch.put("completed_count", records.size());
                    JSONArray recordIds = new JSONArray();
                    for (JSONObject record : records) recordIds.put(record.optString("record_id"));
                    exportedBatch.put("record_ids", recordIds);
                    addText(zip, "batch.json", exportedBatch.toString(2));
                }
            }
        } catch (JSONException error) {
            throw new IOException("Cannot construct export metadata", error);
        }
    }

    private static String buildIndex(List<JSONObject> records) {
        String[] columns = {"record_id", "saved_at_utc", "surface_id", "surface_name",
                "surface_kind", "session_label", "placement", "orientation_degrees", "phone_case",
                "batch_id", "placement_group_id", "sample_index", "collection_mode",
                "trial_number", "is_test", "screen_orientation", "notes", "vibration_requested",
                "requested_duration_ms", "sample_rate_hz", "audio_frames", "audio_duration_ms",
                "pre_roll_requested_ms", "post_roll_requested_ms", "excitation_request_boottime_ns",
                "excitation_request_frames_already_read", "excitation_request_frame_estimate",
                "rms_normalized", "peak_normalized", "clipped_fraction", "audio_file", "metadata_file",
                "placement_number", "contact_side", "placement_protocol", "independent_replacement", "collection_local_date"};
        StringBuilder csv = new StringBuilder();
        appendRow(csv, columns);
        for (JSONObject record : records) {
            String id = record.optString("record_id");
            appendRow(csv, new String[] {id, value(record, "saved_at_utc"),
                    contextValue(record, "surface_id"), contextValue(record, "surface_name"),
                    contextValue(record, "surface_kind"), contextValue(record, "session_label"),
                    contextValue(record, "placement"), contextValue(record, "orientation_degrees"),
                    contextValue(record, "phone_case"), contextValue(record, "batch_id"),
                    contextValue(record, "placement_group_id"), contextValue(record, "sample_index"),
                    contextValue(record, "collection_mode"), contextValue(record, "trial_number"),
                    contextValue(record, "is_test"), contextValue(record, "screen_orientation"),
                    contextValue(record, "notes"), nested(record, "vibration", "requested"),
                    nested(record, "vibration", "requested_duration_ms"),
                    nested(record, "audio", "sample_rate_hz"), nested(record, "audio", "frames"),
                    nested(record, "audio", "duration_ms"),
                    nested(record, "timing", "pre_roll_requested_ms"),
                    nested(record, "timing", "post_roll_requested_ms"),
                    nested(record, "timing", "excitation_request_boottime_ns"),
                    nested(record, "timing", "excitation_request_frames_already_read"),
                    nested(record, "timing", "excitation_request_frame_estimate"),
                    nested(record, "quality", "rms_normalized"),
                    nested(record, "quality", "peak_normalized"),
                    nested(record, "quality", "clipped_fraction"),
                    id + "/audio.wav", id + "/metadata.json", contextValue(record, "placement_number"),
                    contextValue(record, "contact_side"), contextValue(record, "placement_protocol"),
                    contextValue(record, "independent_replacement"), contextValue(record, "collection_local_date")});
        }
        return csv.toString();
    }

    private static String contextValue(JSONObject object, String key) {
        if (object.has(key) && !object.isNull(key)) return value(object, key);
        return nested(object, "context", key);
    }

    static void requireSafeIdentifier(String id) throws IOException {
        if (id == null || !id.matches("[A-Za-z0-9][A-Za-z0-9._-]{0,127}")) {
            throw new IOException("Invalid storage identifier");
        }
    }

    /** Secrets are never written to disk. Batch exports additionally omit filesystem paths. */
    static JSONObject sanitizedCopy(JSONObject source, boolean stripPaths) throws JSONException {
        JSONObject copy = new JSONObject();
        Iterator<String> keys = source.keys();
        while (keys.hasNext()) {
            String key = keys.next();
            String lower = key.toLowerCase(Locale.ROOT);
            if (lower.contains("password") || lower.contains("passphrase")
                    || lower.contains("private_key") || lower.contains("credential")
                    || lower.contains("secret") || lower.endsWith("_token")
                    || lower.equals("token")) continue;
            if (stripPaths && (lower.equals("path") || lower.endsWith("_path")
                    || lower.endsWith("_paths") || lower.equals("recorddirectory")
                    || lower.equals("directory"))) continue;
            copy.put(key, sanitizedValue(source.opt(key), stripPaths));
        }
        return copy;
    }

    private static Object sanitizedValue(Object value, boolean stripPaths) throws JSONException {
        if (value instanceof JSONObject) return sanitizedCopy((JSONObject) value, stripPaths);
        if (value instanceof JSONArray) {
            JSONArray source = (JSONArray) value;
            JSONArray copy = new JSONArray();
            for (int index = 0; index < source.length(); index++) {
                copy.put(sanitizedValue(source.opt(index), stripPaths));
            }
            return copy;
        }
        return value;
    }

    private static String nested(JSONObject object, String group, String key) {
        JSONObject child = object.optJSONObject(group);
        return child == null ? "" : value(child, key);
    }

    private static String value(JSONObject object, String key) {
        Object value = object.opt(key);
        return value == null || value == JSONObject.NULL ? "" : value.toString();
    }

    private static void appendRow(StringBuilder csv, String[] values) {
        for (int index = 0; index < values.length; index++) {
            if (index > 0) csv.append(',');
            csv.append('"').append(values[index].replace("\"", "\"\"")).append('"');
        }
        csv.append("\r\n");
    }

    private static void addText(ZipOutputStream zip, String name, String content) throws IOException {
        zip.putNextEntry(new ZipEntry(name));
        zip.write(content.getBytes(StandardCharsets.UTF_8));
        zip.closeEntry();
    }

    private static void addFile(ZipOutputStream zip, String name, File directory, File file)
            throws IOException {
        if (!containedFile(directory, file)) throw new IOException("Missing export file: " + name);
        zip.putNextEntry(new ZipEntry(name));
        byte[] buffer = new byte[32768];
        try (BufferedInputStream input = new BufferedInputStream(new FileInputStream(file))) {
            int size;
            while ((size = input.read(buffer)) != -1) {
                if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException("Dataset export paused");
                zip.write(buffer, 0, size);
            }
        }
        zip.closeEntry();
    }

    private static JSONObject readMetadata(File file) throws IOException, JSONException {
        long length = file.length();
        if (length == 0 || length > MAX_METADATA_BYTES) throw new IOException("Invalid metadata size");
        byte[] bytes = new byte[(int) length];
        try (FileInputStream input = new FileInputStream(file)) {
            int offset = 0;
            while (offset < bytes.length) {
                int size = input.read(bytes, offset, bytes.length - offset);
                if (size < 0) throw new IOException("Truncated metadata");
                offset += size;
            }
        }
        return new JSONObject(new String(bytes, StandardCharsets.UTF_8));
    }

    private boolean isDirectChild(File file) throws IOException {
        return root.getCanonicalFile().equals(file.getCanonicalFile().getParentFile());
    }

    private void requirePending(File pending) throws IOException {
        if (pending == null || !pending.isDirectory() || !isDirectChild(pending)
                || !pending.getName().startsWith(PENDING_PREFIX)
                || !pending.getName().equals(pending.getCanonicalFile().getName())
                || pending.getName().length() <= PENDING_PREFIX.length()) {
            throw new IOException("Refusing operation outside a pending recording");
        }
    }

    private static boolean containedFile(File directory, File file) throws IOException {
        return file.isFile() && directory.getCanonicalFile().equals(file.getCanonicalFile().getParentFile());
    }

    private static void deletePendingTree(File file, File pendingRoot) throws IOException {
        File canonical = file.getCanonicalFile();
        String prefix = pendingRoot.getPath() + File.separator;
        if (!canonical.equals(pendingRoot) && !canonical.getPath().startsWith(prefix)) {
            throw new IOException("Refusing to follow a path outside pending recording");
        }
        // Metadata creation means a completed capture reached the publishing step.
        if (canonical.equals(pendingRoot) && (new File(file, "metadata.json").isFile()
                || new File(file, "metadata.json.tmp").isFile())) {
            throw new IOException("Pending metadata retained for recovery");
        }
        File[] children = file.listFiles();
        if (children != null) {
            for (File child : children) deletePendingTree(child, pendingRoot);
        }
        if (!file.delete()) throw new IOException("Cannot delete pending file: " + file.getName());
    }

    private static String formatUtc(String pattern, Date date) {
        SimpleDateFormat formatter = new SimpleDateFormat(pattern, Locale.US);
        formatter.setTimeZone(TimeZone.getTimeZone("UTC"));
        return formatter.format(date);
    }
}
