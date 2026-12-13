package com.vibeplace.collector;

import android.content.Context;
import android.util.AtomicFile;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.TimeZone;
import java.util.UUID;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** Durable batch checkpoints. Recording directories remain authoritative after interruption. */
public final class BatchStore {
    private static final Object STORAGE_LOCK = new Object();
    private static final Object ARCHIVE_LOCK = new Object();
    private static final int MAX_STATE_BYTES = 8 * 1024 * 1024;
    private final File batches;
    private final File uploads;

    public BatchStore(Context context) {
        Context app = context.getApplicationContext();
        batches = new File(app.getFilesDir(), "batches");
        File external = app.getExternalFilesDir("uploads");
        uploads = external != null ? external : new File(app.getFilesDir(), "uploads");
    }

    public synchronized JSONObject create(JSONObject context, int targetCount, boolean autoUpload)
            throws IOException {
        if (targetCount < 1 || targetCount > 100000) throw new IOException("Invalid batch target count");
        Date now = new Date();
        String id = "batch_" + formatUtc("yyyyMMdd'T'HHmmssSSS'Z'", now) + "_" + UUID.randomUUID();
        try {
            JSONObject state = new JSONObject();
            JSONObject copiedContext = context == null ? new JSONObject()
                    : RecordStore.sanitizedCopy(context, false);
            copiedContext.put("batch_id", id);
            copiedContext.remove("placement_group_id");
            copiedContext.remove("placement");
            copiedContext.remove("orientation_degrees");
            PlacementProtocol.apply(copiedContext);
            state.put("schema_version", 1);
            state.put("batch_id", id);
            state.put("status", "ready");
            state.put("context", copiedContext);
            state.put("target_count", targetCount);
            state.put("duration_ms", PlacementProtocol.DURATION_MS);
            state.put("auto_upload", autoUpload);
            state.put("completed_count", 0);
            state.put("record_ids", new JSONArray());
            String createdAt = formatUtc("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", now);
            state.put("created_at", createdAt);
            state.put("created_at_utc", createdAt);
            state.put("placement_note", "Each saved recording has its own operator-confirmed placement_group_id. Keep its prefixes together and hold out complete collection days for evaluation.");
            save(state);
            return state;
        } catch (JSONException error) {
            throw new IOException("Cannot create batch metadata", error);
        }
    }

    /** Returns the newest batch, including a checkpoint AtomicFile can recover from its backup. */
    public synchronized JSONObject loadLatest() throws IOException {
        synchronized (STORAGE_LOCK) {
            File[] files = batches.listFiles();
            if (files == null) return null;
            Set<String> found = new HashSet<>();
            for (File file : files) {
                String name = file.getName();
                if (name.endsWith(".json.bak")) found.add(name.substring(0, name.length() - 9));
                else if (name.endsWith(".json")) found.add(name.substring(0, name.length() - 5));
            }
            List<String> identifiers = new ArrayList<>(found);
            Collections.sort(identifiers, Collections.reverseOrder());
            if (identifiers.isEmpty()) return null;
            // Never silently resume an older batch if the most recent checkpoint is corrupt.
            return load(identifiers.get(0));
        }
    }

    public synchronized JSONObject load(String id) throws IOException {
        synchronized (STORAGE_LOCK) {
            File file = stateFile(id);
            AtomicFile atomic = new AtomicFile(file);
            try (FileInputStream input = atomic.openRead();
                 ByteArrayOutputStream output = new ByteArrayOutputStream()) {
                byte[] buffer = new byte[8192];
                int size;
                int total = 0;
                while ((size = input.read(buffer)) != -1) {
                    total += size;
                    if (total > MAX_STATE_BYTES) throw new IOException("Batch checkpoint is too large");
                    output.write(buffer, 0, size);
                }
                JSONObject state = new JSONObject(new String(output.toByteArray(), StandardCharsets.UTF_8));
                if (!id.equals(state.optString("batch_id"))) throw new IOException("Batch checkpoint ID mismatch");
                return state;
            } catch (JSONException error) {
                throw new IOException("Cannot read batch checkpoint", error);
            }
        }
    }

    /** AtomicFile syncs and commits a replacement, preserving the previous checkpoint on failure. */
    public synchronized void save(JSONObject state) throws IOException {
        synchronized (STORAGE_LOCK) {
            if (state == null) throw new IOException("Batch state is missing");
            ensureDirectory(batches);
            AtomicFile atomic = new AtomicFile(stateFile(state.optString("batch_id")));
            FileOutputStream output = null;
            try {
                JSONObject saved = RecordStore.sanitizedCopy(state, false);
                saved.put("updated_at_utc", formatUtc("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", new Date()));
                byte[] bytes = saved.toString(2).getBytes(StandardCharsets.UTF_8);
                if (bytes.length > MAX_STATE_BYTES) throw new IOException("Batch checkpoint is too large");
                output = atomic.startWrite();
                output.write(bytes);
                output.getFD().sync();
                atomic.finishWrite(output);
                output = null;
            } catch (JSONException error) {
                throw new IOException("Cannot save batch checkpoint", error);
            } finally {
                if (output != null) atomic.failWrite(output);
            }
        }
    }

    /** Publishes an immutable archive. Retries reuse exactly its original bytes. */
    public synchronized File buildArchive(String batchId, RecordStore records) throws IOException {
        synchronized (ARCHIVE_LOCK) {
            return buildArchiveLocked(batchId, records);
        }
    }

    private File buildArchiveLocked(String batchId, RecordStore records) throws IOException {
        checkInterrupted();
        JSONObject state = load(batchId);
        int target = state.optInt("target_count");
        List<JSONObject> snapshot = records.listForBatch(batchId);
        int count = snapshot.size();
        if (target < 1 || count != target) {
            throw new IOException("Batch is incomplete: " + count + "/" + target);
        }
        ensureDirectory(uploads);
        File archive = containedChild(uploads, batchId + ".zip");
        if (archive.exists()) {
            try {
                validateArchive(archive, batchId, snapshot);
                return archive;
            } catch (InterruptedIOException error) {
                throw error;
            } catch (IOException error) {
                throw new IOException("Existing batch archive failed validation and has been preserved; inspect it before retrying: "
                        + archive.getName(), error);
            }
        }
        File pending = containedChild(uploads, batchId + ".zip.pending");
        // A retry may overwrite only its own unpublished archive; original records stay intact.
        try (FileOutputStream output = new FileOutputStream(pending)) {
            records.exportBatchZip(output, batchId, state);
            checkInterrupted();
            output.getFD().sync();
        }
        checkInterrupted();
        Files.move(pending.toPath(), archive.toPath(), StandardCopyOption.ATOMIC_MOVE);
        return archive;
    }

    /** Validate identity and every CRC without retaining audio in memory. */
    private static void validateArchive(File archive, String batchId, List<JSONObject> records)
            throws IOException {
        Set<String> recordIds = new HashSet<>();
        for (JSONObject record : records) recordIds.add(record.optString("record_id"));
        try (ZipFile zip = new ZipFile(archive)) {
            JSONObject manifest = readArchiveJson(zip, "dataset_manifest.json");
            JSONObject batch = readArchiveJson(zip, "batch.json");
            if (!"vibeplace-dataset".equals(manifest.optString("format"))
                    || !batchId.equals(manifest.optString("batch_id"))
                    || !batchId.equals(batch.optString("batch_id"))
                    || manifest.optInt("record_count", -1) != records.size()
                    || batch.optInt("completed_count", -1) != records.size()
                    || batch.optInt("target_count", -1) != records.size()) {
                throw new IOException("Archive batch identity or record count does not match committed data");
            }
            JSONArray savedIds = batch.optJSONArray("record_ids");
            Set<String> savedSet = new HashSet<>();
            if (savedIds != null) {
                for (int index = 0; index < savedIds.length(); index++) savedSet.add(savedIds.optString(index));
            }
            if (savedIds == null || savedIds.length() != recordIds.size() || !savedSet.equals(recordIds)) {
                throw new IOException("Archive record IDs do not match committed data");
            }
            JSONArray manifestRecords = manifest.optJSONArray("records");
            if (manifestRecords == null || manifestRecords.length() != records.size()) {
                throw new IOException("Archive record manifest is incomplete");
            }
            Set<String> expectedNames = new HashSet<>();
            expectedNames.add("dataset_manifest.json");
            expectedNames.add("batch.json");
            expectedNames.add("index.csv");
            Set<String> manifestedIds = new HashSet<>();
            for (int index = 0; index < manifestRecords.length(); index++) {
                JSONObject entry = manifestRecords.optJSONObject(index);
                if (entry == null) throw new IOException("Archive record entry is invalid");
                String id = entry.optString("record_id");
                RecordStore.requireSafeIdentifier(id);
                if (!recordIds.contains(id) || !manifestedIds.add(id)
                        || !(id + "/").equals(entry.optString("directory"))
                        || !(id + "/metadata.json").equals(entry.optString("metadata"))
                        || !(id + "/audio.wav").equals(entry.optString("audio"))) {
                    throw new IOException("Archive record paths do not match their IDs");
                }
                expectedNames.add(id + "/metadata.json");
                expectedNames.add(id + "/audio.wav");
                if (entry.has("accelerometer")) {
                    if (!(id + "/accelerometer.csv").equals(entry.optString("accelerometer"))) {
                        throw new IOException("Archive accelerometer path is invalid");
                    }
                    expectedNames.add(id + "/accelerometer.csv");
                }
            }
            Set<String> actualNames = new HashSet<>();
            byte[] buffer = new byte[32768];
            Enumeration<? extends ZipEntry> entries = zip.entries();
            while (entries.hasMoreElements()) {
                checkInterrupted();
                ZipEntry entry = entries.nextElement();
                if (entry.isDirectory() || !expectedNames.contains(entry.getName())
                        || !actualNames.add(entry.getName()) || entry.getSize() <= 0
                        || entry.getSize() > 64L * 1024 * 1024) {
                    throw new IOException("Archive contains an unexpected or invalid entry");
                }
                if (entry.getName().endsWith("/audio.wav") && entry.getSize() <= 44) {
                    throw new IOException("Archive audio payload is incomplete");
                }
                CRC32 crc = new CRC32();
                long bytes = 0;
                try (InputStream input = zip.getInputStream(entry)) {
                    int size;
                    while ((size = input.read(buffer)) != -1) {
                        checkInterrupted();
                        bytes += size;
                        if (bytes > entry.getSize()) throw new IOException("Archive entry length is inconsistent");
                        crc.update(buffer, 0, size);
                    }
                }
                if (bytes != entry.getSize() || crc.getValue() != entry.getCrc()) {
                    throw new IOException("Archive entry checksum failed");
                }
            }
            if (!actualNames.equals(expectedNames)) throw new IOException("Archive is missing data files");
        }
    }

    private static JSONObject readArchiveJson(ZipFile zip, String name) throws IOException {
        ZipEntry entry = zip.getEntry(name);
        if (entry == null || entry.getSize() <= 0 || entry.getSize() > MAX_STATE_BYTES) {
            throw new IOException("Missing or oversized archive metadata: " + name);
        }
        try (InputStream input = zip.getInputStream(entry);
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int size;
            while ((size = input.read(buffer)) != -1) {
                checkInterrupted();
                if (output.size() + size > MAX_STATE_BYTES) throw new IOException("Archive metadata is too large");
                output.write(buffer, 0, size);
            }
            return new JSONObject(new String(output.toByteArray(), StandardCharsets.UTF_8));
        } catch (JSONException error) {
            throw new IOException("Invalid archive metadata: " + name, error);
        }
    }

    private File stateFile(String id) throws IOException {
        RecordStore.requireSafeIdentifier(id);
        return containedChild(batches, id + ".json");
    }

    private static File containedChild(File root, String name) throws IOException {
        File file = new File(root, name);
        if (!root.getCanonicalFile().equals(file.getCanonicalFile().getParentFile())) {
            throw new IOException("Storage path leaves its app directory");
        }
        return file;
    }

    private static void ensureDirectory(File directory) throws IOException {
        if (!directory.isDirectory() && !directory.mkdirs()) throw new IOException("Cannot create app storage directory");
    }

    private static void checkInterrupted() throws InterruptedIOException {
        if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException("Batch packaging paused");
    }

    private static String formatUtc(String pattern, Date date) {
        SimpleDateFormat format = new SimpleDateFormat(pattern, Locale.US);
        format.setTimeZone(TimeZone.getTimeZone("UTC"));
        return format.format(date);
    }
}
