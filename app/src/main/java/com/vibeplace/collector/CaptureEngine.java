package com.vibeplace.collector;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.media.AudioAttributes;
import android.media.AudioDeviceInfo;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.AudioRecordingConfiguration;
import android.media.AudioTimestamp;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.AudioEffect;
import android.media.audiofx.AutomaticGainControl;
import android.media.audiofx.NoiseSuppressor;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.os.PowerManager;
import android.os.Process;
import android.os.SystemClock;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.os.VibratorManager;
import android.provider.Settings;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.RandomAccessFile;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;

/** Bounded raw-data capture hosted by an Activity or foreground service. Callbacks use the main thread. */
public final class CaptureEngine {
    public static final int PRE_ROLL_MS = 250;
    public static final int POST_ROLL_MS = 200;

    public static class Config {
        public File directory;
        public int durationMs = 3000;
        public boolean vibration = true;
        public boolean requireAccelerometer = false;
        public boolean requireFaceUp = false;
        public JSONObject context = new JSONObject();
    }

    public interface Listener {
        void onProgress(int elapsedMs, int totalMs, double rms, double peak);
        void onComplete(JSONObject metadata);
        void onError(String message);
    }

    private final Context context;
    private final Handler main = new Handler(Looper.getMainLooper());
    private Job active;

    private static final class Job {
        final File directory;
        final int durationMs;
        final boolean vibration;
        final boolean requireAccelerometer;
        final boolean requireFaceUp;
        final JSONObject context;
        final Listener listener;
        volatile boolean cancelled;
        volatile Vibrator vibrator;

        Job(Config config, Listener listener) throws Exception {
            directory = config.directory;
            durationMs = config.durationMs;
            vibration = config.vibration;
            requireAccelerometer = config.requireAccelerometer;
            context = config.context == null ? new JSONObject() : new JSONObject(config.context.toString());
            requireFaceUp = config.requireFaceUp || PlacementProtocol.matches(context);
            this.listener = listener;
        }
    }

    public CaptureEngine(Context context) {
        this.context = context.getApplicationContext();
    }

    public synchronized boolean isRunning() {
        return active != null;
    }

    public synchronized void start(Config config, Listener listener) {
        if (listener == null) throw new IllegalArgumentException("listener is required");
        if (active != null) {
            main.post(() -> listener.onError("A recording is in progress. Wait for it to finish."));
            return;
        }
        try {
            if (config == null || config.directory == null || !config.directory.isDirectory()) {
                throw new IOException("The recording directory is unavailable.");
            }
            if (config.durationMs < 500 || config.durationMs > 10000) {
                throw new IOException("Choose a recording duration between 0.5 and 10 seconds.");
            }
            Job job = new Job(config, listener);
            active = job;
            new Thread(() -> run(job), "VibePlace-audio").start();
        } catch (Exception error) {
            main.post(() -> listener.onError(message(error)));
        }
    }

    /** Idempotent; a cancelled/incomplete run always reports onError, never onComplete. */
    public synchronized void cancel() {
        if (active == null) return;
        active.cancelled = true;
        Vibrator vibrator = active.vibrator;
        if (vibrator != null) {
            try { vibrator.cancel(); } catch (RuntimeException ignored) { }
        }
    }

    private void run(Job job) {
        AudioRecord recorder = null;
        RandomAccessFile wav = null;
        AccelerometerLog sensors = null;
        List<AudioEffect> effects = new ArrayList<>();
        JSONObject result = null;
        String failure = null;
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO);
            checkCancelled(job);
            if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                throw new SecurityException("Allow microphone access before starting a recording.");
            }
            AudioManager manager = (AudioManager) context.getSystemService(Context.AUDIO_SERVICE);
            if (manager == null) throw new IOException("Audio services are unavailable on this device.");
            JSONObject vibrationPolicyAtStart = vibrationPolicy(manager);
            if (job.vibration) requireHapticsEnabled(vibrationPolicyAtStart);
            JSONArray vibrationPolicyObservations = new JSONArray().put(vibrationPolicyAtStart);
            JSONObject lastVibrationPolicy = vibrationPolicyAtStart;
            AudioDeviceInfo builtin = null;
            for (AudioDeviceInfo device : manager.getDevices(AudioManager.GET_DEVICES_INPUTS)) {
                if (device.getType() == AudioDeviceInfo.TYPE_BUILTIN_MIC) { builtin = device; break; }
            }
            if (builtin == null) throw new IOException("Built-in microphone unavailable. Check the device audio settings.");
            boolean unprocessedSupported = "true".equalsIgnoreCase(
                    manager.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED));
            JSONArray attempts = new JSONArray();
            int[] sources = unprocessedSupported
                    ? new int[] {MediaRecorder.AudioSource.UNPROCESSED, MediaRecorder.AudioSource.VOICE_RECOGNITION}
                    : new int[] {MediaRecorder.AudioSource.VOICE_RECOGNITION};
            for (int source : sources) {
                for (int rate : new int[] {44100, 48000}) {
                    JSONObject attempt = new JSONObject().put("source", sourceName(source)).put("sample_rate_hz", rate);
                    attempts.put(attempt);
                    AudioRecord candidate = null;
                    try {
                        int minBytes = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO,
                                AudioFormat.ENCODING_PCM_16BIT);
                        if (minBytes <= 0) throw new IOException("getMinBufferSize=" + minBytes);
                        candidate = new AudioRecord.Builder().setAudioSource(source)
                                .setAudioFormat(new AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                                        .setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_IN_MONO).build())
                                .setBufferSizeInBytes(Math.max(minBytes * 2, rate / 5 * 2)).build();
                        if (candidate.getState() != AudioRecord.STATE_INITIALIZED) {
                            throw new IOException("Audio recorder failed to initialize");
                        }
                        if (!candidate.setPreferredDevice(builtin)) throw new IOException("Could not select the built-in microphone");
                        recorder = candidate;
                        candidate = null;
                        attempt.put("initialized", true);
                        break;
                    } catch (SecurityException error) {
                        throw error;
                    } catch (Exception error) {
                        attempt.put("initialized", false).put("reason", message(error));
                    } finally {
                        if (candidate != null) candidate.release();
                    }
                }
                if (recorder != null) break;
            }
            if (recorder == null) throw new IOException("Could not start the built-in microphone. Close other recording apps and try again.");
            JSONArray effectsMetadata = disableEffects(recorder.getAudioSessionId(), effects);
            int rate = recorder.getSampleRate();
            int bufferFrames = recorder.getBufferSizeInFrames();
            Vibrator vibrator;
            if (Build.VERSION.SDK_INT >= 31) {
                VibratorManager vm = (VibratorManager) context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE);
                vibrator = vm == null ? null : vm.getDefaultVibrator();
            } else {
                vibrator = (Vibrator) context.getSystemService(Context.VIBRATOR_SERVICE);
            }
            job.vibrator = vibrator;
            if (job.vibration && (vibrator == null || !vibrator.hasVibrator())) {
                throw new IOException("This device has no vibrator. Passive audio recording is available.");
            }
            File wavFile = new File(job.directory, "audio.wav");
            if (wavFile.exists()) throw new IOException("This folder already contains a recording. Create a new record.");
            wav = new RandomAccessFile(wavFile, "rw");
            writeWavHeader(wav, rate, 0);
            sensors = new AccelerometerLog(context, new File(job.directory, "accelerometer.csv"));
            sensors.start();
            checkCancelled(job);

            long captureStartWallMs = System.currentTimeMillis();
            long startCallNs = SystemClock.elapsedRealtimeNanos();
            recorder.startRecording();
            long startReturnNs = SystemClock.elapsedRealtimeNanos();
            if (recorder.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                throw new IOException("The microphone did not start. Check recording permission.");
            }
            long hardDeadlineNs = startReturnNs + (job.durationMs + 6000L) * 1_000_000L;
            short[] samples = new short[Math.max(256, rate / 100)];
            byte[] bytes = new byte[samples.length * 2];
            long frames = 0, clipped = 0, nonzero = 0, reads = 0, emptyReads = 0;
            double squares = 0, peak = 0;
            long firstReadNs = 0, lastReadNs = 0, firstNonzeroFrame = -1;
            long requestNs = 0, requestReturnNs = 0, requestReadFrames = 0, cancelCallNs = 0;
            long excitationEndNs = 0, recordStopCallNs, recordStopReturnNs;
            long targetEndFrames = Long.MAX_VALUE;
            long nextProgressNs = 0, nextTimestampNs = 0, nextHealthCheckNs = 0;
            double requestFrameEstimate = Double.NaN;
            JSONObject firstTimestamp = null, lastTimestamp = null;
            JSONArray timestamps = new JSONArray();
            JSONArray routeSnapshots = new JSONArray();
            AudioTimestamp timestamp = new AudioTimestamp();
            int timestampFailures = 0;
            int lastRouteId = -1;
            boolean routeConfirmed = false;
            long maxReadGapNs = 0;
            while (true) {
                checkCancelled(job);
                long nowNs = SystemClock.elapsedRealtimeNanos();
                if (nowNs > hardDeadlineNs) throw new IOException("Recording timed out while waiting for audio. Try again.");
                if (nowNs >= nextHealthCheckNs) {
                    JSONObject policy = vibrationPolicy(manager);
                    if (job.vibration) requireHapticsEnabled(policy);
                    if (!sameVibrationPolicy(lastVibrationPolicy, policy)) vibrationPolicyObservations.put(policy);
                    lastVibrationPolicy = policy;
                    AudioDeviceInfo routed = recorder.getRoutedDevice();
                    if (routed != null) {
                        if (routed.getType() != AudioDeviceInfo.TYPE_BUILTIN_MIC) {
                            throw new IOException("Audio switched to an external microphone. Repeat the recording.");
                        }
                        routeConfirmed = true;
                        if (lastRouteId != routed.getId()) {
                            if (lastRouteId != -1) throw new IOException("The active built-in microphone changed. Repeat the recording.");
                            lastRouteId = routed.getId();
                            routeSnapshots.put(deviceJson(routed).put("observed_boottime_ns", nowNs));
                        }
                    }
                    if (manager.isMicrophoneMute()) throw new IOException("Android muted the microphone. Repeat the recording.");
                    if (Build.VERSION.SDK_INT >= 29) {
                        AudioRecordingConfiguration current = recorder.getActiveRecordingConfiguration();
                        if (current != null && current.isClientSilenced()) {
                            throw new IOException("Android is blocking audio. Check the microphone privacy setting or close other recording apps.");
                        }
                    }
                    nextHealthCheckNs = nowNs + 100_000_000L;
                }
                if (nowNs >= nextTimestampNs) {
                    if (recorder.getTimestamp(timestamp, AudioTimestamp.TIMEBASE_BOOTTIME) == AudioRecord.SUCCESS) {
                        JSONObject item = new JSONObject().put("frame_position", timestamp.framePosition)
                                .put("boottime_ns", timestamp.nanoTime).put("observed_boottime_ns", nowNs)
                                .put("frames_already_read", frames);
                        if (firstTimestamp == null) firstTimestamp = item;
                        lastTimestamp = item;
                        timestamps.put(item);
                    } else { timestampFailures++; }
                    nextTimestampNs = nowNs + 100_000_000L;
                }
                int count = recorder.read(samples, 0, samples.length, AudioRecord.READ_NON_BLOCKING);
                nowNs = SystemClock.elapsedRealtimeNanos();
                if (count < 0) throw new IOException("Audio read failed (" + audioError(count) + "). Repeat the recording.");
                double blockSquares = 0, blockPeak = 0;
                if (count > 0) {
                    if (firstReadNs == 0) firstReadNs = nowNs;
                    if (lastReadNs != 0) maxReadGapNs = Math.max(maxReadGapNs, nowNs - lastReadNs);
                    lastReadNs = nowNs;
                    reads++;
                    for (int i = 0; i < count; i++) {
                        int value = samples[i];
                        if (value != 0) {
                            nonzero++;
                            if (firstNonzeroFrame == -1) firstNonzeroFrame = frames + i;
                        }
                        if (value <= -32768 || value >= 32767) clipped++;
                        double normalized = value / 32768.0;
                        blockSquares += normalized * normalized;
                        blockPeak = Math.max(blockPeak, Math.abs(normalized));
                        bytes[i * 2] = (byte) value;
                        bytes[i * 2 + 1] = (byte) (value >> 8);
                    }
                    wav.write(bytes, 0, count * 2);
                    frames += count;
                    squares += blockSquares;
                    peak = Math.max(peak, blockPeak);
                } else { emptyReads++; }

                if (requestNs == 0 && frames >= rate * PRE_ROLL_MS / 1000L
                        && nowNs >= startReturnNs + PRE_ROLL_MS * 1_000_000L) {
                    if (!routeConfirmed) throw new IOException("Could not verify the built-in microphone. Repeat the recording.");
                    if (job.requireFaceUp && !sensors.faceUp(nowNs - 200_000_000L, nowNs, true)) {
                        if (nowNs - startReturnNs > 1_000_000_000L)
                            throw new IOException("Place the phone screen up with its back on the surface. Let it settle and try again.");
                        SystemClock.sleep(3);
                        continue;
                    }
                    // This is a software request marker, not a measured physical motor onset.
                    synchronized (CaptureEngine.this) {
                        checkCancelled(job);
                        requestReadFrames = frames;
                        requestNs = SystemClock.elapsedRealtimeNanos();
                        if (job.vibration) {
                            vibrator.vibrate(VibrationEffect.createOneShot(job.durationMs, VibrationEffect.DEFAULT_AMPLITUDE),
                                    new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build());
                        }
                        requestReturnNs = SystemClock.elapsedRealtimeNanos();
                    }
                    excitationEndNs = requestReturnNs + job.durationMs * 1_000_000L;
                    if (lastTimestamp != null) {
                        requestFrameEstimate = lastTimestamp.getLong("frame_position")
                                + (requestNs - lastTimestamp.getLong("boottime_ns")) * rate / 1_000_000_000.0;
                        // Refuse impossible timestamps rather than publishing a misleading alignment.
                        if (requestFrameEstimate < 0 || requestFrameEstimate > frames + rate * 2L) {
                            requestFrameEstimate = Double.NaN;
                        }
                    }
                    double frameStart = Double.isNaN(requestFrameEstimate)
                            ? frames + bufferFrames : Math.max(frames, requestFrameEstimate);
                    targetEndFrames = (long) Math.ceil(frameStart + rate * (job.durationMs + POST_ROLL_MS) / 1000.0);
                }
                if (requestNs != 0 && cancelCallNs == 0 && nowNs >= excitationEndNs) {
                    cancelCallNs = SystemClock.elapsedRealtimeNanos();
                    // One-shot should end itself; cancel is an additional software stop request.
                    if (job.vibration) vibrator.cancel();
                }
                if (count > 0 && nowNs >= nextProgressNs) {
                    int totalMs = PRE_ROLL_MS + job.durationMs + POST_ROLL_MS;
                    int elapsedMs = requestNs == 0 ? Math.min(PRE_ROLL_MS, (int) (frames * 1000L / rate))
                            : Math.min(totalMs, PRE_ROLL_MS + (int) ((nowNs - requestNs) / 1_000_000L));
                    postProgress(job, elapsedMs, totalMs, Math.sqrt(blockSquares / count), blockPeak);
                    nextProgressNs = nowNs + 80_000_000L;
                }
                if (requestNs != 0 && frames >= targetEndFrames
                        && nowNs >= excitationEndNs + POST_ROLL_MS * 1_000_000L) break;
                if (count == 0) SystemClock.sleep(3);
            }
            checkCancelled(job);
            JSONObject vibrationPolicyAtEnd = vibrationPolicy(manager);
            if (job.vibration) requireHapticsEnabled(vibrationPolicyAtEnd);
            if (!sameVibrationPolicy(lastVibrationPolicy, vibrationPolicyAtEnd)) {
                vibrationPolicyObservations.put(vibrationPolicyAtEnd);
            }
            JSONObject finalActiveConfiguration = recordingConfiguration(recorder);
            recordStopCallNs = SystemClock.elapsedRealtimeNanos();
            recorder.stop();
            recordStopReturnNs = SystemClock.elapsedRealtimeNanos();
            if (nonzero == 0 || frames == 0) throw new IOException("No usable audio. Check microphone access and the microphone privacy setting.");
            writeWavHeader(wav, rate, frames * 2L);
            wav.getFD().sync();
            wav.close();
            wav = null;
            if (job.requireFaceUp) {
                for (long start = requestNs; start + 250_000_000L <= excitationEndNs; start += 250_000_000L)
                    if (!sensors.faceUp(start, start + 250_000_000L, false))
                        throw new IOException("Orientation changed or sensor readings were incomplete. Set the phone down face up and try again.");
            }
            JSONObject sensorMetadata = sensors.finish();
            if (job.requireFaceUp) sensorMetadata.put("face_up_verified", true);
            sensors = null;
            if (job.requireAccelerometer && (!sensorMetadata.optBoolean("registered")
                    || sensorMetadata.optInt("event_count") < 2 || !sensorMetadata.has("file"))) {
                throw new IOException("Accelerometer data is missing. Check the sensor and repeat this placement.");
            }
            checkCancelled(job);

            JSONObject audio = new JSONObject().put("file", "audio.wav").put("encoding", "PCM_16BIT_LE")
                    .put("channels", 1).put("sample_rate_hz", rate).put("frames", frames)
                    .put("duration_ms", frames * 1000.0 / rate).put("pcm_bytes", frames * 2L)
                    .put("buffer_frames", bufferFrames).put("read_mode", "READ_NON_BLOCKING")
                    .put("read_calls_with_data", reads).put("empty_read_calls", emptyReads)
                    .put("source", sourceName(recorder.getAudioSource())).put("source_id", recorder.getAudioSource())
                    .put("unprocessed_supported_property", unprocessedSupported).put("initialization_attempts", attempts)
                    .put("requested_input_device", deviceJson(builtin)).put("routed_inputs", routeSnapshots)
                    .put("active_recording_configuration", finalActiveConfiguration).put("effect_disable_requests", effectsMetadata)
                    .put("audio_timestamps", timestamps).put("audio_timestamp_clock", "CLOCK_BOOTTIME")
                    .put("audio_timestamp_failed_polls", timestampFailures)
                    .put("audio_timestamp_note", "Android frame delivery timestamp at earliest available pipeline point; hardware latency may remain.");
            JSONObject timing = new JSONObject().put("clock", "SystemClock.elapsedRealtimeNanos / CLOCK_BOOTTIME")
                    .put("capture_start_wall_time_ms", captureStartWallMs)
                    .put("audio_start_call_boottime_ns", startCallNs).put("audio_start_return_boottime_ns", startReturnNs)
                    .put("first_audio_read_boottime_ns", firstReadNs).put("last_audio_read_boottime_ns", lastReadNs)
                    .put("audio_start_call_duration_ms", (startReturnNs - startCallNs) / 1_000_000.0)
                    .put("first_read_after_start_return_ms", (firstReadNs - startReturnNs) / 1_000_000.0)
                    .put("pre_roll_requested_ms", PRE_ROLL_MS).put("post_roll_requested_ms", POST_ROLL_MS)
                    .put("excitation_request_boottime_ns", requestNs).put("excitation_request_return_boottime_ns", requestReturnNs)
                    .put("excitation_request_frames_already_read", requestReadFrames)
                    .put("excitation_request_frame_estimate", Double.isNaN(requestFrameEstimate) ? JSONObject.NULL : requestFrameEstimate)
                    .put("frame_estimate_method", Double.isNaN(requestFrameEstimate)
                            ? "unavailable; frames_already_read is only a software read boundary"
                            : "extrapolated from most recent AudioTimestamp to software request; not physical motor onset")
                    .put("excitation_nominal_end_boottime_ns", excitationEndNs)
                    .put("excitation_cancel_call_boottime_ns", job.vibration ? cancelCallNs : JSONObject.NULL)
                    .put("audio_stop_call_boottime_ns", recordStopCallNs).put("audio_stop_return_boottime_ns", recordStopReturnNs)
                    .put("capture_wall_duration_ms", (recordStopReturnNs - startCallNs) / 1_000_000.0)
                    .put("maximum_read_gap_ms", maxReadGapNs / 1_000_000.0)
                    .put("capture_target_minimum_frames", targetEndFrames)
                    .put("first_audio_timestamp", firstTimestamp == null ? JSONObject.NULL : firstTimestamp)
                    .put("last_audio_timestamp", lastTimestamp == null ? JSONObject.NULL : lastTimestamp);
            JSONObject vibration = new JSONObject().put("requested", job.vibration)
                    .put("requested_duration_ms", job.durationMs).put("effect", job.vibration ? "one_shot" : "passive_control")
                    .put("amplitude", "DEFAULT_AMPLITUDE").put("has_vibrator", vibrator != null && vibrator.hasVibrator())
                    .put("has_amplitude_control", vibrator != null && vibrator.hasAmplitudeControl())
                    .put("audio_usage", "USAGE_ASSISTANCE_SONIFICATION")
                    .put("policy_at_start", vibrationPolicyAtStart).put("policy_at_end", vibrationPolicyAtEnd)
                    .put("policy_observations", vibrationPolicyObservations).put("policy_poll_interval_ms", 100)
                    .put("haptic_setting_check", "Reject active capture when readable haptic_feedback_enabled or AOSP/vendor haptic_feedback_intensity equals zero; absent/unreadable settings remain unknown. Passive capture is allowed.")
                    .put("physical_onset_measured", false).put("physical_duration_measured", false)
                    .put("note", "Request/return/cancel timestamps describe software calls. Device policy may suppress or alter vibration; inspect audio/accelerometer and confirm on device.");
            JSONObject quality = new JSONObject().put("rms_normalized", Math.sqrt(squares / frames))
                    .put("peak_normalized", peak).put("clipped_samples", clipped).put("clipped_fraction", clipped / (double) frames)
                    .put("nonzero_samples", nonzero).put("first_nonzero_frame", firstNonzeroFrame)
                    .put("low_level_warning", Math.sqrt(squares / frames) < 0.0001)
                    .put("clipping_warning", clipped > 0).put("route_confirmed_builtin", routeConfirmed)
                    .put("read_stall_warning", maxReadGapNs > bufferFrames * 1_000_000_000L / rate)
                    .put("read_stall_note", "A read gap exceeding the AudioRecord buffer duration can indicate lost audio; no hardware overrun counter is available here.")
                    .put("capture_silencing_detected", false)
                    .put("silencing_check", Build.VERSION.SDK_INT >= 29 ? "system mute + active config polled every 100 ms + nonzero samples" : "system mute + nonzero samples")
                    .put("physical_excitation_verified", false);
            result = new JSONObject().put("schema_version", 1).put("status", "complete").put("context", job.context)
                    .put("device", new JSONObject().put("manufacturer", Build.MANUFACTURER).put("brand", Build.BRAND)
                            .put("model", Build.MODEL).put("device", Build.DEVICE).put("android_release", Build.VERSION.RELEASE)
                            .put("sdk_int", Build.VERSION.SDK_INT).put("build_fingerprint", Build.FINGERPRINT))
                    .put("audio", audio).put("timing", timing).put("vibration", vibration).put("quality", quality)
                    .put("accelerometer", sensorMetadata);
            for (Iterator<String> it = job.context.keys(); it.hasNext();) {
                String key = it.next();
                if (!result.has(key)) result.put(key, job.context.get(key));
            }
        } catch (SecurityException error) {
            failure = job.cancelled ? "Recording canceled." : "Allow recording in the app's microphone permissions and try again.";
        } catch (Exception error) {
            failure = job.cancelled ? "Recording canceled." : message(error);
        } finally {
            Vibrator vibrator = job.vibrator;
            if (vibrator != null && job.vibration) {
                try { vibrator.cancel(); } catch (RuntimeException ignored) { }
            }
            job.vibrator = null;
            if (recorder != null) {
                try { if (recorder.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) recorder.stop(); }
                catch (RuntimeException ignored) { }
            }
            for (AudioEffect effect : effects) { try { effect.release(); } catch (RuntimeException ignored) { } }
            if (recorder != null) { try { recorder.release(); } catch (RuntimeException ignored) { } }
            if (wav != null) { try { wav.close(); } catch (IOException ignored) { } }
            if (sensors != null) sensors.abort();
        }
        final JSONObject metadata = result;
        final String error = failure;
        main.post(() -> {
            synchronized (CaptureEngine.this) {
                if (active != job) return;
                active = null;
            }
            if (job.cancelled) job.listener.onError("Recording canceled.");
            else if (error != null || metadata == null) job.listener.onError(error == null ? "Recording failed." : error);
            else job.listener.onComplete(metadata);
        });
    }

    private void postProgress(Job job, int elapsed, int total, double rms, double peak) {
        main.post(() -> {
            synchronized (CaptureEngine.this) {
                if (active != job || job.cancelled) return;
            }
            job.listener.onProgress(elapsed, total, rms, peak);
        });
    }

    private static void checkCancelled(Job job) throws IOException {
        if (job.cancelled) throw new IOException("Recording canceled.");
    }

    private static String message(Exception error) {
        String value = error.getMessage();
        return value == null || value.trim().isEmpty() ? error.getClass().getSimpleName() : value;
    }

    private static String sourceName(int value) {
        if (value == MediaRecorder.AudioSource.UNPROCESSED) return "UNPROCESSED";
        if (value == MediaRecorder.AudioSource.VOICE_RECOGNITION) return "VOICE_RECOGNITION";
        if (value == MediaRecorder.AudioSource.MIC) return "MIC";
        return "SOURCE_" + value;
    }

    private static String audioError(int value) {
        if (value == AudioRecord.ERROR_DEAD_OBJECT) return "ERROR_DEAD_OBJECT";
        if (value == AudioRecord.ERROR_BAD_VALUE) return "ERROR_BAD_VALUE";
        if (value == AudioRecord.ERROR_INVALID_OPERATION) return "ERROR_INVALID_OPERATION";
        return "ERROR " + value;
    }

    private JSONObject vibrationPolicy(AudioManager manager) throws Exception {
        Integer enabled = systemSetting(Settings.System.HAPTIC_FEEDBACK_ENABLED);
        // This key is used by AOSP/Pixel but is not a public SDK setting constant.
        // Treat absent or inaccessible vendor settings as unknown, never as disabled.
        Integer intensity = systemSetting("haptic_feedback_intensity");
        PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
        return new JSONObject().put("observed_boottime_ns", SystemClock.elapsedRealtimeNanos())
                .put("haptic_feedback_enabled", enabled == null ? JSONObject.NULL : enabled)
                .put("haptic_feedback_intensity", intensity == null ? JSONObject.NULL : intensity)
                .put("ringer_mode", manager.getRingerMode())
                .put("power_save_mode", power == null ? JSONObject.NULL : power.isPowerSaveMode());
    }

    private Integer systemSetting(String key) {
        try {
            return Settings.System.getInt(context.getContentResolver(), key);
        } catch (Settings.SettingNotFoundException | SecurityException ignored) {
            return null;
        }
    }

    private static void requireHapticsEnabled(JSONObject policy) throws IOException {
        if (policy.optInt("haptic_feedback_enabled", -1) == 0
                || policy.optInt("haptic_feedback_intensity", -1) == 0) {
            throw new IOException("To record vibrations, open Sound & vibration > Vibration & haptics and turn up Touch feedback. Passive audio recording is still available.");
        }
    }

    private static boolean sameVibrationPolicy(JSONObject left, JSONObject right) {
        for (String key : new String[] {"haptic_feedback_enabled", "haptic_feedback_intensity", "ringer_mode", "power_save_mode"}) {
            if (!String.valueOf(left.opt(key)).equals(String.valueOf(right.opt(key)))) return false;
        }
        return true;
    }

    private static JSONObject deviceJson(AudioDeviceInfo device) throws Exception {
        return new JSONObject().put("id", device.getId()).put("type", device.getType())
                .put("product_name", String.valueOf(device.getProductName()))
                .put("address", Build.VERSION.SDK_INT >= 28 ? device.getAddress() : JSONObject.NULL);
    }

    private static JSONObject recordingConfiguration(AudioRecord recorder) throws Exception {
        JSONObject data = new JSONObject().put("available", false);
        if (Build.VERSION.SDK_INT >= 29) {
            AudioRecordingConfiguration c = recorder.getActiveRecordingConfiguration();
            if (c != null) {
                data.put("available", true).put("client_source", sourceName(c.getClientAudioSource()))
                        .put("capture_path_source", sourceName(c.getAudioSource()))
                        .put("client_sample_rate_hz", c.getClientFormat().getSampleRate())
                        .put("device_sample_rate_hz", c.getFormat().getSampleRate())
                        .put("device_channel_count", c.getFormat().getChannelCount())
                        .put("client_silenced", c.isClientSilenced());
                if (c.isClientSilenced()) throw new IOException("Android blocked microphone access during capture. Repeat the recording.");
            }
        }
        return data;
    }

    private static JSONArray disableEffects(int session, List<AudioEffect> created) throws Exception {
        JSONArray metadata = new JSONArray();
        for (String name : new String[] {"AGC", "NS", "AEC"}) {
            JSONObject item = new JSONObject().put("effect", name);
            metadata.put(item);
            try {
                boolean available = name.equals("AGC") ? AutomaticGainControl.isAvailable()
                        : name.equals("NS") ? NoiseSuppressor.isAvailable() : AcousticEchoCanceler.isAvailable();
                item.put("available", available);
                if (!available) continue;
                AudioEffect effect = name.equals("AGC") ? AutomaticGainControl.create(session)
                        : name.equals("NS") ? NoiseSuppressor.create(session) : AcousticEchoCanceler.create(session);
                if (effect == null) { item.put("created", false); continue; }
                created.add(effect);
                int status = effect.setEnabled(false);
                item.put("created", true).put("disable_status", status).put("enabled_after_request", effect.getEnabled());
            } catch (RuntimeException error) { item.put("error", message(error)); }
        }
        return metadata;
    }

    private static void writeWavHeader(RandomAccessFile file, int rate, long dataBytes) throws IOException {
        file.seek(0);
        file.writeBytes("RIFF"); writeLe32(file, 36 + dataBytes); file.writeBytes("WAVEfmt ");
        writeLe32(file, 16); writeLe16(file, 1); writeLe16(file, 1); writeLe32(file, rate);
        writeLe32(file, rate * 2L); writeLe16(file, 2); writeLe16(file, 16);
        file.writeBytes("data"); writeLe32(file, dataBytes);
    }

    private static void writeLe16(RandomAccessFile file, int value) throws IOException {
        file.write(value & 255); file.write((value >>> 8) & 255);
    }

    private static void writeLe32(RandomAccessFile file, long value) throws IOException {
        file.write((int) value & 255); file.write((int) (value >>> 8) & 255);
        file.write((int) (value >>> 16) & 255); file.write((int) (value >>> 24) & 255);
    }

    private static final class AccelerometerLog implements SensorEventListener {
        private static final int REQUESTED_PERIOD_US = 5000;
        private final SensorManager manager;
        private final Sensor sensor;
        private final File file;
        private HandlerThread thread;
        private static final class Event {
            final long timestamp;
            final float x, y, z;
            final int accuracy;
            Event(SensorEvent event) {
                timestamp = event.timestamp;
                x = event.values[0]; y = event.values[1]; z = event.values[2];
                accuracy = event.accuracy;
            }
        }
        private final List<Event> events = new ArrayList<>();
        private boolean accepting;
        private boolean registered;
        private int dropped;

        AccelerometerLog(Context context, File file) {
            this.file = file;
            manager = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
            sensor = manager == null ? null : manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        }

        void start() {
            if (sensor == null) return;
            thread = new HandlerThread("VibePlace-accelerometer");
            thread.start();
            synchronized (this) { accepting = true; }
            registered = manager.registerListener(this, sensor, REQUESTED_PERIOD_US,
                    new Handler(thread.getLooper()));
            if (!registered) abort();
        }

        @Override public synchronized void onSensorChanged(SensorEvent event) {
            if (!accepting) return;
            // Duration is capped at 10 s; retain at most 4,000 events regardless of driver behavior.
            if (events.size() >= 4000) { dropped++; return; }
            events.add(new Event(event));
        }

        @Override public void onAccuracyChanged(Sensor sensor, int accuracy) { }

        // Android accelerometers read positive Z on a screen-up phone at rest.
        // Average gravity during excitation; only test motion variance before the motor starts.
        synchronized boolean faceUp(long from, long to, boolean requireRest) {
            double x = 0, y = 0, z = 0, squares = 0;
            long first = 0, last = 0;
            int n = 0;
            for (Event e : events) {
                if (e.timestamp < from || e.timestamp >= to) continue;
                if (n++ == 0) first = e.timestamp;
                last = e.timestamp;
                x += e.x; y += e.y; z += e.z;
                squares += e.x * e.x + e.y * e.y + e.z * e.z;
            }
            if (n < 8 || first - from > 60_000_000L || to - last > 60_000_000L) return false;
            x /= n; y /= n; z /= n;
            double magnitudeSquared = x * x + y * y + z * z;
            double magnitude = Math.sqrt(magnitudeSquared);
            return magnitude >= 7.5 && magnitude <= 12 && z >= .85 * magnitude
                    && (!requireRest || squares / n - magnitudeSquared <= .36);
        }

        void abort() {
            synchronized (this) { accepting = false; }
            if (manager != null) manager.unregisterListener(this);
            if (thread != null) { thread.quitSafely(); thread = null; }
        }

        JSONObject finish() throws Exception {
            abort();
            JSONObject metadata = new JSONObject().put("available", sensor != null).put("registered", registered)
                    .put("clock", "SensorEvent.timestamp / CLOCK_BOOTTIME").put("requested_delay", "5000 microseconds")
                    .put("requested_period_us", REQUESTED_PERIOD_US).put("requested_rate_hz", 200)
                    .put("rate_note", "200 Hz is a request; use actual SensorEvent timestamps and observed_mean_hz for analysis.")
                    .put("includes_gravity", true).put("event_count", events.size()).put("dropped_events", dropped);
            if (sensor != null) metadata.put("name", sensor.getName()).put("vendor", sensor.getVendor())
                    .put("version", sensor.getVersion()).put("min_delay_us", sensor.getMinDelay());
            if (events.isEmpty()) return metadata;
            try (Writer writer = new OutputStreamWriter(new BufferedOutputStream(new FileOutputStream(file)), StandardCharsets.UTF_8)) {
                writer.write("event_boottime_ns,x_m_s2,y_m_s2,z_m_s2,accuracy\n");
                for (Event event : events) writer.write(String.format(Locale.US, "%d,%.8f,%.8f,%.8f,%d\n",
                        event.timestamp, event.x, event.y, event.z, event.accuracy));
            }
            metadata.put("file", "accelerometer.csv");
            metadata.put("first_event_boottime_ns", events.get(0).timestamp)
                    .put("last_event_boottime_ns", events.get(events.size() - 1).timestamp);
            if (events.size() > 1) {
                long interval = events.get(events.size() - 1).timestamp - events.get(0).timestamp;
                if (interval > 0) metadata.put("observed_mean_hz", (events.size() - 1) * 1_000_000_000.0 / interval);
                long minDelta = Long.MAX_VALUE, maxDelta = 0;
                int nonmonotonic = 0;
                for (int i = 1; i < events.size(); i++) {
                    long delta = events.get(i).timestamp - events.get(i - 1).timestamp;
                    if (delta <= 0) nonmonotonic++;
                    else { minDelta = Math.min(minDelta, delta); maxDelta = Math.max(maxDelta, delta); }
                }
                metadata.put("observed_min_interval_ns", minDelta == Long.MAX_VALUE ? JSONObject.NULL : minDelta)
                        .put("observed_max_interval_ns", maxDelta).put("nonmonotonic_event_timestamps", nonmonotonic);
            }
            return metadata;
        }
    }
}
