package com.vibeplace.collector;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;

/** Reads the WAV and sensor CSV written by CaptureEngine. The request timestamp anchors both streams. */
final class RecognitionSample {
    static float[] features(File directory, JSONObject metadata) throws IOException, JSONException {
        return features(directory, metadata, 1);
    }

    static float[] features(File directory, JSONObject metadata, int durationSeconds) throws IOException, JSONException {
        if (durationSeconds != 1 && durationSeconds != 2) throw new IllegalArgumentException("Unsupported model duration");
        JSONObject timing = metadata.getJSONObject("timing");
        double anchor = timing.optDouble("excitation_request_frame_estimate", Double.NaN);
        if (!Double.isFinite(anchor) || anchor < 0 || anchor > Integer.MAX_VALUE)
            throw new IOException("Could not align the recording with the vibration. Try again.");
        if (metadata.getJSONObject("quality").optBoolean("read_stall_warning"))
            throw new IOException("The audio recording was interrupted. Measure again.");
        double[] sound = readAudio(new File(directory, "audio.wav"), (int) Math.ceil(anchor), durationSeconds);
        long onset = timing.getLong("excitation_request_boottime_ns");
        ArrayList<Double> times = new ArrayList<>();
        ArrayList<double[]> axes = new ArrayList<>();
        try (BufferedReader input = Files.newBufferedReader(new File(directory, "accelerometer.csv").toPath(),
                StandardCharsets.UTF_8)) {
            if (!"event_boottime_ns,x_m_s2,y_m_s2,z_m_s2,accuracy".equals(input.readLine()))
                throw new IOException("Could not read the accelerometer data. Measure again.");
            String line;
            while ((line = input.readLine()) != null) {
                String[] columns = line.split(",");
                if (columns.length != 5) throw new IOException("Accelerometer data is incomplete. Try again.");
                long relativeNs = Long.parseLong(columns[0]) - onset;
                if (relativeNs < 0 || relativeNs >= durationSeconds * 1_000_000_000L) continue;
                times.add(relativeNs / 1e9);
                axes.add(new double[]{Double.parseDouble(columns[1]), Double.parseDouble(columns[2]),
                        Double.parseDouble(columns[3])});
            }
        } catch (NumberFormatException badData) {
            throw new IOException("Could not read the acceleration values. Try again.", badData);
        }
        double[] seconds = new double[times.size()];
        for (int i = 0; i < seconds.length; i++) seconds[i] = times.get(i);
        return SurfaceFeatures.extract(sound, seconds, axes.toArray(new double[0][]));
    }

    private static double[] readAudio(File file, int start, int durationSeconds) throws IOException {
        int count = SurfaceFeatures.AUDIO_RATE * durationSeconds;
        try (RandomAccessFile in = new RandomAccessFile(file, "r")) {
            byte[] header = new byte[44]; // fixed PCM header emitted by CaptureEngine.writeWavHeader
            in.readFully(header);
            ByteBuffer h = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN);
            if (!"RIFF".equals(new String(header, 0, 4, StandardCharsets.US_ASCII))
                    || !"WAVEfmt ".equals(new String(header, 8, 8, StandardCharsets.US_ASCII))
                    || h.getInt(16) != 16 || h.getShort(20) != 1 || h.getShort(22) != 1
                    || h.getInt(24) != SurfaceFeatures.AUDIO_RATE || h.getShort(34) != 16
                    || !"data".equals(new String(header, 36, 4, StandardCharsets.US_ASCII)))
                throw new IOException("The model requires 44.1 kHz mono PCM16 audio.");
            long endBytes = 2L * ((long) start + count);
            if (endBytes > Integer.toUnsignedLong(h.getInt(40)) || endBytes + 44 > in.length())
                throw new IOException("The aligned recording is shorter than " + durationSeconds + " s. Try again.");
            in.seek(44L + 2L * start);
            byte[] pcm = new byte[2 * count];
            in.readFully(pcm);
            ByteBuffer buffer = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
            double[] samples = new double[count];
            for (int i = 0; i < count; i++) samples[i] = buffer.getShort() / 32768.0;
            return samples;
        }
    }
}
