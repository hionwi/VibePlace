package com.vibeplace.collector;

import android.content.res.AssetManager;
import android.os.SystemClock;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Collections;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/** Thread-confined ONNX session for the selected surface model. */
final class SurfaceClassifier implements AutoCloseable {
    static final String[] LABELS = {"Bed", "Clothes", "Metal computer surface", "Desk", "Plastic chair", "Sofa", "Stone"};
    private final OrtEnvironment env;
    private final OrtSession session;
    private final RecognitionModel profile;
    final SurfaceMatcher matcher;

    SurfaceClassifier(AssetManager assets) throws IOException, OrtException {
        this(assets, RecognitionModel.CALIBRATED);
    }

    SurfaceClassifier(AssetManager assets, RecognitionModel profile) throws IOException, OrtException {
        this.profile = profile;
        env = OrtEnvironment.getEnvironment();
        byte[] model = readAsset(assets, profile.filename);
        String hash = sha256(model);
        if (profile.seconds == 2) verifyPackage(assets, profile, hash);
        matcher = profile == RecognitionModel.CALIBRATED ? new SurfaceMatcher(assets, hash) : null;
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            session = env.createSession(model, options);
        }
    }

    private static byte[] readAsset(AssetManager assets, String filename) throws IOException {
        try (InputStream file = assets.open(filename); ByteArrayOutputStream bytes = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[16384];
            int n;
            while ((n = file.read(buffer)) != -1) bytes.write(buffer, 0, n);
            return bytes.toByteArray();
        }
    }

    private static void verifyPackage(AssetManager assets, RecognitionModel profile, String hash) throws IOException {
        try {
            JSONObject packet = new JSONObject(new String(readAsset(assets, profile.filename + ".json"), StandardCharsets.UTF_8));
            JSONArray ids = packet.getJSONArray("classes");
            if (!profile.filename.equals(packet.getString("model")) || !hash.equals(packet.getString("sha256"))
                    || ids.length() != profile.ids.length)
                throw new IOException("The selected model and its label file do not match.");
            for (int i = 0; i < ids.length(); i++)
                if (!profile.ids[i].equals(ids.getString(i))) throw new IOException("Unexpected model label order.");
        } catch (JSONException error) {
            throw new IOException("Could not read the selected model's labels.", error);
        }
    }
    private static String sha256(byte[] model) {
        try {
            StringBuilder hex = new StringBuilder(64);
            for (byte b : MessageDigest.getInstance("SHA-256").digest(model))
                hex.append(Character.forDigit((b & 255) >>> 4, 16)).append(Character.forDigit(b & 15, 16));
            return hex.toString();
        } catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }

    static final class Prediction {
        final float[] logits;
        final double inferenceMs;
        Prediction(float[] logits, double inferenceMs) {
            this.logits = logits;
            this.inferenceMs = inferenceMs;
        }
        int best() {
            int index = 0;
            for (int i = 1; i < logits.length; i++) if (logits[i] > logits[index]) index = i;
            return index;
        }
    }

    Prediction predict(float[] features) throws OrtException, IOException {
        if (features.length != SurfaceFeatures.COUNT) throw new IOException("Unexpected model input size.");
        try (OnnxTensor input = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), new long[]{1, features.length})) {
            long start = SystemClock.elapsedRealtimeNanos();
            try (OrtSession.Result result = session.run(Collections.singletonMap("tabular", input))) {
                float[] scores = ((float[][]) result.get(0).getValue())[0];
                double elapsed = (SystemClock.elapsedRealtimeNanos() - start) / 1e6;
                if (scores.length != profile.labels.length) throw new IOException("The model output classes do not match its labels.");
                for (float value : scores) if (!Float.isFinite(value)) throw new IOException("Invalid classification scores. Try again.");
                return new Prediction(scores, elapsed);
            }
        }
    }

    @Override public void close() throws OrtException { session.close(); }
}
