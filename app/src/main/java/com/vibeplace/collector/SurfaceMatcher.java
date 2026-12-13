package com.vibeplace.collector;

import android.content.res.AssetManager;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Tests evidence for a model result and for separately labelled on-device examples. */
final class SurfaceMatcher {
    static final int DIM = 42;
    static final String[] IDS = {"bed", "clothes", "computerIron", "desk", "plasticChair", "sofa", "stone"};
    private final double[] scale, maxDistance, minGap, localLimit;
    private final double localRatio;
    private final List<Example> originals = new ArrayList<>();

    static final class Example {
        final int label;
        final double[] values;
        Example(int label, double[] values) { this.label = label; this.values = values; }
    }

    static final class Result {
        final int label;
        final boolean local;
        final String message;
        final double[] signature;
        Result(int label, boolean local, String message, double[] signature) {
            this.label = label; this.local = local; this.message = message; this.signature = signature;
        }
    }

    SurfaceMatcher(AssetManager assets, String modelHash) throws IOException {
        try (InputStream in = assets.open("surface_support_1s.json");
             ByteArrayOutputStream bytes = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            for (int n; (n = in.read(buf)) != -1;) bytes.write(buf, 0, n);
            JSONObject bank = new JSONObject(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
            if (bank.getInt("schema") != 2 || !modelHash.equals(bank.getString("model_sha256")))
                throw new IOException("The surface references do not match this model version.");
            JSONArray labels = bank.getJSONArray("class_ids"), columns = bank.getJSONArray("columns");
            if (labels.length() != IDS.length || columns.length() != DIM) throw new IOException("Invalid reference data dimensions.");
            for (int i = 0; i < IDS.length; i++)
                if (!IDS[i].equals(labels.getString(i))) throw new IOException("Unexpected surface label order.");
            for (int i = 0; i < DIM; i++)
                if (columns.getInt(i) != sourceColumn(i)) throw new IOException("Unexpected reference feature order.");
            scale = vector(bank.getJSONArray("scale"), DIM, true);
            maxDistance = vector(bank.getJSONArray("max_distance"), IDS.length, true);
            minGap = vector(bank.getJSONArray("min_logit_gap"), IDS.length, false);
            localLimit = vector(bank.getJSONArray("local_max_distance"), IDS.length, true);
            localRatio = bank.getDouble("local_distance_ratio");
            if (!(localRatio > 0 && localRatio < 1)) throw new IOException("Invalid reference margin.");
            boolean[] present = new boolean[IDS.length];
            JSONArray centers = bank.getJSONArray("prototypes");
            for (int i = 0; i < centers.length(); i++) {
                JSONObject item = centers.getJSONObject(i);
                int c = item.getInt("class_index");
                if (c < 0 || c >= IDS.length) throw new IOException("Invalid reference class.");
                originals.add(new Example(c, vector(item.getJSONArray("values"), DIM, false)));
                present[c] = true;
            }
            for (boolean found : present) if (!found) throw new IOException("Surface reference data is missing.");
        } catch (org.json.JSONException e) {
            throw new IOException("Invalid surface reference data.", e);
        }
    }

    static double[] vector(JSONArray a, int length, boolean positive) throws org.json.JSONException {
        if (a.length() != length) throw new org.json.JSONException("Unexpected feature count");
        double[] result = new double[length];
        for (int i = 0; i < length; i++) {
            result[i] = a.getDouble(i);
            if (!Double.isFinite(result[i]) || (positive && result[i] <= 0))
                throw new org.json.JSONException("Invalid feature value");
        }
        return result;
    }

    private static int sourceColumn(int i) { return i < 32 ? i : (i < 38 ? i + 40 : i + 46); }

    private double[] signature(float[] raw) {
        double[] s = new double[DIM];
        for (int i = 0; i < DIM; i++) s[i] = raw[sourceColumn(i)];
        double mean = 0;
        for (int i = 0; i < 32; i++) mean += s[i] / 32;
        for (int i = 0; i < 32; i++) s[i] -= mean;
        return s;
    }

    private double distance(double[] x, double[] y) {
        double audio = 0, motion = 0;
        for (int i = 0; i < DIM; i++) {
            double difference = Math.abs(x[i] - y[i]) / scale[i];
            if (i < 32) audio += difference; else motion += difference;
        }
        return .5 * (audio / 32 + motion / (DIM - 32));
    }

    private static double[] emptyDistances() {
        double[] d = new double[IDS.length];
        Arrays.fill(d, Double.POSITIVE_INFINITY);
        return d;
    }

    Result classify(float[] raw, SurfaceClassifier.Prediction p, List<Example> labelled) {
        double[] s = signature(raw);
        double[] base = emptyDistances(), nearest = emptyDistances(), second = emptyDistances();
        for (Example e : originals) base[e.label] = Math.min(base[e.label], distance(s, e.values));
        for (Example e : labelled) {
            double d = distance(s, e.values);
            int c = e.label;
            if (d < nearest[c]) { second[c] = nearest[c]; nearest[c] = d; }
            else if (d < second[c]) second[c] = d;
        }
        int local = 0;
        for (int c = 1; c < IDS.length; c++) if (second[c] < second[local]) local = c;
        int first = p.best(), runner = first == 0 ? 1 : 0;
        for (int c = 0; c < IDS.length; c++)
            if (c != first && p.logits[c] > p.logits[runner]) runner = c;
        if (second[local] <= localLimit[local]) {
            double competing = Double.POSITIVE_INFINITY;
            for (int c = 0; c < IDS.length; c++) if (c != local) {
                competing = Math.min(competing, Math.min(base[c], nearest[c]));
                if (second[c] <= localLimit[c] && second[local] >= localRatio * second[c])
                    return new Result(-1, false, "Two calibrated surfaces are close matches. Move the phone and measure again.", s);
            }
            if (second[local] < localRatio * competing)
                return new Result(local, true, "Matches two samples labeled on this phone.", s);
            if (local != first)
                return new Result(-1, false, "The calibration samples and the model point to different surfaces.", s);
        }
        if (base[first] > maxDistance[first])
            return new Result(-1, false, "This vibration response is outside the registered range for this surface.", s);
        if (p.logits[first] - (double)p.logits[runner] < minGap[first])
            return new Result(-1, false, "Two surfaces scored similarly. Move the phone and measure again.", s);
        return new Result(first, false, "The prediction matches the registered samples.", s);
    }
}
