package com.vibeplace.collector;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Log;
import org.json.JSONArray;
import org.json.JSONException;

import java.util.ArrayList;
import java.util.List;

/** Only explicit user labels are persisted. Prediction and replay never modify this store. */
final class SurfaceCalibration {
    private static final int MAX_PER_SURFACE = 12;
    private final SharedPreferences prefs;
    SurfaceCalibration(Context context) {
        prefs = context.getSharedPreferences("surface_examples_ft64_shape42_v1", Context.MODE_PRIVATE);
    }
    private JSONArray entries(int c) throws JSONException {
        return new JSONArray(prefs.getString(SurfaceMatcher.IDS[c], "[]"));
    }
    synchronized List<SurfaceMatcher.Example> snapshot() {
        List<SurfaceMatcher.Example> all = new ArrayList<>();
        for (int c = 0; c < SurfaceMatcher.IDS.length; c++) {
            try {
                JSONArray data = entries(c);
                for (int i = 0; i < data.length(); i++)
                    all.add(new SurfaceMatcher.Example(c, SurfaceMatcher.vector(data.getJSONArray(i), SurfaceMatcher.DIM, false)));
            } catch (JSONException e) { Log.w("VibePlaceInfer", "Unreadable local surface example", e); }
        }
        return all;
    }
    synchronized int count(int c) {
        try { return entries(c).length(); } catch (JSONException e) { return 0; }
    }
    synchronized int add(int c, double[] signature) throws JSONException {
        JSONArray data = entries(c);
        while (data.length() >= MAX_PER_SURFACE) data.remove(0);
        data.put(new JSONArray(signature));
        prefs.edit().putString(SurfaceMatcher.IDS[c], data.toString()).apply();
        return data.length();
    }
    synchronized void clear(int c) { prefs.edit().remove(SurfaceMatcher.IDS[c]).apply(); }
}
