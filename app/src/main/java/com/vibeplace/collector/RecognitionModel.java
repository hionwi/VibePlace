package com.vibeplace.collector;

import java.util.Arrays;

/** One model's measurement duration and output order, also used by the picker and result view. */
enum RecognitionModel {
    DAILY("Nov 27 · 3 surfaces · 2 s", "vibeplace_guided_20261127_2s_fp32.onnx", 2, "desk", "sofa", "stone"),
    SEVEN("7 surfaces · 2 s", "vibeplace_transformer_first_2s_fp32.onnx", 2, SurfaceMatcher.IDS),
    CALIBRATED("Calibrated · 1 s", "vibeplace_transformer_1s_fp32.onnx", 1, SurfaceMatcher.IDS);

    final String title;
    final String filename;
    final int seconds;
    final String[] ids;
    final String[] labels;

    RecognitionModel(String title, String filename, int seconds, String... ids) {
        this.title = title;
        this.filename = filename;
        this.seconds = seconds;
        this.ids = ids.clone();
        this.labels = new String[ids.length];
        for (int i = 0; i < ids.length; i++) {
            int index = Arrays.asList(SurfaceMatcher.IDS).indexOf(ids[i]);
            this.labels[i] = SurfaceClassifier.LABELS[index];
        }
    }

    static RecognitionModel[] available() {
        if (BuildConfig.TWO_SECOND_TEST) return new RecognitionModel[]{DAILY, SEVEN};
        if (BuildConfig.RECOGNIZER_ONLY) return new RecognitionModel[]{CALIBRATED};
        return values();
    }
}
