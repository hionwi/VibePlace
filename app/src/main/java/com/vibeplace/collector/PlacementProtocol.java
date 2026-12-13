package com.vibeplace.collector;

import org.json.JSONException;
import org.json.JSONObject;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** One operator-confirmed, screen-up placement per saved measurement. */
final class PlacementProtocol {
    static final String MODE = "guided_face_up_2s";
    static final int DURATION_MS = 2000;

    static void apply(JSONObject context) throws JSONException {
        context.put("collection_mode", MODE);
        context.put("countdown_seconds", 0);
        context.put("app_version", BuildConfig.VERSION_NAME);
        context.put("app_version_code", BuildConfig.VERSION_CODE);
        context.put("screen_orientation", "face_up");
        context.put("contact_side", "back");
        context.put("placement_protocol", "user_confirmed_reposition");
        context.put("independent_replacement", true);
        context.put("automatic_repetition", false);
        context.put("collection_local_date", localDate());
    }

    static String localDate() {
        return new SimpleDateFormat("yyyy-MM-dd", Locale.US).format(new Date());
    }

    static boolean matches(JSONObject context) {
        return context != null && MODE.equals(context.optString("collection_mode"));
    }
}
