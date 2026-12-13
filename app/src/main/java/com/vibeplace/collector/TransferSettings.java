package com.vibeplace.collector;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.Arrays;

/** Persistable transfer configuration. Passwords are kept only in this process. */
public final class TransferSettings {
    public String host = "";
    public int port = 22;
    public String user = "";
    public String remoteDirectory = "vibeplace-data";
    public String trustedHostKeySha256 = "";
    public char[] sshPassword = new char[0];

    /** This is the only representation intended for preferences or batch metadata. */
    public JSONObject toJson() {
        JSONObject object = new JSONObject();
        try {
            object.put("host", host);
            object.put("port", port);
            object.put("user", user);
            object.put("remote_directory", remoteDirectory);
            object.put("trusted_host_key_sha256", trustedHostKeySha256);
        } catch (JSONException impossible) {
            throw new IllegalStateException("Cannot serialize transfer configuration", impossible);
        }
        return object;
    }

    public static TransferSettings fromJson(JSONObject object) {
        TransferSettings settings = new TransferSettings();
        if (object == null) return settings;
        settings.host = object.optString("host", settings.host);
        settings.port = object.optInt("port", settings.port);
        settings.user = object.optString("user", settings.user);
        settings.remoteDirectory = object.optString("remote_directory", settings.remoteDirectory);
        settings.trustedHostKeySha256 = object.optString("trusted_host_key_sha256", "");
        return settings;
    }

    /** The caller owns this copy and must clear it when the operation is finished. */
    public TransferSettings copy() {
        TransferSettings copy = fromJson(toJson());
        copy.sshPassword = sshPassword == null ? new char[0] : sshPassword.clone();
        return copy;
    }

    public void clearSecrets() {
        if (sshPassword != null) Arrays.fill(sshPassword, '\0');
        sshPassword = new char[0];
    }
}
