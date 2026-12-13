package com.vibeplace.collector;

import com.jcraft.jsch.Channel;
import com.jcraft.jsch.ChannelExec;
import com.jcraft.jsch.ChannelSftp;
import com.jcraft.jsch.HostKey;
import com.jcraft.jsch.HostKeyRepository;
import com.jcraft.jsch.JSch;
import com.jcraft.jsch.JSchException;
import com.jcraft.jsch.Session;
import com.jcraft.jsch.SftpATTRS;
import com.jcraft.jsch.SftpException;
import com.jcraft.jsch.UserInfo;

import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Base64;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;
import java.util.UUID;

/** Blocking SFTP transfer; run on a worker thread. Each instance serves one operation at a time. */
public final class TransferClient {
    public interface Listener {
        void onProgress(String phase, long transferred, long total);
    }

    private static final int CONNECT_TIMEOUT_MS = 20_000;
    private static final int COMMAND_TIMEOUT_MS = 5 * 60_000;
    private static final int MAX_COMMAND_OUTPUT = 64 * 1024;
    private volatile boolean cancelled;
    private volatile Session activeSession;
    private volatile Channel activeChannel;

    // All paths and checksums are passed as individually shell-quoted argv values.
    // O_NOFOLLOW prevents accidentally verifying a symlink in a shared destination.
    private static final String VERIFY_SCRIPT =
            "import os,sys,hashlib,json,stat\n"
            + "path,expected=sys.argv[1:3]\n"
            + "fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)\n"
            + "with os.fdopen(fd,'rb') as f:\n"
            + " if not stat.S_ISREG(os.fstat(f.fileno()).st_mode): raise RuntimeError('Destination is not a regular file')\n"
            + " digest=hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None\n"
            + " if digest is None:\n"
            + "  h=hashlib.sha256()\n"
            + "  for block in iter(lambda:f.read(1048576),b''): h.update(block)\n"
            + "  digest=h.hexdigest()\n"
            + " if digest!=expected: raise RuntimeError('Remote SHA256 differs; existing data preserved')\n"
            + "print(json.dumps({'remote_path':path,'sha256':digest,'upload_verified':True,'already_present':True}))\n";

    // Creating a hard link publishes atomically without overwriting an existing final file.
    // The .part file and final file are in the same destination directory/filesystem.
    private static final String PUBLISH_SCRIPT =
            "import os,sys,hashlib,json,stat\n"
            + "part,final,expected=sys.argv[1:4]\n"
            + "def digest(path):\n"
            + " fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)\n"
            + " with os.fdopen(fd,'rb') as f:\n"
            + "  if not stat.S_ISREG(os.fstat(f.fileno()).st_mode): raise RuntimeError('Destination is not a regular file')\n"
            + "  h=hashlib.sha256()\n"
            + "  for block in iter(lambda:f.read(1048576),b''): h.update(block)\n"
            + "  os.fsync(f.fileno())\n"
            + "  return h.hexdigest()\n"
            + "if digest(part)!=expected: raise RuntimeError('Uploaded SHA256 verification failed; partial file retained')\n"
            + "existed=False\n"
            + "try: os.link(part,final,follow_symlinks=False)\n"
            + "except FileExistsError:\n"
            + " existed=True\n"
            + " if digest(final)!=expected: raise RuntimeError('Destination already exists with different data; both files retained')\n"
            + "os.unlink(part)\n"
            + "fd=os.open(os.path.dirname(final),os.O_RDONLY)\n"
            + "try: os.fsync(fd)\n"
            + "finally: os.close(fd)\n"
            + "print(json.dumps({'remote_path':final,'sha256':expected,'upload_verified':True,'already_present':existed}))\n";

    /** Obtain the presented key without providing a password or accepting the host. */
    public synchronized String inspectHost(TransferSettings settings) throws Exception {
        startOperation();
        validate(settings, false, false);
        PinnedRepository repository = new PinnedRepository("");
        try {
            Session session = newSession(settings, repository, false);
            try {
                session.connect(CONNECT_TIMEOUT_MS);
            } catch (JSchException rejectedAsExpected) {
                checkCancelled();
                if (repository.presented.isEmpty()) throw connectionError(rejectedAsExpected);
            }
            if (repository.presented.isEmpty()) throw new IOException("The server did not provide a readable SSH host fingerprint.");
            return repository.presented;
        } finally {
            disconnect();
        }
    }

    /** Read-only check: authentication, SFTP, Python 3 and available space in the home filesystem. */
    public synchronized JSONObject testConnection(TransferSettings settings) throws Exception {
        startOperation();
        validate(settings, true, true);
        try {
            Session session = connect(settings);
            ChannelSftp sftp = openSftp(session);
            String home = sftp.getHome();
            String script = "import os,sys,json,shutil\n"
                    + "home=sys.argv[1]\n"
                    + "print(json.dumps({'remote_home':home,'free_bytes':shutil.disk_usage(home).free,'python_available':True}))\n";
            JSONObject result = runPython(session, script, home);
            result.put("host", settings.host);
            result.put("port", settings.port);
            result.put("user", settings.user);
            result.put("host_key_sha256", settings.trustedHostKeySha256);
            result.put("sftp_available", true);
            return result;
        } finally {
            disconnect();
        }
    }

    /** Uploads one immutable archive, verifies SHA256 remotely, then publishes it atomically. */
    public synchronized JSONObject upload(TransferSettings settings, File zip, JSONObject batch,
                                          Listener listener) throws Exception {
        startOperation();
        validate(settings, true, true);
        if (zip == null || !zip.isFile() || zip.length() <= 0) throw new IOException("Could not find the completed batch ZIP.");
        String filename = zip.getName();
        if (!filename.matches("[A-Za-z0-9][A-Za-z0-9._-]{0,180}\\.zip")) {
            throw new IOException("Use only letters, numbers, periods, underscores and hyphens in the batch ZIP filename.");
        }
        long bytes = zip.length();
        progress(listener, "hashing", 0, bytes);
        String hash = digestLocal(zip, listener);
        checkCancelled();
        progress(listener, "connecting", 0, bytes);
        try {
            Session session = connect(settings);
            ChannelSftp sftp = openSftp(session);
            String directory = ensureDirectory(sftp, settings.remoteDirectory);
            String destination = directory + "/" + filename;
            JSONObject receipt;
            SftpATTRS existing = lstatOrNull(sftp, destination);
            if (existing != null) {
                if (!existing.isReg() || existing.isLink()) throw new IOException("Another item already uses this filename on the server. Choose a different filename.");
                progress(listener, "verifying", bytes, bytes);
                receipt = runPython(session, VERIFY_SCRIPT, destination, hash);
            } else {
                String partial = directory + "/." + filename + "." + UUID.randomUUID() + ".part";
                progress(listener, "uploading", 0, bytes);
                // A unique .part name avoids truncating another attempt or a completed dataset.
                try (InputStream input = new BufferedInputStream(new FileInputStream(zip));
                     OutputStream output = sftp.put(partial, ChannelSftp.OVERWRITE)) {
                    sftp.chmod(0600, partial);
                    byte[] buffer = new byte[128 * 1024];
                    long sent = 0;
                    int size;
                    while ((size = input.read(buffer)) != -1) {
                        checkCancelled();
                        output.write(buffer, 0, size);
                        sent += size;
                        progress(listener, "uploading", sent, bytes);
                    }
                    output.flush();
                }
                checkCancelled();
                progress(listener, "verifying", bytes, bytes);
                receipt = runPython(session, PUBLISH_SCRIPT, partial, destination, hash);
            }
            if (!receipt.optBoolean("upload_verified") || !hash.equals(receipt.optString("sha256"))) {
                throw new IOException("The server did not return a valid upload checksum. The recordings are saved on this phone.");
            }
            receipt.put("bytes", bytes);
            receipt.put("host", settings.host);
            receipt.put("port", settings.port);
            receipt.put("user", settings.user);
            receipt.put("host_key_sha256", settings.trustedHostKeySha256);
            receipt.put("completed_at_utc", utcNow());
            if (batch != null) receipt.put("batch_id", batch.optString("batch_id", batch.optString("id")));
            progress(listener, "complete", bytes, bytes);
            return receipt;
        } finally {
            disconnect();
        }
    }

    /** Interrupts blocked network I/O. Local recordings and archives are always retained. */
    public void cancel() {
        cancelled = true;
        disconnect();
    }

    private void startOperation() { cancelled = false; }

    private Session connect(TransferSettings settings) throws Exception {
        PinnedRepository repository = new PinnedRepository(settings.trustedHostKeySha256);
        Session session = newSession(settings, repository, true);
        try {
            session.connect(CONNECT_TIMEOUT_MS);
            checkCancelled();
            return session;
        } catch (JSchException error) {
            checkCancelled();
            if (!repository.presented.isEmpty()
                    && !repository.matches(repository.presented)) {
                throw new IOException("The SSH host fingerprint changed. Verify the server's identity before trusting the new fingerprint: "
                        + repository.presented);
            }
            throw connectionError(error);
        }
    }

    private Session newSession(TransferSettings settings, PinnedRepository repository,
                               boolean authenticate) throws Exception {
        checkCancelled();
        JSch jsch = new JSch();
        jsch.setHostKeyRepository(repository);
        Session session = jsch.getSession(settings.user, settings.host, settings.port);
        activeSession = session;
        session.setConfig("StrictHostKeyChecking", "yes");
        session.setConfig("PreferredAuthentications", "password,keyboard-interactive");
        session.setConfig("NumberOfPasswordPrompts", "1");
        session.setConfig("MaxAuthTries", "2");
        session.setServerAliveInterval(15_000);
        session.setServerAliveCountMax(3);
        session.setTimeout(45_000);
        if (authenticate) {
            ByteBuffer encoded = StandardCharsets.UTF_8.encode(CharBuffer.wrap(settings.sshPassword));
            byte[] password = new byte[encoded.remaining()];
            encoded.get(password);
            try { session.setPassword(password); }
            finally {
                Arrays.fill(password, (byte) 0);
                if (encoded.hasArray()) Arrays.fill(encoded.array(), (byte) 0);
            }
        }
        checkCancelled();
        return session;
    }

    private ChannelSftp openSftp(Session session) throws Exception {
        checkCancelled();
        ChannelSftp sftp = (ChannelSftp) session.openChannel("sftp");
        activeChannel = sftp;
        sftp.connect(CONNECT_TIMEOUT_MS);
        checkCancelled();
        return sftp;
    }

    private String ensureDirectory(ChannelSftp sftp, String directory) throws Exception {
        sftp.cd(directory.startsWith("/") ? "/" : sftp.getHome());
        for (String component : directory.split("/")) {
            if (component.isEmpty()) continue;
            checkCancelled();
            SftpATTRS attributes = lstatOrNull(sftp, component);
            if (attributes == null) {
                boolean created = false;
                try {
                    sftp.mkdir(component);
                    created = true;
                }
                catch (SftpException possibleConcurrentCreation) {
                    if (lstatOrNull(sftp, component) == null) throw possibleConcurrentCreation;
                }
                if (created) sftp.chmod(0700, component);
                attributes = sftp.lstat(component);
            }
            if (!attributes.isDir() || attributes.isLink()) {
                throw new IOException("The upload path contains a file or symbolic link: " + component);
            }
            sftp.cd(component);
        }
        return sftp.pwd().replaceAll("/+$", "");
    }

    private static SftpATTRS lstatOrNull(ChannelSftp sftp, String path) throws SftpException {
        try { return sftp.lstat(path); }
        catch (SftpException missing) {
            if (missing.id == ChannelSftp.SSH_FX_NO_SUCH_FILE) return null;
            throw missing;
        }
    }

    private JSONObject runPython(Session session, String script, String... arguments) throws Exception {
        StringBuilder command = new StringBuilder("python3 -c ").append(quote(script));
        for (String argument : arguments) command.append(' ').append(quote(argument));
        ChannelExec channel = (ChannelExec) session.openChannel("exec");
        activeChannel = channel;
        channel.setCommand(command.toString());
        channel.setInputStream(null);
        ByteArrayOutputStream result = new ByteArrayOutputStream();
        ByteArrayOutputStream errors = new ByteArrayOutputStream();
        try (InputStream stdout = channel.getInputStream();
             InputStream stderr = channel.getErrStream()) {
            channel.connect(CONNECT_TIMEOUT_MS);
            long deadline = System.nanoTime() + COMMAND_TIMEOUT_MS * 1_000_000L;
            while (true) {
                checkCancelled();
                drainAvailable(stdout, result);
                drainAvailable(stderr, errors);
                if (channel.isClosed() && stdout.available() == 0 && stderr.available() == 0) break;
                if (System.nanoTime() > deadline) throw new IOException("Server verification timed out. The recordings are saved on this phone. Retry the upload.");
                try { Thread.sleep(25); }
                catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Upload interrupted.", interrupted);
                }
            }
            if (channel.getExitStatus() != 0) {
                String detail = errors.toString(StandardCharsets.UTF_8.name()).trim();
                if (detail.length() > 1500) detail = detail.substring(detail.length() - 1500);
                throw new IOException("The server could not verify or save the file. Check that Python 3 is installed and the directory is writable. The recordings are saved on this phone."
                        + (detail.isEmpty() ? "" : "\n" + detail));
            }
            return new JSONObject(result.toString(StandardCharsets.UTF_8.name()).trim());
        } finally {
            channel.disconnect();
        }
    }

    private static void drainAvailable(InputStream input, ByteArrayOutputStream output) throws IOException {
        byte[] buffer = new byte[4096];
        while (input.available() > 0) {
            int count = input.read(buffer, 0, Math.min(buffer.length, input.available()));
            if (count < 0) break;
            if (output.size() + count > MAX_COMMAND_OUTPUT) throw new IOException("Stopped because the server response exceeded the size limit.");
            output.write(buffer, 0, count);
        }
    }

    private String digestLocal(File file, Listener listener) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        long read = 0;
        try (InputStream input = new BufferedInputStream(new FileInputStream(file))) {
            byte[] buffer = new byte[128 * 1024];
            int size;
            while ((size = input.read(buffer)) != -1) {
                checkCancelled();
                digest.update(buffer, 0, size);
                read += size;
                progress(listener, "hashing", read, file.length());
            }
        }
        StringBuilder hash = new StringBuilder(64);
        for (byte value : digest.digest()) hash.append(String.format(Locale.US, "%02x", value & 0xff));
        return hash.toString();
    }

    private void checkCancelled() throws IOException {
        if (cancelled || Thread.currentThread().isInterrupted()) throw new IOException("Upload canceled. The recordings are saved on this phone.");
    }

    private void disconnect() {
        Channel channel = activeChannel;
        Session session = activeSession;
        activeChannel = null;
        activeSession = null;
        if (channel != null) channel.disconnect();
        if (session != null) session.disconnect();
    }

    private static void progress(Listener listener, String phase, long current, long total) {
        if (listener != null) listener.onProgress(phase, current, total);
    }

    private static void validate(TransferSettings settings, boolean trust, boolean password) throws IOException {
        if (settings == null) throw new IOException("Enter your SSH settings first.");
        if (settings.host == null || !settings.host.matches("[A-Za-z0-9][A-Za-z0-9.:-]{0,252}")) {
            throw new IOException("Enter a valid SSH hostname or IP address.");
        }
        if (settings.port < 1 || settings.port > 65535) throw new IOException("Use an SSH port between 1 and 65,535.");
        if (settings.user == null || !settings.user.matches("[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")) {
            throw new IOException("Enter a valid SSH username.");
        }
        if (trust && (settings.trustedHostKeySha256 == null
                || !settings.trustedHostKeySha256.matches("SHA256:[A-Za-z0-9+/]{43}"))) {
            throw new IOException("Read and confirm the SSH host's SHA-256 fingerprint first.");
        }
        if (password && (settings.sshPassword == null || settings.sshPassword.length == 0)) {
            throw new IOException("Re-enter your SSH password in the app. It is kept only for this session.");
        }
        String path = settings.remoteDirectory;
        if (path == null || path.isEmpty() || path.length() > 1024 || path.matches("/+")) {
            throw new IOException("Enter an upload directory, such as vibeplace-data.");
        }
        for (String component : path.split("/", -1)) {
            if (component.isEmpty()) continue;
            if (component.equals(".") || component.equals("..")
                    || !component.matches("[A-Za-z0-9._ -]{1,128}")) {
                throw new IOException("Use an absolute path or a path relative to your home directory. Omit .., ~, wildcards and special characters.");
            }
        }
    }

    private static IOException connectionError(JSchException cause) {
        String message = cause.getMessage() == null ? "" : cause.getMessage();
        if (message.toLowerCase(Locale.US).contains("auth")) {
            return new IOException("SSH authentication failed. Check the username and password and confirm the server allows password sign-in.", cause);
        }
        return new IOException("SSH connection failed: " + message
                + ". Check that the phone can reach the server, using campus Wi-Fi or a VPN if needed.", cause);
    }

    private static String quote(String value) { return "'" + value.replace("'", "'\"'\"'") + "'"; }

    private static String utcNow() {
        SimpleDateFormat format = new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US);
        format.setTimeZone(TimeZone.getTimeZone("UTC"));
        return format.format(new Date());
    }

    private static final class PinnedRepository implements HostKeyRepository {
        private final String trusted;
        private String presented = "";

        PinnedRepository(String trusted) { this.trusted = trusted; }

        boolean matches(String fingerprint) {
            return !trusted.isEmpty() && MessageDigest.isEqual(
                    trusted.getBytes(StandardCharsets.US_ASCII),
                    fingerprint.getBytes(StandardCharsets.US_ASCII));
        }

        @Override public int check(String host, byte[] key) {
            try {
                presented = "SHA256:" + Base64.getEncoder().withoutPadding().encodeToString(
                        MessageDigest.getInstance("SHA-256").digest(key));
                return matches(presented) ? OK : (trusted.isEmpty() ? NOT_INCLUDED : CHANGED);
            } catch (Exception unavailable) {
                return CHANGED;
            }
        }

        @Override public void add(HostKey hostKey, UserInfo ui) { /* Pins require explicit UI confirmation. */ }
        @Override public void remove(String host, String type) { }
        @Override public void remove(String host, String type, byte[] key) { }
        @Override public String getKnownHostsRepositoryID() { return "VibePlace confirmed SHA256 pin"; }
        @Override public HostKey[] getHostKey() { return new HostKey[0]; }
        @Override public HostKey[] getHostKey(String host, String type) { return new HostKey[0]; }
    }
}
