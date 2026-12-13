package com.vibeplace.collector;

import java.io.IOException;
import java.util.Arrays;

/** Audio and motion statistics over one complete model window, before ONNX normalization. */
final class SurfaceFeatures {
    static final int AUDIO_RATE = 44100;
    static final int COUNT = 108;
    private static final int AUDIO_FFT = 2048, HOP = 1024, ACCEL_RATE = 200;
    private static final double EPS = 1e-12;
    private static final Bands AUDIO = new Bands(AUDIO_FFT, AUDIO_RATE, 32, true);
    private static final Bands ACCEL = new Bands(512, ACCEL_RATE, 20, false);
    private static final double[] AUDIO_WINDOW = hann(AUDIO_FFT);

    static float[] extract(double[] sound, double[] time, double[][] axes) throws IOException {
        if (sound.length != AUDIO_RATE && sound.length != 2 * AUDIO_RATE)
            throw new IOException("The audio duration does not match the model. Try again.");
        double[] values = new double[COUNT];
        audioFeatures(sound, values);
        motionFeatures(time, axes, sound.length / AUDIO_RATE, values);
        float[] features = new float[COUNT];
        for (int i = 0; i < COUNT; i++) {
            features[i] = (float) values[i];
            if (!Float.isFinite(features[i])) throw new IOException("The signal contains invalid values. Measure again.");
        }
        return features;
    }

    private static void audioFeatures(double[] x, double[] out) {
        double[] sumSquares = new double[32];
        Spectrum spectrum = new Spectrum(AUDIO, AUDIO_WINDOW);
        int frames = 0;
        for (int start = 0; start + AUDIO_FFT <= x.length; start += HOP) {
            double[] power = spectrum.power(x, start);
            for (int b = 0; b < 32; b++) {
                double value = log(AUDIO.energy(power, b));
                // Accumulate population variance without subtracting nearly equal squares.
                double delta = value - out[b];
                out[b] += delta / (frames + 1);
                sumSquares[b] += delta * (value - out[b]);
            }
            frames++;
        }
        for (int b = 0; b < 32; b++) out[32 + b] = Math.sqrt(Math.max(0, sumSquares[b] / frames));
        final int block = 882; // 20 ms at 44.1 kHz
        double[] envelope = new double[x.length / block];
        double totalSquares = 0, peak = 0;
        for (int j = 0; j < envelope.length; j++) {
            double squares = 0;
            for (int i = j * block; i < (j + 1) * block; i++) {
                squares += x[i] * x[i];
                peak = Math.max(peak, Math.abs(x[i]));
            }
            totalSquares += squares;
            envelope[j] = Math.sqrt(squares / block);
        }
        double mean = mean(envelope), std = std(envelope, mean);
        Arrays.sort(envelope);
        out[64] = log(Math.sqrt(totalSquares / x.length));
        out[65] = log(peak);
        out[66] = log(mean);
        out[67] = log(std);
        out[68] = std / (mean + EPS);
        out[69] = log(quantile(envelope, .1));
        out[70] = log(quantile(envelope, .5));
        out[71] = log(quantile(envelope, .9));
    }

    // Both streams share the same half-open interval starting at the vibration request.
    private static void motionFeatures(double[] time, double[][] axes, int seconds, double[] out) throws IOException {
        int n = time.length;
        if (n < 90 * seconds || n != axes.length || time[0] < 0 || time[0] > .03
                || time[n - 1] >= seconds || seconds - time[n - 1] > .03
                || (n - 1) / (time[n - 1] - time[0]) < 100) throw motionError();
        double[] gravity = new double[3];
        for (int i = 0; i < n; i++) {
            if (i > 0 && (time[i] <= time[i - 1] || time[i] - time[i - 1] > .05)) throw motionError();
            for (int a = 0; a < 3; a++) gravity[a] += axes[i][a];
        }
        for (int a = 0; a < 3; a++) gravity[a] /= n;
        int first = (int) Math.ceil(time[0] * ACCEL_RATE);
        int count = (int) Math.floor(time[n - 1] * ACCEL_RATE) - first + 1;
        if (count < 150 * seconds || count > ACCEL_RATE * seconds) throw motionError();
        double[][] resampled = new double[3][count];
        int left = 0;
        for (int i = 0; i < count; i++) {
            double t = (first + i) / (double) ACCEL_RATE;
            while (left + 2 < n && time[left + 1] < t) left++;
            double alpha = (t - time[left]) / (time[left + 1] - time[left]);
            for (int a = 0; a < 3; a++)
                resampled[a][i] = axes[left][a] - gravity[a] + alpha * (axes[left + 1][a] - axes[left][a]);
        }
        Spectrum spectrum = new Spectrum(ACCEL, hann(count));
        double[] summedPower = new double[ACCEL.bins];
        for (int a = 0; a < 3; a++) {
            double[] v = resampled[a];
            double center = mean(v), squares = 0, peak = 0;
            for (int i = 0; i < count; i++) {
                v[i] -= center;
                squares += v[i] * v[i];
                peak = Math.max(peak, Math.abs(v[i]));
            }
            out[72 + a] = log(Math.sqrt(squares / count));
            out[75 + a] = log(peak);
            double[] power = spectrum.power(v, 0);
            for (int k = 0; k < summedPower.length; k++) summedPower[k] += power[k];
        }
        int column = 78;
        for (int a = 0; a < 3; a++) {
            for (int b = a; b < 3; b++) {
                double cov = 0;
                for (int i = 0; i < count; i++) cov += resampled[a][i] * resampled[b][i];
                out[column++] = cov / count;
            }
        }
        double[] magnitude = new double[count];
        for (int i = 0; i < count; i++) {
            for (double[] axis : resampled) magnitude[i] += axis[i] * axis[i];
            magnitude[i] = Math.sqrt(magnitude[i]);
        }
        double mean = mean(magnitude);
        out[84] = log(mean);
        out[85] = log(std(magnitude, mean));
        Arrays.sort(magnitude);
        out[86] = log(quantile(magnitude, .5));
        out[87] = log(quantile(magnitude, .9));
        for (int b = 0; b < 20; b++) out[88 + b] = log(ACCEL.energy(summedPower, b));
    }

    private static IOException motionError() { return new IOException("Accelerometer readings are incomplete. Set the phone down and try again."); }
    private static double log(double x) { return Math.log10(x + EPS); }
    private static double mean(double[] x) {
        double sum = 0;
        for (double v : x) sum += v;
        return sum / x.length;
    }
    private static double std(double[] x, double mean) {
        double squares = 0;
        for (double v : x) squares += (v - mean) * (v - mean);
        return Math.sqrt(squares / x.length);
    }
    private static double quantile(double[] sorted, double p) {
        double index = (sorted.length - 1) * p;
        int lo = (int) index;
        return sorted[lo] + (index - lo) * (sorted[(int) Math.ceil(index)] - sorted[lo]);
    }
    private static double[] hann(int n) {
        double[] window = new double[n];
        for (int i = 0; i < n; i++) window[i] = .5 - .5 * Math.cos(2 * Math.PI * i / (n - 1));
        return window;
    }

    /** Fraction of each one-sided FFT bin covered by each training frequency band. */
    private static final class Bands {
        final int size, bins;
        final int[] first, end;
        final double[][] weights;
        Bands(int size, int rate, int bands, boolean logSpaced) {
            this.size = size;
            bins = size / 2 + 1;
            first = new int[bands];
            end = new int[bands];
            weights = new double[bands][bins];
            double[] edges = new double[bands + 1];
            for (int b = 0; b <= bands; b++)
                edges[b] = logSpaced ? 20 * Math.pow(1000, b / (double) bands) : 40.0 * b / bands;
            double width = rate / (double) size;
            for (int b = 0; b < bands; b++) {
                first[b] = bins;
                for (int k = 0; k < bins; k++) {
                    double lo = Math.max(0, (k - .5) * width), hi = Math.min(rate / 2.0, (k + .5) * width);
                    double overlap = Math.min(edges[b + 1], hi) - Math.max(edges[b], lo);
                    if (overlap <= 0) continue;
                    weights[b][k] = overlap / (hi - lo);
                    first[b] = Math.min(first[b], k);
                    end[b] = k + 1;
                }
            }
        }
        double energy(double[] power, int b) {
            double sum = 0;
            for (int k = first[b]; k < end[b]; k++) sum += weights[b][k] * power[k];
            return sum;
        }
    }

    private static final class Spectrum {
        final double[] re, im, window, power;
        final double scale;
        Spectrum(Bands bands, double[] window) {
            this.window = window;
            re = new double[bands.size];
            im = new double[bands.size];
            power = new double[bands.bins];
            double squares = 0;
            for (double v : window) squares += v * v;
            scale = 1 / (bands.size * squares);
        }
        double[] power(double[] samples, int offset) {
            for (int i = 0; i < window.length; i++) re[i] = samples[offset + i] * window[i];
            Arrays.fill(re, window.length, re.length, 0);
            Arrays.fill(im, 0);
            fft(re, im);
            for (int k = 0; k < power.length; k++) {
                double factor = (k == 0 || k == power.length - 1) ? scale : 2 * scale;
                power[k] = (re[k] * re[k] + im[k] * im[k]) * factor;
            }
            return power;
        }
    }

    private static void fft(double[] re, double[] im) {
        int n = re.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n / 2;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) { double tmp = re[i]; re[i] = re[j]; re[j] = tmp; } // imaginary input is zero
        }
        for (int length = 2; length <= n; length *= 2) {
            double angle = -2 * Math.PI / length;
            double stepRe = Math.cos(angle), stepIm = Math.sin(angle);
            for (int start = 0; start < n; start += length) {
                double wr = 1, wi = 0;
                for (int i = start; i < start + length / 2; i++) {
                    int j = i + length / 2;
                    double tr = re[j] * wr - im[j] * wi, ti = re[j] * wi + im[j] * wr;
                    re[j] = re[i] - tr; im[j] = im[i] - ti;
                    re[i] += tr; im[i] += ti;
                    double next = wr * stepRe - wi * stepIm;
                    wi = wr * stepIm + wi * stepRe; wr = next;
                }
            }
        }
    }
}
