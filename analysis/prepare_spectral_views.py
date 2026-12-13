"""Independent high-resolution/foreground audio views for unchanged v1 records.

Run on laboratory Linux. Fixed per-record DSP; no fitted dataset statistics.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import platform
import time
import wave
import zipfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def one_batch(args):
    raw_root, batch, records, seconds = args
    import numpy as np
    rate, nfft, window_n, hop = 44100, 8192, 4096, 1024
    edges = np.r_[np.linspace(20, 2000, 97), np.geomspace(2000, 20000, 33)[1:]]
    frequencies = np.fft.rfftfreq(nfft, 1 / rate)
    bins = np.searchsorted(frequencies, edges)
    window = np.hanning(window_n)
    norm = nfft * np.sum(window ** 2)
    def bands(x):
        frames = np.lib.stride_tricks.sliding_window_view(x, window_n)[::hop]
        p = np.abs(np.fft.rfft(frames * window, n=nfft, axis=1)) ** 2 / norm
        p[:, 1:-1] *= 2
        c = np.pad(np.cumsum(p, axis=1), ((0, 0), (1, 0)))
        return np.maximum(c[:, bins[1:]] - c[:, bins[:-1]], 0)
    result = []
    path = Path(raw_root) / batch['raw_archive_name']
    with zipfile.ZipFile(path) as archive:
        for row in records:
            with wave.open(io.BytesIO(archive.read(row['record_id'] + '/audio.wav'))) as wav:
                if wav.getframerate() != rate or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise ValueError('Audio contract changed')
                x = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(np.float64) / 32768
            start = row['quality']['audio']['audio_start_frame_ceil']
            pre_end = start - round(.02 * rate)
            pre = x[pre_end - round(.2 * rate):pre_end]
            if len(pre) != round(.2 * rate):
                raise ValueError('Insufficient preroll')
            active = x[start:start + round(seconds * rate)]
            p = bands(active)
            background = np.median(bands(pre), axis=0)
            mean = p.mean(axis=0)
            logs = np.log10(p + 1e-12)
            shape = np.log10(mean / (mean.sum() + 1e-12) + 1e-12)
            spread = np.quantile(logs, .9, axis=0) - np.quantile(logs, .1, axis=0)
            std = logs.std(axis=0)
            spectral_shape = np.r_[shape, std, spread]
            spectral_absolute = np.r_[spectral_shape, np.log10(mean + 1e-12), np.log10(np.mean(active**2)+1e-12)]
            residual = np.maximum(mean - background, 0)
            residual_shape = np.log10(residual / (residual.sum() + 1e-12) + 1e-12)
            ratio = np.clip(np.log10(mean + 1e-12) - np.log10(background + 1e-12), -5, 5)
            foreground = np.r_[ratio, residual_shape, std, np.log10((mean.sum()+1e-12)/(background.sum()+1e-12))]
            result.append((row['row_index'], spectral_shape, spectral_absolute, foreground))
    return batch['batch_index'], result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seconds', type=float, default=3., choices=(.5, 1., 2., 3.))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise SystemExit('Run on the laboratory Linux host')
    import numpy as np
    if args.output.exists():
        raise SystemExit('Output already exists; preserve prior features')
    start = time.monotonic()
    records = json.loads((args.features/'records.json').read_text())
    manifest = json.loads((args.features/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    by_group = {b['batch_index']: [] for b in manifest['batches']}
    for row in records:
        by_group[row['batch_index']].append(row)
    tasks = [(str(args.data_root), b, by_group[b['batch_index']], args.seconds) for b in manifest['batches']]
    arrays = {'spectral_shape': np.empty((len(records), 384), np.float32),
              'spectral_absolute': np.empty((len(records), 513), np.float32),
              'foreground': np.empty((len(records), 385), np.float32)}
    seen = set()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, values in pool.map(one_batch, tasks):
            for index, *features in values:
                if index in seen:
                    raise ValueError('Duplicate row')
                seen.add(index)
                for key, x in zip(arrays, features):
                    arrays[key][index] = x
            print('batch',group,'rows',len(values),'elapsed',round(time.monotonic()-start,1),flush=True)
    assert len(seen) == len(records) and all(np.isfinite(x).all() for x in arrays.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    provenance = {'status':'complete','host':platform.node(),'seconds':args.seconds,'records':len(records),
                  'records_sha256':sha(args.features/'records.json'),'manifest_sha256':sha(args.features/'manifest.json'),
                  'code_sha256':sha(__file__),'npz_sha256':sha(args.output),'elapsed_seconds':time.monotonic()-start,
                  'views':{k:list(v.shape) for k,v in arrays.items()},
                  'dsp':{'rate':44100,'window':'symmetric Hann4096','nfft':8192,'hop':1024,
                         'bands':'96 linear20-2000Hz +32 geometric2000-20000Hz; half-open FFT bins',
                         'pre':'200ms before request minus20ms guard, bandpower median over3 complete windows',
                         'shape':'log10 relative mean bandpower, temporal log-power std and90-10 percentile range',
                         'absolute':'shape +log10 mean bandpower +log10 waveform power',
                         'foreground':'active/pre logratio clipped+-5, normalized nonnegative power subtraction, temporal std, aggregate ratio'},
                  'data_usage':'Fixed per-record DSP, no fitted statistics or metadata used as predictive features'}
    args.output.with_suffix('.json').write_text(json.dumps(provenance,indent=2))
    print('complete',args.output,flush=True)


if __name__ == '__main__':
    main()
