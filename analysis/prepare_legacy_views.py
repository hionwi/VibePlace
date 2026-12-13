"""Extract the earlier statistical baseline on every v1-valid record, on Linux."""
import argparse
import concurrent.futures
import json
import platform
import time
import zipfile
from pathlib import Path


def batch_task(arguments):
    root, batch, records = arguments
    import numpy as np
    import probe_baselines as old
    values = []
    with zipfile.ZipFile(Path(root)/batch['raw_archive_name']) as archive:
        for row in records:
            record = row['record_id']
            metadata = old.member_json(archive, record+'/metadata.json')
            signal, rate = old.read_audio(archive, record+'/audio.wav')
            start = row['quality']['audio']['audio_start_frame_ceil']
            audio = old.audio_features(signal[start:start+3*rate], rate)
            times, xyz = old.read_accelerometer(archive,record+'/accelerometer.csv',metadata['timing']['excitation_request_boottime_ns'])
            accel, _ = old.accel_features(times, xyz, 3.)
            values.append((row['row_index'],audio,accel))
    return batch['batch_index'], values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if platform.system()!='Linux':raise SystemExit('Laboratory Linux required')
    import numpy as np
    from probe_baselines import sha256_file
    if args.output.exists():raise SystemExit('Output already exists')
    start=time.monotonic()
    records=json.loads((args.features/'records.json').read_text())
    m=json.loads((args.features/'manifest.json').read_text())
    assert m['status']=='complete'
    groups={b['batch_index']:[] for b in m['batches']}
    for row in records:groups[row['batch_index']].append(row)
    tasks=[(str(args.data_root),b,groups[b['batch_index']]) for b in m['batches']]
    audio=np.empty((len(records),72),np.float32)
    accel=np.empty((len(records),36),np.float32)
    seen=set()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, rows in pool.map(batch_task,tasks):
            for index,a,v in rows:
                if index in seen:raise ValueError('duplicate row')
                seen.add(index);audio[index]=a;accel[index]=v
            print('batch',group,'rows',len(rows),'elapsed',round(time.monotonic()-start,1),flush=True)
    assert len(seen)==len(records) and np.isfinite(audio).all() and np.isfinite(accel).all()
    np.savez_compressed(args.output,legacy_audio=audio,legacy_accel=accel,legacy_fusion=np.c_[audio,accel])
    args.output.with_suffix('.json').write_text(json.dumps({
        'status':'complete','host':platform.node(),'seconds':3.,'records':len(records),
        'records_sha256':sha256_file(args.features/'records.json'),
        'manifest_sha256':sha256_file(args.features/'manifest.json'),
        'code_sha256':sha256_file(__file__),'baseline_code_sha256':sha256_file(Path(__file__).with_name('probe_baselines.py')),
        'npz_sha256':sha256_file(args.output),'elapsed_seconds':time.monotonic()-start,
        'source':'Earlier statistical baseline DSP, all v1-valid records; 3second prefix only; no dataset-fitted transformations',
        'caution':'Legacy prefix-contained interpolation differs from streaming v1 preprocessing. Android parity would need implementation.'},indent=2))
    print('complete',args.output,flush=True)


if __name__=='__main__':main()
