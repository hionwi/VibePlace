"""Create a provenance-checked first-second-only cache on laboratory Linux.

The numerical DSP values are the exact segment-0 subset of the verified
three-segment cache. No later segment contributes to a training example.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import sys

import numpy as np


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-segments', required=True, type=Path)
    parser.add_argument('--source-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(platform.system() == 'Linux', 'Run cache processing on laboratory Linux')
    source, output = args.source_segments.resolve(), args.output.resolve()
    require(not output.exists(), 'Output must be a new directory')
    m = read(source / 'manifest.json')
    require(m['status'] == 'complete' and m['record_count'] == 83997
            and m['parent_record_count'] == 27999 and m['group_count'] == 28
            and m['duration_seconds'] == 1.0 and m['segment_offsets_seconds'] == [0, 1, 2],
            'Source is not the completed three-segment cache')
    verified = read(args.source_run / 'independent_verification.json')
    raw = read(args.source_run / 'raw_segment_verification.json')
    source_run = read(args.source_run / 'run.json')
    require(verified['status'] == 'verified' and raw['status'] == 'passed', 'Source verification missing')
    require(raw['cache_manifest_sha256'] == sha(source / 'manifest.json')
            and source_run['cache_manifest_sha256'] == sha(source / 'manifest.json')
            and source_run['run_signature'] == verified['run_signature'], 'Source proof mismatch')
    require(sha(source / 'records.json') == m['records_sha256'], 'Source records changed')
    require(sha(source / 'exclusions.json') == m['exclusions_sha256'], 'Source exclusions changed')
    rows = np.arange(0, 83997, 3, dtype=np.int64)
    arrays = {}
    for name in ('tabular', 'y', 'groups', 'pose', 'parent_index', 'segment_index'):
        info = m['arrays'][name]
        path = source / info['file']
        require(path.parent.resolve() == source and sha(path) == info['sha256'], 'Array integrity: ' + name)
        full = np.load(path, mmap_mode='r', allow_pickle=False)
        require(list(full.shape) == info['shape'] and str(full.dtype) == info['dtype'], 'Array schema: ' + name)
        arrays[name] = np.array(full[rows], copy=True)
    require(arrays['tabular'].shape == (27999, 108) and np.isfinite(arrays['tabular']).all(), 'Feature shape/finite')
    require(np.array_equal(arrays['parent_index'], np.arange(27999))
            and np.all(arrays['segment_index'] == 0), 'Parent/segment order')
    require(np.array_equal(arrays['groups'], 4 * arrays['y'] + arrays['pose']), 'Label/group mapping')
    require(np.array_equal(np.bincount(arrays['groups']), [999] + [1000] * 27), 'Group counts')
    records = read(source / 'records.json')
    selected = []
    for i, source_index in enumerate(rows):
        row = dict(records[int(source_index)])
        require(row['row_index'] == int(source_index) and row['parent_index'] == i
                and row['segment_index'] == 0 and row['offset_seconds'] == 0
                and row['duration_seconds'] == 1.0, 'Record mapping mismatch')
        row['row_index'], row['source_segment_row_index'] = i, int(source_index)
        selected.append(row)
    output.mkdir(parents=True)
    manifest = copy.deepcopy(m)
    for obsolete in ('elapsed_wall_seconds', 'independent_parent_record_count'):
        manifest.pop(obsolete, None)
    manifest.update(status='complete', cache_version='vibeplace-ft64-first-second-v1',
                    completed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    hostname=socket.gethostname(), platform=platform.platform(), python=sys.version,
                    numpy_version=np.__version__, record_count=27999, parent_record_count=27999,
                    independent_placement_count=28, segments_per_parent=1, segment_offsets_seconds=[0],
                    input_interval_seconds=[0, 1],
                    independence_note='27999 correlated first-second recordings from 28 stationary placements',
                    source_segments_cache=str(source), source_segments_manifest_sha256=sha(source / 'manifest.json'),
                    source_segments_records_sha256=sha(source / 'records.json'),
                    source_segments_arrays=copy.deepcopy(m['arrays']),
                    source_segments_batches=copy.deepcopy(m['batches']),
                    source_segments_source_code_sha256=copy.deepcopy(m['source_code_sha256']),
                    source_verification_sha256=sha(args.source_run / 'independent_verification.json'),
                    source_raw_verification_sha256=sha(args.source_run / 'raw_segment_verification.json'),
                    source_code_sha256={Path(__file__).name: sha(__file__)}, arrays={})
    # Batch offsets describe rows in this new cache, not the source three-segment cache.
    for batch in manifest['batches']:
        indices = np.flatnonzero(arrays['groups'] == batch['group'])
        require(np.array_equal(indices, np.arange(indices[0], indices[-1] + 1)), 'Noncontiguous group')
        batch['included_count'] = len(indices)
        batch['cache_start_index'] = int(indices[0])
        batch['cache_end_index_exclusive'] = int(indices[-1]) + 1
    for name, value in arrays.items():
        path = output / (name + '.npy')
        np.save(path, value, allow_pickle=False)
        manifest['arrays'][name] = dict(file=path.name, shape=list(value.shape), dtype=str(value.dtype), sha256=sha(path))
    write(output / 'records.json', selected)
    shutil.copy2(source / 'exclusions.json', output / 'exclusions.json')
    manifest['records_sha256'] = sha(output / 'records.json')
    manifest['exclusions_sha256'] = sha(output / 'exclusions.json')
    preprocessing = manifest['preprocessing']
    preprocessing['input_interval_seconds'] = [0, 1]
    preprocessing['audio']['segment_offsets_seconds'] = [0]
    preprocessing['audio']['alignment'] = 'start=ceil(excitation_request_frame_estimate); use [start,start+44100) only'
    preprocessing['accelerometer']['alignment'] = 'Use events from [0,1) seconds relative to excitation request only'
    preprocessing['split'] = 'One segment per parent; all correlated recordings in a stationary placement remain together'
    preprocessing['independence'] = '27999 first-second recordings from 28 stationary placements'
    preprocessing['cache_derivation'] = 'Exact segment-0 subset of the previously verified raw-signal DSP cache; no later samples'
    write(output / 'manifest.json', manifest)
    print(json.dumps({'status': 'complete', 'records': 27999, 'groups': 28,
                      'input_interval_seconds': [0, 1], 'manifest_sha256': sha(output / 'manifest.json')}), flush=True)


if __name__ == '__main__':
    main()
