"""Compare the October collection with the preserved September inventory on Linux."""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    if platform.system() != 'Linux':
        raise SystemExit('Run the collection audit on the laboratory Linux host')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['review', 'previous', 'label-map', 'output']:
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    old = {r['archive']: r for r in read(args.previous/'archive_integrity.json')['archives']}
    new = {r['archive']: r for r in read(args.review/'archive_integrity.json')['archives']}
    aliases = read(args.label_map)['filename_aliases']
    audit = read(args.review/'audit/summary.json')
    rows = list(csv.DictReader((args.review/'audit/records.csv').open(encoding='utf-8')))
    by_archive = collections.defaultdict(list)
    for row in rows:
        by_archive[row['raw_archive_name']].append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    labels, changed, added, retained, issues = [], [], [], [], []
    for name, info in new.items():
        same = name in old and info.get('sha256') == old[name].get('sha256')
        status = 'unchanged_old' if same else 'new_archive' if name not in old else 'changed_archive'
        {'unchanged_old': retained, 'new_archive': added, 'changed_archive': changed}[status].append(name)
        canonical = aliases.get(name, name) if same else name
        match = re.fullmatch(r'(.+?)_(front|back)_+(horizontal(?:ly)?|vertical(?:ly)?)\.zip', canonical)
        if not match:
            raise ValueError('Unrecognized filename; require explicit mapping: ' + name)
        surface, face, orientation = match.groups()
        pose = 'face_up' if face == 'front' else 'face_down'
        orientation = 'horizontal' if orientation.startswith('horizontal') else 'vertical'
        group = by_archive[name]
        sampled = [r for r in group if r.get('sampled') == 'True']
        batch_ids = sorted({r['batch_id'] for r in group})
        placements = sorted({r['placement_group_id'] for r in group})
        if len(batch_ids) != 1 or len(placements) != 1:
            issues.append({'archive': name, 'issue': 'multiple_batch_or_placement_ids'})
        observed = collections.Counter(r.get('accel_pose_candidate_inferred', 'unknown') for r in sampled)
        bad_pose = sum(count for key, count in observed.items() if key in ['face_up','face_down'] and key != pose)
        flags = collections.Counter(flag for r in group for flag in json.loads(r['flags']))
        item = {'archive': name, 'sha256': info['sha256'], 'new_old_status': status,
                'canonical_filename': canonical, 'surface': surface,
                'screen_face': pose, 'contact_side': 'phone_back' if face == 'front' else 'screen',
                'inplane_orientation': orientation, 'records': len(group),
                'batch_id': batch_ids[0] if len(batch_ids)==1 else batch_ids,
                'placement_group_id': placements[0] if len(placements)==1 else placements,
                'dates_local': sorted({r['date_local'] for r in group}),
                'sampled_signal_records': len(sampled), 'sampled_pose_counts': dict(observed),
                'sampled_filename_pose_conflicts': bad_pose,
                'wav_duration_ms_median': statistics.median(float(r['wav_duration_ms']) for r in group),
                'active_pre_ratio_db_sample_median': statistics.median(float(r['active_to_pre_rms_db_proxy']) for r in sampled if r.get('active_to_pre_rms_db_proxy')),
                'metadata_clipping_warnings': flags['clipping_warning'],
                'metadata_read_stall_warnings': flags['read_stall_warning'],
                'label_basis': 'Preserved user-confirmed correction with exact old ZIP SHA match' if canonical != name else 'Filename plus established front=screen-up convention',
                'inplane_verification': 'Filename only; static gravity cannot recover horizontal/vertical orientation',
                'independent_replacement': False,
                'placement_evidence': 'User confirmed stationary automatic repetition on 2026-10-07'}
        labels.append(item)
    surfaces = sorted({r['surface'] for r in labels})
    surface_rows = []
    for surface in surfaces:
        members = [r for r in labels if r['surface']==surface]
        combinations = [(r['screen_face'],r['inplane_orientation']) for r in members]
        if len(set(combinations)) != 4 or len(combinations)!=4:
            issues.append({'surface': surface, 'issue':'pose_grid_not_exactly_four'})
        surface_rows.append({'surface':surface, 'archives':len(members), 'records':sum(r['records'] for r in members),
                             'new_records':sum(r['records'] for r in members if r['new_old_status']=='new_archive'),
                             'dates_local':sorted({d for r in members for d in r['dates_local']}),
                             'metadata_clipping_warnings':sum(r['metadata_clipping_warnings'] for r in members),
                             'metadata_read_stall_warnings':sum(r['metadata_read_stall_warnings'] for r in members)})
    manifest = {'status':'complete', 'hostname':platform.node(), 'source_review':str(args.review),
                'prior_review':str(args.previous), 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'archive_count':len(new), 'records':len(rows), 'surfaces':surface_rows,
                'unchanged_old_archives':retained, 'new_archives':added, 'changed_archives':changed,
                'absent_previous_archives':sorted(set(old)-set(new)),
                'new_record_count':sum(r['records'] for r in labels if r['new_old_status']=='new_archive'),
                'labels':labels, 'issues':issues,
                'source_audit_counts':audit['counts'],
                'interpretation':'Filename labels describe these physical collection targets. '
                                 'Material names do not establish arbitrary-object material recognition. '
                                 'Each automatic batch is one stationary collection group, not 1000 independent placements. '
                                 'No models trained and no train/test split assigned.'}
    write(args.output/'collection_comparison.json',manifest)
    with (args.output/'batch_labels.csv').open('w', newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(labels[0]));writer.writeheader()
        for row in labels:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    write(args.output/'label_mapping_20261007.json', {'raw_files_modified':False,'labels':labels,
          'old_correction_policy':'Only applied to byte-identical old archives',
          'semantic_assumption':'Preserve previously confirmed front=phone-back contact convention for current filename labels'})
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    poses=[('face_up','vertical'),('face_down','vertical'),('face_up','horizontal'),('face_down','horizontal')]
    matrix=np.full((len(surfaces),4),np.nan)
    for row in labels:
        matrix[surfaces.index(row['surface']),poses.index((row['screen_face'],row['inplane_orientation']))]=row['active_pre_ratio_db_sample_median']
    fig,ax=plt.subplots(figsize=(8,5))
    im=ax.imshow(matrix,cmap='viridis',vmin=0,vmax=max(30,float(np.nanmax(matrix))));fig.colorbar(im,ax=ax,label='dB')
    ax.set_yticks(range(len(surfaces)),surfaces)
    ax.set_xticks(range(4),['Up / vertical','Down / vertical','Up / horizontal','Down / horizontal'],rotation=15,ha='right')
    for i in range(len(surfaces)):
        for j in range(4):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]<15 else 'black')
    ax.set_title('Active / pre-vibration audio RMS ratio\nMedian of 20 sampled recordings per stationary batch')
    fig.text(.01,.01,'Software-request alignment. Signal-plus-background ratio; not isolated SNR or proof of physical vibration.',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(args.output/'sampled_signal_ratio.png',dpi=170);plt.close(fig)
    print('COMPARED',len(rows),'records;',len(added),'new ZIPs;',len(retained),'unchanged old ZIPs;',len(issues),'issues')
    print(json.dumps(surface_rows,ensure_ascii=False))


if __name__=='__main__':
    main()
