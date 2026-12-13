"""Join full signal checks to hash-verified collection labels; Linux only."""
import argparse
import collections
import csv
import json
import platform
from pathlib import Path


def main():
    if platform.system() != 'Linux':
        raise SystemExit('Laboratory Linux required')
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,required=True)
    args=parser.parse_args(); root=args.review
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    comparison=read(root/'summary/collection_comparison.json')
    labels={r['archive']:r for r in comparison['labels']}
    sig=read(root/'full-signal/signal_summary.json')
    integrity={r['archive']:r for r in read(root/'archive_integrity.json')['archives']}
    for archive in sig['archives']:
        name=Path(archive['path']).name
        assert archive['sha256']==integrity[name]['sha256']==labels[name]['sha256'],name
        assert not integrity[name].get('error') and not integrity[name].get('bad_crc_entry')
    rows=list(csv.DictReader((root/'full-signal/signal_records.csv').open(encoding='utf-8')))
    basic=list(csv.DictReader((root/'audit/records.csv').open(encoding='utf-8')))
    assert len(rows)==len(basic)==28000
    assert {r['record_id'] for r in rows}=={r['record_id'] for r in basic}
    assert all(not values for values in sig['duplicate_groups'].values())
    for row in rows:
        row['archive_name']=Path(row['archive']).name
        label=labels[row['archive_name']]
        row['surface']=label['surface'];row['collection_status']=label['new_old_status']
        row['expected_face']=label['screen_face']
    new=[r for r in rows if r['collection_status']=='new_archive']
    old=[r for r in rows if r['collection_status']=='unchanged_old']
    def stats(group,key):
        values=np.array([float(r[key]) for r in group if r.get(key)],dtype=float)
        return {'count':len(values),'min':float(values.min()),'median':float(np.median(values)),
                'p95':float(np.percentile(values,95)),'max':float(values.max())} if len(values) else {'count':0}
    def policy_value(v):
        return tuple(v.get(k) for k in ['haptic_feedback_enabled','haptic_feedback_intensity','power_save_mode','ringer_mode'])
    def summarize(group):
        poses=collections.Counter();conflicts=[];unknown=[];policies=collections.Counter();changes=[]
        flags=collections.Counter();routes=collections.Counter();active_configs=collections.Counter();effects=collections.Counter()
        for row in group:
            flags.update(json.loads(row['flags']));pose=row.get('gravity_pose_candidate')
            poses[pose]+=1
            identity={'archive':row['archive_name'],'record_id':row['record_id'],'sample_index':row['sample_index']}
            if pose not in ['face_up','face_down']:unknown.append(identity)
            elif pose!=row['expected_face']:conflicts.append(identity)
            observations=[json.loads(row[k]) for k in ['vibration_policy_start','vibration_policy_end']]
            observations+=json.loads(row['vibration_policy_observations']) or []
            values={policy_value(v) for v in observations if isinstance(v,dict)}
            for value in values:policies[str(value)]+=1
            if len(values)>1:changes.append(identity)
            for route in json.loads(row['audio_routed_inputs']) or []:
                routes[str((route.get('address'),route.get('type'),route.get('product_name')))]+=1
            active_configs[row['audio_active_recording_configuration']]+=1
            effects[row['audio_effect_disable_requests']]+=1
        result={'records':len(group),'batch_groups':len({r['batch_id'] for r in group}),
                'record_errors':sum(bool(json.loads(r['errors'])) for r in group),
                'primary_crc_verified':sum(r['primary_files_read_and_crc_verified']=='True' for r in group),
                'flags':dict(flags),'pose_counts':dict(poses),'filename_pose_conflicts':conflicts,'pose_undetermined':unknown,
                'negative_active_pre_proxy_records':sum(float(r['active_pre_rms_db_proxy'])<0 for r in group),
                'record_policy_signatures':dict(policies),'within_record_policy_changes':changes,
                'route_signatures':dict(routes),'active_recording_configurations':dict(active_configs),
                'audio_effect_requests':dict(effects)}
        result['coverage']={kind:{str(sec):sum(r[f'{kind}_prefix_{sec:g}s_covered']=='True' for r in group) for sec in [.5,1,2,3]} for kind in ['audio','accel']}
        for key in ['audio_duration_s','active_pre_rms_db_proxy','accel_event_rate_hz','accel_max_gap_ms',
                    'full_clipped_fraction','maximum_read_gap_ms','excitation_cancel_call_boottime_ns_after_request_ms']:
            result[key]=stats(group,key)
        return result
    result={'host':platform.node(),'all':summarize(rows),'new':summarize(new),'retained_old':summarize(old),
            'surfaces':{name:summarize([r for r in rows if r['surface']==name]) for name in sorted({r['surface'] for r in rows})},
            'same_source_hashes_across_independent_audits':True,
            'same_28000_record_ids_across_independent_audits':True,
            'source_files':['full-signal/signal_records.csv','full-signal/signal_summary.json','archive_integrity.json','summary/collection_comparison.json'],
            'interpretation':'Diagnostics only. Original records remain unchanged and no exclusions/splits/training are performed.'}
    (root/'summary/quality_overview.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    review_rows=[]
    policy_changed_ids={r['record_id'] for r in result['all']['within_record_policy_changes']}
    for row in rows:
        reasons=[v for v in json.loads(row['flags']) if v!='gravity_pose_differs_from_metadata']
        if float(row['active_pre_rms_db_proxy'])<0:reasons.append('active_rms_below_pre_rms_diagnostic_only')
        if row['gravity_pose_candidate'] not in ['face_up','face_down']:reasons.append('pregravity_pose_undetermined')
        if row['record_id'] in policy_changed_ids:reasons.append('vibration_policy_changed_within_record')
        reasons+=json.loads(row['errors'])
        if reasons:
            review_rows.append({k:row[k] for k in ['archive_name','record_id','sample_index','surface','collection_status',
                                                   'active_pre_rms_db_proxy','full_clipped_count','maximum_read_gap_ms','gravity_pose_candidate']}|
                               {'review_reasons':json.dumps(reasons)})
    with (root/'summary/records_for_review.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(review_rows[0]) if review_rows else ['record_id','review_reasons'])
        writer.writeheader();writer.writerows(review_rows)
    fields=['archive','surface','new_old_status','screen_face','inplane_orientation','records','full_pose_matches',
            'full_pose_unknown','negative_proxy_count','active_pre_proxy_median_db','rms_last_vs_first100_db']
    with (root/'summary/full_batch_quality.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for name,label in labels.items():
            members=sorted([r for r in rows if r['archive_name']==name],key=lambda r:int(r['sample_index']))
            first=np.median([float(r['active_rms']) for r in members[:100]])
            last=np.median([float(r['active_rms']) for r in members[-100:]])
            writer.writerow({k:label[k] for k in fields[:6]}|{
                'full_pose_matches':sum(r['gravity_pose_candidate']==r['expected_face'] for r in members),
                'full_pose_unknown':sum(r['gravity_pose_candidate'] not in ['face_up','face_down'] for r in members),
                'negative_proxy_count':sum(float(r['active_pre_rms_db_proxy'])<0 for r in members),
                'active_pre_proxy_median_db':stats(members,'active_pre_rms_db_proxy')['median'],
                'rms_last_vs_first100_db':float(20*np.log10(last/first))})
    print('FINAL JOIN VERIFIED',len(rows),'records;',len(new),'new;',len(review_rows),'diagnostic review rows')
    for key in ['record_errors','primary_crc_verified','filename_pose_conflicts','pose_undetermined','within_record_policy_changes']:
        print('NEW',key,result['new'][key])


if __name__=='__main__':main()
