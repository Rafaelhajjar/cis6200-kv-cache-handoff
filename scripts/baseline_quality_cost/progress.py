"""Compact current parent/child state; no corpus reads or model work."""
from pathlib import Path
import argparse,json,os,time,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load

def main():
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');args=p.parse_args();jobs=[];updates=0
    for file in sorted(c.path(c.C/'control/jobs').glob('*.json')):
        receipt=internal_load(file);attempt=c.C/'jobs'/receipt['job']/receipt['attempt'];row={k:receipt.get(k) for k in
            ('job','attempt','status','controller_pid','pid','exit_code','started_epoch','ended_epoch')}
        status=c.path(attempt/'status.json')
        if status.exists():
            event=internal_load(status);row['child_stage']=event['stage']
            row.update({key:event[key] for key in ('side','documents','of','k','layer','phase','phase_step','cumulative_step','count') if key in event})
        if receipt['status']=='complete':
            summary=c.path(attempt/'summary.json');row['accepted_summary_hash_matches']=c.sha(summary)==receipt['summary_sha256']
            result=internal_load(summary)
            if result.get('family') and result.get('phase'):updates+=result.get('selected_training_updates',0)
        jobs.append(row)
    resources=c.load(c.C/'control/RESOURCES-V2.json');external=Path(resources['external_artifacts']['root'])
    access=c.C/'control/TEST-ACCESS-RECEIPT.json';opened=c.path(access).exists()
    stop_path=c.P/'STOP-RECEIPT.json';stop_ref=c.ref(stop_path) if c.path(stop_path).exists() else None
    stopped=c.load(stop_path) if stop_ref else None
    c.require(not (stopped and c.path(c.C/'COMPLETE.json').exists()),'Stopped and complete study receipts conflict')
    state={'status':stopped['status'] if stopped else 'complete' if c.path(c.C/'COMPLETE.json').exists() else 'active_study',
        'stop_receipt':stop_ref,'utc':c.utc(),'deadline_utc':resources['deadline_utc'],'jobs':jobs,
        'accepted_selected_sgd_updates':updates,'lazy_retrained':False,'sealed_test_opened':opened,
        'final_test_release_exists':c.path(c.C/'control/FINAL-TEST-RELEASE.json').exists(),
        'internal_free_bytes':shutil.disk_usage(c.ROOT).free,'external_free_bytes':shutil.disk_usage(external).free if external.exists() else None,
        'note':'Parent/child completion distinguished; current artifact state, not scheduled work or claimed future results'}
    if args.write:c.write(c.path(c.P/'CURRENT.json'),state)
    print(json.dumps(state,indent=2))

if __name__=='__main__':main()
