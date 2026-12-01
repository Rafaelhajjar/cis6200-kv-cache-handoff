"""Finish reporting and checksum verification once the GPU evaluation exits."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    base = args.campaign.resolve()
    while True:
        p = base / 'stages/evaluate-98-examples.json'
        status = json.loads(p.read_text())['status'] if p.exists() else None
        events = [json.loads(s) for s in (base / 'events.jsonl').read_text().splitlines()]
        hash_checked = any(e['message'] == 'Requested campaign stages finished; frozen model hashes unchanged' and
                           e.get('stage') in ('evaluate', 'all') for e in events)
        if status == 'complete' and hash_checked:
            break
        if status == 'failed':
            raise RuntimeError('Evaluation stage failed; preserve the traceback and investigate before finalizing')
        if not args.wait:
            raise RuntimeError('Evaluation is still running')
        time.sleep(5)
    # Allow the background storage helper to finish its last pass, then run a
    # final pass to catch any record published just before stage completion.
    for _ in range(12):
        log = base / 'storage-repacking.log'
        if log.exists() and 'Exact tensor data retained; bytes saved this invocation:' in log.read_text():
            break
        time.sleep(5)
    tools = base / 'audit-tools'
    subprocess.run([sys.executable, str(tools / 'compact_logit_artifacts.py'), '--campaign', str(base)], check=True)
    subprocess.run([sys.executable, str(tools / 'report_four_baselines.py'), '--campaign', str(base)], check=True)
    protocol = base / 'PROTOCOL.md'
    text = protocol.read_text().replace(
        'Preparation/evaluation execution uses `code-v4`, which releases unused MPS buffers\nbefore checkpoint saves and serializes optimizer state explicitly on CPU. Mathematical\nmethod code is byte-identical to code-v3; both source trees remain archived.',
        'Successful preparation/evaluation uses `code-v3`. The attempted code-v4 restart\nwas rejected by the evaluation-context guard and contributed no predictions.\nBoth source trees and the restart evidence remain archived.')
    protocol.write_text(text)
    (base / 'README.md').write_text(
        '# Completed initial four-method comparison\n\n'
        '**Complete: 98 development examples, 26 document groups, nine conditions, 882 predictions.**\n\n'
        'Start with [REPORT.md](REPORT.md), [the offline case browser](cases.html), '
        'or [results.csv](results.csv). See [PROTOCOL.md](PROTOCOL.md) for the exact '
        'method mechanisms, reduced pilot budgets, and interpretation limits.\n\n'
        'The runner restart incident is documented in [recovery/INCIDENT.md](recovery/INCIDENT.md). '
        'All successful predictions use the same code-v3 evaluation context and selected checkpoints.\n\n'
        'The second local copy contains the same archived inputs, runtime, code, checkpoints, '
        'and results. `SHA256-complete.json` and `verification.json` record the final audit.\n')
    (base / 'TASK_STATE.md').write_text(
        '# Campaign complete\n\nAll 98 examples and nine conditions finished. '
        'The independent rescoring/file audit follows reporting. See verification.json '
        'for its final outcome. Start with REPORT.md.\n')
    pointer = dict(campaign=str(base), status='complete', report=str(base / 'REPORT.md'),
                   updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (base.parent / 'CURRENT-COMPARISON.json').write_text(json.dumps(pointer, indent=2) + '\n')
    # Preserve the exact versions of the tools used to build and verify reports.
    source = Path(__file__).resolve().parent
    for name in ('report_four_baselines.py', 'verify_four_baselines.py', 'compact_logit_artifacts.py', 'finalize_four_baselines.py'):
        if (source / name).resolve() != (tools / name).resolve():
            shutil.copy2(source / name, tools / name)
    subprocess.run([sys.executable, str(tools / 'verify_four_baselines.py'), '--campaign', str(base)], check=True)
    print('FINALIZATION COMPLETE', base, flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
