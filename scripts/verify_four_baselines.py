"""Audit a completed campaign and verify its second local copy with SHA-256."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def copy_independent(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.copying')
    result = subprocess.run(['cp', '-c', str(source), str(temporary)], capture_output=True)
    if result.returncode:
        shutil.copy2(source, temporary)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    base = args.campaign.resolve()
    backup = Path('/Users/rafaelhajjar/Documents/Research Backups/CIS6200') / base.name
    manifest = base / 'SHA256-complete.json'
    if args.verify_only:
        entries = json.loads(manifest.read_text())
        for item in entries:
            path, second = base / item['path'], backup / item['path']
            if not path.exists() or sha(path) != item['sha256']:
                raise AssertionError('Primary checksum mismatch: ' + item['path'])
            if not second.exists() or sha(second) != item['sha256']:
                raise AssertionError('Backup checksum mismatch: ' + item['path'])
        print('Verified both copies:', len(entries), 'files')
        return
    sys.path.insert(0, str(base / 'code-v3/src'))
    from cis6200_llm_research.handoff.data import score
    rows = [json.loads(s) for s in (base / 'predictions.jsonl').read_text().splitlines()]
    examples = [json.loads(s) for s in (base / 'evaluation-examples.jsonl').read_text().splitlines()]
    methods = {'native', 'no_context', 'reinject', 'source', 'identity', 'cfm', 'kv_lingo', 'cachebridge', 'cachelink'}
    assert len(rows) == 882 and len(examples) == 98
    assert collections.Counter(r['method'] for r in rows) == {m: 98 for m in methods}
    indexed = {(r['example_id'], r['method']): r for r in rows}
    assert len(indexed) == len(rows)
    context_hash = json.loads((base / 'evaluation-context.json').read_text())['context_sha256']
    context = json.loads((base / 'evaluation-context.json').read_text())
    for name, checkpoint in context['methods'].items():
        assert sha(base / checkpoint['path']) == checkpoint['sha256'], name
    for relative, expected in context['code_files'].items():
        assert sha(base / 'code-v3' / relative) == expected, relative
    checkpoint_archives = sorted((base / 'checkpoints').rglob('*.pt'))
    for checkpoint in checkpoint_archives:
        with zipfile.ZipFile(checkpoint) as archive:
            assert archive.testzip() is None, str(checkpoint)
    for row in rows:
        assert row['context_sha256'] == context_hash
        recomputed = score(row['prediction'], row['answers'])
        assert recomputed['em'] == row['em'] and recomputed['f1'] == row['f1']
        assert len(row['timing_samples']) == 2
        assert (base / row['raw_logits_path']).is_file()
        assert len(row['generation_trace']['token_ids']) == len(row['token_ids'])
    for example in examples:
        assert example['split'] == 'dev'
        for method in methods:
            assert (example['example_id'], method) in indexed
        assert indexed[(example['example_id'], 'native')]['token_ids'] == indexed[(example['example_id'], 'reinject')]['token_ids']
    for stage in ['fit-cfm', 'fit-kv_lingo', 'fit-cachebridge_initial', 'cachebridge-readout-calibration',
                  'train-kv_lingo', 'train-cachelink', 'initial-validation-audit', 'evaluate-98-examples']:
        assert json.loads((base / 'stages' / (stage + '.json')).read_text())['status'] == 'complete', stage
    events = [json.loads(s) for s in (base / 'events.jsonl').read_text().splitlines()]
    assert any(e['message'] == 'Requested campaign stages finished; frozen model hashes unchanged' for e in events)
    report = dict(status='complete', evaluation_examples=98, independent_documents=26,
                  conditions=9, predictions=882, rescoring_verified=True,
                  native_reinjection_tokens_equal=True, source_target_weights_unchanged=True,
                  checkpoint_archives_crc_verified=len(checkpoint_archives),
                  no_final_holdout=True, primary=str(base), backup=str(backup),
                  excluded_live_progress_logs=['finalization.log'] if (base / 'finalization.log').exists() else [],
                  fidelity=json.loads((base / 'config.json').read_text())['fidelity'])
    (base / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    entries = []
    for path in sorted(base.rglob('*')):
        if not path.is_file() or path == manifest or path.name == 'finalization.log' or path.suffix in ('.writing', '.copying', '.compacting') or '__pycache__' in path.parts:
            continue
        relative = path.relative_to(base)
        digest = sha(path)
        second = backup / relative
        if not second.exists() or sha(second) != digest:
            copy_independent(path, second)
        if sha(second) != digest:
            raise AssertionError('Backup verification failed: ' + str(relative))
        entries.append(dict(path=str(relative), size_bytes=path.stat().st_size, sha256=digest))
    manifest.write_text(json.dumps(entries, indent=2) + '\n')
    copy_independent(manifest, backup / manifest.name)
    assert sha(manifest) == sha(backup / manifest.name)
    print(json.dumps(report, indent=2))
    print('SHA-256 verified both copies:',len(entries),'files;',sum(i['size_bytes'] for i in entries),'logical bytes')


if __name__ == '__main__':
    main()
