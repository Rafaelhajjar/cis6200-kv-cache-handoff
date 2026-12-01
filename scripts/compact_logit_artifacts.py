"""Preserve exact tensor contents while removing unused backing-storage bytes.

The evaluation returns a first-logit tensor view into a larger generation buffer.
torch.save serializes that whole backing storage. This tool clones only the named
tensor payloads, verifies their bytes, and mirrors the smaller file. Inference,
prediction records, and evaluation code hashes are unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tensor_manifest(payload):
    result = {}
    for key, value in payload.items():
        if value is None:
            result[key] = None
        else:
            assert torch.is_tensor(value)
            result[key] = dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
    return result


def compact(path, backup):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    original = tensor_manifest(payload)
    before = path.stat().st_size
    visible = sum(v.numel() * v.element_size() for v in payload.values() if torch.is_tensor(v))
    if before < visible + 16384:
        return None
    replacement = {k: v.clone().contiguous() if torch.is_tensor(v) else v for k, v in payload.items()}
    temporary = path.with_suffix('.compacting')
    torch.save(replacement, temporary)
    assert tensor_manifest(torch.load(temporary, weights_only=True)) == original
    after = temporary.stat().st_size
    assert after < before
    record = dict(file=path.name, original_bytes=before, stored_bytes=after,
                  original_file_sha256=sha(path), stored_file_sha256=sha(temporary),
                  tensor_contents=original, operation='Clone visible tensors; remove unused backing storage; exact named tensor bytes preserved')
    with temporary.open('rb') as f:
        os.fsync(f.fileno())
    temporary.replace(path)
    destination = backup / 'raw-logits' / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_backup = destination.with_suffix('.copying')
    r = subprocess.run(['cp', '-c', str(path), str(temp_backup)], capture_output=True)
    if r.returncode:
        shutil.copy2(path, temp_backup)
    temp_backup.replace(destination)
    assert sha(destination) == record['stored_file_sha256']
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--watch', action='store_true')
    args = p.parse_args()
    base = args.campaign.resolve()
    backup = Path('/Users/rafaelhajjar/Documents/Research Backups/CIS6200') / base.name
    torch.set_num_threads(1)
    log = base / 'storage-repacking.jsonl'
    processed = {json.loads(s)['file'] for s in log.read_text().splitlines()} if log.exists() else set()
    saved = 0
    while True:
        # A prediction JSON is published after the evaluator has finished writing
        # and mirroring its raw logits; only then is repacking safe.
        for prediction in sorted((base / 'predictions').glob('*.json')):
            path = base / json.loads(prediction.read_text())['raw_logits_path']
            if path.name in processed:
                continue
            result = compact(path, backup)
            processed.add(path.name)
            if result:
                saved += result['original_bytes'] - result['stored_bytes']
                for root in (base, backup):
                    with (root / 'storage-repacking.jsonl').open('a') as f:
                        f.write(json.dumps(result) + '\n')
                        f.flush()
                        os.fsync(f.fileno())
                print(f"{path.name}: {result['original_bytes']} -> {result['stored_bytes']} bytes; tensors verified", flush=True)
        stage = base / 'stages/evaluate-98-examples.json'
        status = json.loads(stage.read_text())['status'] if stage.exists() else None
        if not args.watch or status in ('complete', 'failed'):
            break
        time.sleep(5)
    print('Exact tensor data retained; bytes saved this invocation:', saved, flush=True)


if __name__ == '__main__':
    main()
