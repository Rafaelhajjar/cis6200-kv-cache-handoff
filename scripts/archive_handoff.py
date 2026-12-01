"""Create a self-contained, hash-verified local snapshot without modifying runs."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    dest = Path(args.destination).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    inventory = []

    def copy(src, relative):
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # APFS copy-on-write copies have independent contents after later edits.
        # Fall back to a full independent copy on other filesystems.
        result = subprocess.run(['cp', '-c', str(src.resolve()), str(target)], capture_output=True)
        if result.returncode:
            shutil.copy2(src.resolve(), target)
        source_hash, copied_hash = sha(src), sha(target)
        if source_hash != copied_hash:
            raise RuntimeError(f'Snapshot verification failed: {src}')
        inventory.append(dict(path=str(relative), original_path=str(src),
                              size_bytes=target.stat().st_size, sha256=copied_hash))

    for name in ['README.md', 'PLAN.md', 'problem statment.md', 'experimental design.md',
                 'pyproject.toml', 'uv.lock', '.gitignore']:
        if (root / name).exists():
            copy(root / name, Path('project') / name)
    for folder, patterns in [('src', ['*.py']), ('tests', ['*.py']),
                             ('configs', ['*.yaml']), ('scripts', ['*.py']),
                             ('data/processed/handoff', ['*.json', '*.jsonl'])]:
        for pattern in patterns:
            for p in sorted((root / folder).rglob(pattern)):
                copy(p, Path('project') / p.relative_to(root))
    for p in sorted((root / 'docs').glob('*.md')):
        copy(p, Path('project') / p.relative_to(root))
    literature = root / 'docs/literature/kv-cache-transfer/2026-11-04'
    for prefix in ['P01_', 'P02_', 'P03_', 'P05_']:
        for folder in ['sources', 'papers']:
            for p in sorted((literature / folder).glob(prefix + '*')):
                copy(p, Path('references') / folder / p.name)
    if (literature / 'source_manifest.json').exists():
        copy(literature / 'source_manifest.json', Path('references/source_manifest.json'))

    skipped = []
    for record in sorted((root / 'results/handoff').glob('*/run.json')):
        meta = json.loads(record.read_text())
        if meta['status'] == 'running':
            skipped.append(str(record.parent))
            continue
        for p in sorted(record.parent.rglob('*')):
            if p.is_file():
                copy(p, Path('previous_runs') / p.relative_to(root / 'results/handoff'))

    import yaml
    cfg = yaml.safe_load((root / 'configs/handoff/pilot.yaml').read_text())
    model_index = {}
    for role in ['source', 'target']:
        spec = cfg[role]
        directory = root / cfg['cache_dir'] / ('models--' + spec['id'].replace('/', '--')) / 'snapshots' / spec['revision']
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        print(f"Archiving {spec['id']} @ {spec['revision']}", flush=True)
        for p in sorted(directory.iterdir()):
            if p.is_file():
                copy(p, Path('models') / role / p.name)
        model_index[role] = {**spec, 'local_snapshot': f'models/{role}'}
    (dest / 'models.json').write_text(json.dumps(model_index, indent=2) + '\n')
    (dest / 'git-tracked.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=root))
    (dest / 'git-status.txt').write_text(subprocess.check_output(['git', 'status', '--short'], cwd=root, text=True))
    meta = dict(created_at=dt.datetime.now(dt.timezone.utc).isoformat(), original_root=str(root),
                git_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                packages=sorted([{'name': d.metadata['Name'], 'version': d.version} for d in importlib.metadata.distributions()], key=lambda d: d['name'].lower()),
                skipped_running_runs=skipped, verified_files=len(inventory),
                logical_bytes=sum(i['size_bytes'] for i in inventory),
                copy_policy='Independent APFS copy-on-write files where supported; regular copies otherwise. No symlinks to mutable inputs.')
    (dest / 'snapshot.json').write_text(json.dumps(meta, indent=2) + '\n')
    # Include generated provenance files as well as source copies.
    known = {i['path'] for i in inventory}
    for p in sorted(dest.rglob('*')):
        if p.is_file() and str(p.relative_to(dest)) not in known:
            inventory.append(dict(path=str(p.relative_to(dest)), size_bytes=p.stat().st_size, sha256=sha(p)))
    (dest / 'SHA256.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()
