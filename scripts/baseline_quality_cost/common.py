"""Guarded inputs and small evidence helpers; stdlib only."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_lazy_accuracy_v2 as original

C = Path('results/comparisons/20261130-baseline-quality-cost-v1')
P = Path('reports/2026-11-30-baseline-quality-cost-run')
D = Path('results/autoresearch/20261129-lazy-accuracy-v1')
MODEL_CONFIG = Path('results/comparisons/20261130-legacy-baselines-same135/control-v2/RUNNER-CONFIG.json')
OLD_WARMUP = Path('results/autoresearch/20261128-qa-interface-natural64/campaigns/lazy_natural-natural64-v1')
EOS = {151645, 151643}
GIB = 1024**3
require, sha, write = original.require, original.sha, original.write_json

def utc():
    return datetime.now(timezone.utc).isoformat()

def path(value):
    p = original.project_path(str(value), ROOT)
    rel = p.relative_to(ROOT)
    require(not ({'sealed','protected'} & set(rel.parts)) and rel != Path('data/processed/handoff/repliqa.jsonl'),
            'Protected payload refused before reading or hashing')
    return p

def load(value):
    return json.loads(path(value).read_text())

def ref(value):
    p = path(value)
    return {'path':str(p.relative_to(ROOT)), 'sha256':sha(p)}

def inputs():
    config = load(MODEL_CONFIG)
    data, guard = original.manifest_inputs(config)
    return data, guard, config

def strip_generation(row):
    return {k:row[k] for k in ('example_id','document_id','prefix_ids','suffix_ids')}

class Limits:
    def __init__(self, seconds=900, bytes_cap=12*GIB, reserve=4*GIB):
        self.started=time.monotonic();self.seconds=seconds;self.bytes_cap=bytes_cap;self.reserve=reserve
    def check(self):
        require(time.monotonic()-self.started < self.seconds, 'Job wall limit reached')
        require(shutil.disk_usage(ROOT).free >= self.reserve, 'Disk reserve reached')
        size=sum(p.stat().st_size for p in path(C).rglob('*') if p.is_file())
        require(size <= self.bytes_cap, 'Campaign artifact cap reached')

