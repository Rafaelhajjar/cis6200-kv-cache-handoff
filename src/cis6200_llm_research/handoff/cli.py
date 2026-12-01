"""Run from the repository root: kv-handoff --help."""
import argparse
import os
from pathlib import Path

import yaml


def fetch(path):
    from huggingface_hub import HfApi, snapshot_download
    cfg = yaml.safe_load(Path(path).read_text())
    api = HfApi(token=False)
    for role in ("source", "target"):
        spec = cfg[role]
        spec["revision"] = api.model_info(spec["id"], revision=spec["revision"]).sha
        print(f"Downloading {spec['id']} @ {spec['revision']}", flush=True)
        snapshot_download(spec["id"], revision=spec["revision"], token=False,
                          cache_dir=cfg["cache_dir"], max_workers=2,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("Models downloaded; immutable revisions saved to", path)


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/handoff/pilot.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download model weights and pin exact revisions")
    prep = sub.add_parser("prepare", help="Create fixed disjoint text manifests")
    prep.add_argument("--synthetic-only", action="store_true")
    check_parser = sub.add_parser("check", help="Real-model cache, generation, gradient and checkpoint checks")
    check_parser.add_argument("--lengths", nargs="+", type=int, default=[256, 512, 2048, 4096])
    fit_parser = sub.add_parser("fit", help="Fit an affine ridge baseline on train-only text")
    fit_parser.add_argument("--data", help="Defaults to data.directory/train.jsonl from the config")
    train = sub.add_parser("distill", help="Train or resume the bridge through frozen B")
    train.add_argument("--data", help="Defaults to data.directory/train.jsonl from the config")
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--steps", type=int, help="Total desired updates, including any already saved")
    ev = sub.add_parser("evaluate", help="Paired generated-answer evaluation")
    ev.add_argument("--data", help="Defaults to data.directory/synthetic.jsonl from the config")
    ev.add_argument("--split", choices=["debug", "dev", "test"], default="dev")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.config)
        return
    from .common import atomic_json, config, run_record
    cfg = config(args.config)
    if hasattr(args, "data") and args.data is None:
        args.data = str(Path(cfg["data"]["directory"]) / ("synthetic.jsonl" if args.command == "evaluate" else "train.jsonl"))
    from . import experiment
    with run_record(args.command, cfg) as run:
        if args.command == "prepare":
            from transformers import AutoTokenizer
            from .data import prepare
            spec = cfg["target"]
            tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"],
                                                      cache_dir=cfg["cache_dir"], local_files_only=True)
            atomic_json(run / "data.json", prepare(cfg, tokenizer, args.synthetic_only))
        elif args.command == "check":
            experiment.check(cfg, run, args.lengths)
        elif args.command == "fit":
            experiment.fit(cfg, run, args.data)
        elif args.command == "distill":
            experiment.distill(cfg, run, args.data, args.checkpoint, args.steps)
        elif args.command == "evaluate":
            experiment.evaluate(cfg, run, args.data, args.split, args.limit, args.checkpoint)


if __name__ == "__main__":
    main()
