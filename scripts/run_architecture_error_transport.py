#!/usr/bin/env python3
"""Coordinator-owned experiment harness entry point; never starts on import."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cis6200_llm_research.handoff.architecture_experiment import main


if __name__ == "__main__":
    main(default_config="configs/handoff/architecture_error_transport.yaml",
         default_campaign="results/comparisons/architecture-error_transport")
