#!/usr/bin/env python3
"""Coordinator harness entry point; creating this script launches nothing."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from cis6200_llm_research.handoff.architecture_experiment import main

    main(default_config="configs/handoff/architecture_distribution_memory.yaml",
         default_campaign="results/comparisons/architecture-distribution_memory")
