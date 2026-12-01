#!/usr/bin/env python3
"""Run the shared architecture harness with the routed lazy configuration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cis6200_llm_research.handoff.architecture_experiment import main

if __name__ == "__main__":
    main(default_config="configs/handoff/architecture_routed_lazy.yaml",
         default_campaign="results/comparisons/architecture-routed_lazy")
