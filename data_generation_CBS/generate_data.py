#!/usr/bin/env python3
"""
Generate optimal MAPF training data using CBS (Conflict-Based Search).

This is a thin wrapper around data_generation_EECBS/generate_data.py that
runs the same EECBS binary in CBS mode (--highLevelSolver A* --suboptimality 1).
CBS produces provably optimal solutions at the cost of longer solve times.

Usage:
    python data_generation_CBS/generate_data.py \\
        --map_dir benchmark/maps \\
        --scen_dir benchmark \\
        --output_dir data/input_data \\
        --agent_counts 8 16 32 \\
        --workers 8 \\
        --time_limit 60

CBS is exponential in the worst case — use small agent_counts and a generous
--time_limit. Failed instances (timeout) are skipped automatically.

The EECBS binary must be built first:
    cd data_generation_EECBS/EECBS
    cmake -DCMAKE_BUILD_TYPE=RELEASE .
    make
"""

import os
import sys

# Locate the EECBS data-generation module (sibling directory)
_EECBS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_generation_EECBS")
)
sys.path.insert(0, _EECBS_DIR)
import generate_data as _impl  # noqa: E402  (must come after sys.path insert)

if __name__ == "__main__":
    argv = sys.argv[1:]

    # Inject CBS-specific defaults unless the user already specified them
    if not any(a.startswith("--suboptimality") for a in argv):
        argv = ["--suboptimality", "1.0"] + argv
    if not any(a.startswith("--high_level_solver") for a in argv):
        argv = ["--high_level_solver", "A*"] + argv

    sys.argv = [sys.argv[0]] + argv
    sys.exit(_impl.main() or 0)
