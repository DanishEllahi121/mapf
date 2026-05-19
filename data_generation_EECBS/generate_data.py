#!/usr/bin/env python3
"""
Generate MAPF training data using EECBS (or CBS) solver.
Produces .mbin files in the same format as tools/generate_offline_data.py.

The EECBS binary from https://github.com/Jiaoyang-Li/EECBS supports both
EECBS (high_level_solver=EES) and CBS (high_level_solver=A* with suboptimality=1).

Usage (EECBS):
    python data_generation_EECBS/generate_data.py \\
        --map_dir benchmark/maps \\
        --scen_dir benchmark \\
        --output_dir data/input_data \\
        --agent_counts 16 32 64 \\
        --workers 8 \\
        --time_limit 30 \\
        --suboptimality 1.2

Build the solver first:
    cd data_generation_EECBS/EECBS
    cmake -DCMAKE_BUILD_TYPE=RELEASE .
    make
"""

import argparse
import glob
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EECBS_BIN = os.path.join(SCRIPT_DIR, "EECBS", "eecbs")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ScenTask:
    """One (map_file, scen_file, agent_num) task."""
    map_file: str
    map_name: str
    scen_file: str
    agent_num: int


# ---------------------------------------------------------------------------
# Path parsing
# ---------------------------------------------------------------------------

def parse_eecbs_paths(paths_file: str) -> Optional[np.ndarray]:
    """Parse an EECBS --outputPaths file into positions array.

    File format (one line per agent):
        Agent 0: (row,col)->(row,col)->...->\n

    The trailing '->' before the newline is an artefact of CBS::savePaths.

    Returns:
        np.ndarray of shape (steps, n_agents, 2) with dtype int64, [row, col],
        or None on failure.
    """
    agent_paths: Dict[int, List[Tuple[int, int]]] = {}
    try:
        with open(paths_file) as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("Agent "):
                    continue
                colon = line.index(":")
                agent_id = int(line[6:colon].strip())
                rest = line[colon + 1:].strip()
                steps: List[Tuple[int, int]] = []
                for token in rest.split("->"):
                    token = token.strip().strip("()")
                    if not token:
                        continue
                    r, c = token.split(",")
                    steps.append((int(r), int(c)))
                if steps:
                    agent_paths[agent_id] = steps
    except (OSError, ValueError, IndexError):
        return None

    if not agent_paths:
        return None
    n_agents = len(agent_paths)
    if set(agent_paths.keys()) != set(range(n_agents)):
        return None  # missing agent IDs

    max_steps = max(len(p) for p in agent_paths.values())
    positions = np.zeros((max_steps, n_agents, 2), dtype=np.int64)
    for aid in range(n_agents):
        path = agent_paths[aid]
        for t, (r, c) in enumerate(path):
            positions[t, aid] = [r, c]
        # Pad to max_steps with last known position (agent stays at goal)
        if len(path) < max_steps:
            positions[len(path):, aid] = positions[len(path) - 1, aid]
    return positions


# ---------------------------------------------------------------------------
# Action derivation and serialization (mirrors generate_offline_data.py)
# ---------------------------------------------------------------------------

def derive_actions(positions: np.ndarray) -> np.ndarray:
    """Derive per-timestep actions from position deltas.

    Action encoding:
        0 = stay, 1 = right (col+1), 2 = left (col-1),
        3 = up (row-1), 4 = down (row+1)
    """
    steps, n_agents, _ = positions.shape
    actions = np.zeros((steps, n_agents), dtype=np.uint8)
    if steps <= 1:
        return actions
    delta = positions[1:] - positions[:-1]  # (steps-1, agents, 2)
    dr, dc = delta[:, :, 0], delta[:, :, 1]
    step_actions = np.zeros((steps - 1, n_agents), dtype=np.uint8)
    step_actions[(dr == 0) & (dc == 1)] = 1
    step_actions[(dr == 0) & (dc == -1)] = 2
    step_actions[(dr == -1) & (dc == 0)] = 3
    step_actions[(dr == 1) & (dc == 0)] = 4
    actions[:-1] = step_actions
    return actions


def serialize_scenario(positions: np.ndarray, actions: np.ndarray) -> bytes:
    """Serialize one scenario to the .mbin per-scenario binary format.

    Format:
        steps      (uint16 LE)
        agent_num  (uint16 LE)
        for each timestep:
            for each agent: row (uint8), col (uint8)
            for each agent: action (uint8)
    """
    steps, n_agents = positions.shape[:2]
    data = bytearray()
    data.extend(struct.pack('<H', steps))
    data.extend(struct.pack('<H', n_agents))
    for t in range(steps):
        for a in range(n_agents):
            data.append(int(positions[t, a, 0]))
            data.append(int(positions[t, a, 1]))
        for a in range(n_agents):
            data.append(int(actions[t, a]))
    return bytes(data)


def write_mbin(output_path: str, records: List[Tuple[int, int, bytes, str]]) -> None:
    """Write a .mbin file from a list of (steps, agent_num, data, file_name) tuples.

    .mbin layout:
        Header     16 bytes:  num_scenarios (uint32 LE) + 12 reserved bytes
        Index table:  num_scenarios × 272 bytes each:
            offset     (uint64 LE)
            data_size  (uint32 LE)
            steps      (uint16 LE)
            agent_num  (uint16 LE)
            file_name  (256 bytes, null-padded UTF-8)
        Data section: scenario blobs concatenated
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as fh:
        n = len(records)
        fh.write(struct.pack('<I', n))
        fh.write(b'\x00' * 12)

        data_offset = 16 + n * 272
        for steps, agent_num, data, name in records:
            fh.write(struct.pack('<Q', data_offset))
            fh.write(struct.pack('<I', len(data)))
            fh.write(struct.pack('<H', steps))
            fh.write(struct.pack('<H', agent_num))
            nb = name.encode('utf-8')[:255]
            fh.write(nb + b'\x00' * (256 - len(nb)))
            data_offset += len(data)

        for _, _, data, _ in records:
            fh.write(data)


# ---------------------------------------------------------------------------
# Scen file discovery and entry counting
# ---------------------------------------------------------------------------

def count_scen_entries(scen_file: str) -> int:
    """Count the number of agent entries in a .scen file (excluding header)."""
    count = 0
    with open(scen_file) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("version"):
                count += 1
    return count


def load_scen_map(scen_dir: str, map_names: set) -> Dict[str, List[str]]:
    """Discover scen files under scen_dir/scen-{even,random}/.

    Returns:
        {map_name -> [sorted list of matching .scen file paths]}
    """
    result: Dict[str, List[str]] = {}
    for scen_type in ("even", "random"):
        pattern = os.path.join(scen_dir, f"scen-{scen_type}", "*.scen")
        for sf in sorted(glob.glob(pattern)):
            bn = os.path.splitext(os.path.basename(sf))[0]
            sep = f"-{scen_type}-"
            idx = bn.rfind(sep)
            if idx == -1:
                continue
            map_name = bn[:idx]
            if map_name in map_names:
                result.setdefault(map_name, []).append(sf)
    return result


# ---------------------------------------------------------------------------
# Worker function (runs in subprocess pool)
# ---------------------------------------------------------------------------

def _run_task(
    args_tuple: Tuple,
) -> Tuple[ScenTask, Optional[Tuple[int, int, bytes, str]]]:
    """Worker: run one (map, scen, k) task via the EECBS binary.

    Returns:
        (task, (steps, agent_num, data_bytes, label)) on success,
        (task, None) on failure or timeout.
    """
    task, eecbs_bin, time_limit, suboptimality, high_level_solver = args_tuple
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths_file = os.path.join(tmpdir, "paths.txt")
            cmd = [
                eecbs_bin,
                "-m", os.path.abspath(task.map_file),
                "-a", os.path.abspath(task.scen_file),
                "-k", str(task.agent_num),
                "-t", str(time_limit),
                "-o", "/dev/null",
                f"--outputPaths={paths_file}",
                "--suboptimality", str(suboptimality),
                "--highLevelSolver", high_level_solver,
                "--screen", "0",
            ]
            # CBS (A*) requires the exact low-level solver and no WDG heuristic
            if high_level_solver == "A*":
                cmd += ["--lowLevelSolver", "false", "--heuristics", "Zero"]
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=time_limit + 30,
            )
            if not os.path.exists(paths_file):
                return task, None
            positions = parse_eecbs_paths(paths_file)
    except Exception:
        return task, None

    if positions is None:
        return task, None

    actions = derive_actions(positions)
    pos_u8 = positions.astype(np.uint8)
    data = serialize_scenario(pos_u8, actions)
    scen_name = os.path.splitext(os.path.basename(task.scen_file))[0]
    label = f"{task.map_name}-{task.agent_num}-{scen_name}"
    return task, (int(positions.shape[0]), task.agent_num, data, label)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate MAPF training data using EECBS/CBS solver."
    )
    parser.add_argument(
        "--map_dir", default="benchmark/maps",
        help="Directory containing .map files (flat or nested).",
    )
    parser.add_argument(
        "--scen_dir", default="benchmark",
        help="Directory containing scen-even/ and scen-random/ subdirectories.",
    )
    parser.add_argument(
        "--output_dir", default="data/input_data",
        help="Root output directory for .mbin files.",
    )
    parser.add_argument(
        "--agent_counts", type=int, nargs="+", default=[16, 32, 64, 128],
        help="Agent counts to generate data for.",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--time_limit", type=int, default=30,
        help="Per-run time limit for the solver (seconds).",
    )
    parser.add_argument(
        "--suboptimality", type=float, default=1.2,
        help="Suboptimality bound (1.0 = optimal CBS).",
    )
    parser.add_argument(
        "--high_level_solver", default="EES",
        choices=["A*", "A*eps", "EES", "NEW"],
        help="High-level solver: EES=EECBS, A*=CBS.",
    )
    parser.add_argument(
        "--scenarios_per_file", type=int, default=500,
        help="Maximum number of scenarios per output .mbin file.",
    )
    parser.add_argument(
        "--eecbs_bin", default=None,
        help="Path to the eecbs binary (default: EECBS/eecbs next to this script).",
    )
    args = parser.parse_args()

    eecbs_bin = os.path.abspath(args.eecbs_bin or DEFAULT_EECBS_BIN)
    if not os.path.isfile(eecbs_bin) or not os.access(eecbs_bin, os.X_OK):
        print(f"ERROR: eecbs binary not found or not executable: {eecbs_bin}")
        print("  Build it with:")
        print(f"    cd {os.path.dirname(eecbs_bin)}")
        print("    cmake -DCMAKE_BUILD_TYPE=RELEASE .")
        print("    make")
        return 1

    # Discover map files (flat directory or nested subdirectories)
    map_files = sorted(glob.glob(os.path.join(args.map_dir, "*.map")))
    if not map_files:
        map_files = sorted(
            glob.glob(os.path.join(args.map_dir, "**/*.map"), recursive=True)
        )
    if not map_files:
        print(f"ERROR: no .map files found in {args.map_dir}")
        return 1

    map_names = {os.path.splitext(os.path.basename(f))[0]: f for f in map_files}
    scen_map = load_scen_map(args.scen_dir, set(map_names.keys()))
    if not scen_map:
        print(f"ERROR: no matching .scen files found under {args.scen_dir}")
        return 1

    # Build the full task list
    tasks: List[ScenTask] = []
    for map_name, scen_files in sorted(scen_map.items()):
        map_file = map_names[map_name]
        for sf in scen_files:
            max_agents = count_scen_entries(sf)
            for k in args.agent_counts:
                if k <= max_agents:
                    tasks.append(ScenTask(map_file, map_name, sf, k))

    total_scen = sum(len(v) for v in scen_map.values())
    print(
        f"Maps: {len(map_names)}  |  "
        f"Scen files: {total_scen}  |  "
        f"Tasks: {len(tasks)}"
    )
    print(
        f"Solver: {args.high_level_solver}  |  "
        f"suboptimality={args.suboptimality}  |  "
        f"time_limit={args.time_limit}s"
    )
    print(f"Workers: {args.workers}  |  output: {args.output_dir}")

    worker_args = [
        (t, eecbs_bin, args.time_limit, args.suboptimality, args.high_level_solver)
        for t in tasks
    ]

    scenarios_buf: Dict[Tuple[str, int], list] = defaultdict(list)
    file_idx: Dict[Tuple[str, int], int] = defaultdict(int)
    solved = failed = 0
    t0 = time.time()

    with mp.Pool(args.workers) as pool:
        for task, result in pool.imap_unordered(_run_task, worker_args, chunksize=1):
            if result is not None:
                key = (task.map_name, task.agent_num)
                scenarios_buf[key].append(result)
                solved += 1
                # Flush when buffer is full
                if len(scenarios_buf[key]) >= args.scenarios_per_file:
                    file_idx[key] += 1
                    out = os.path.join(
                        args.output_dir,
                        f"{task.map_name}-{task.agent_num}",
                        f"{task.map_name}-{task.agent_num}-{file_idx[key]}.mbin",
                    )
                    write_mbin(out, scenarios_buf[key])
                    print(
                        f"\n  Wrote {out}  ({len(scenarios_buf[key])} scenarios)"
                    )
                    scenarios_buf[key] = []
            else:
                failed += 1
            elapsed = time.time() - t0
            print(
                f"\r  solved={solved}  failed={failed}  "
                f"total={len(tasks)}  ({elapsed:.0f}s)",
                end="",
                flush=True,
            )

    # Flush remaining partial buffers
    print("\nFlushing remaining buffers...")
    for (map_name, agent_num), records in sorted(scenarios_buf.items()):
        if records:
            file_idx[(map_name, agent_num)] += 1
            out = os.path.join(
                args.output_dir,
                f"{map_name}-{agent_num}",
                f"{map_name}-{agent_num}-{file_idx[(map_name, agent_num)]}.mbin",
            )
            write_mbin(out, records)
            print(f"  Wrote {out}  ({len(records)} scenarios)")

    elapsed = time.time() - t0
    print(f"\nDone: {solved} solved, {failed} failed in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
