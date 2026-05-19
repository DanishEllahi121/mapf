#!/usr/bin/env python
"""
并行生成离线训练数据。
Parallel offline training data generation.

用法 / Usage:
    python tools/generate_offline_data.py --config config.online.yaml --output_dir data/input_data --num_scenarios 100000 --workers 20

功能 / Features:
    - 调用 LACAM C++ 求解器生成 scenario
    - 多进程并行生成
    - 直接写入 .mbin 格式
    - 支持自定义地图和 agent 数量分布
"""

import argparse
import glob
import math
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.extensions import generate_lacam_solution_from_positions_cpp


INT32_MAX = 2_147_483_647

# Default path to the EECBS binary built from data_generation_EECBS/EECBS/
_DEFAULT_EECBS_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_generation_EECBS", "EECBS", "eecbs",
)

# Fixed agent counts per solver class
_CBS_AGENT_COUNTS   = [4, 8, 16]           # maps <= 32x32
_EECBS_AGENT_COUNTS = [4, 8, 16, 32, 64, 128]  # maps > 32x32 and <= 64x64


@dataclass
class PairConfig:
    """(地图, agent数量) 配置对"""
    map_file: str
    map_name: str
    density: int
    agent_num: int
    weight: int


@dataclass
class ScenarioData:
    """单个 scenario 的数据"""
    steps: int
    agent_num: int
    data: bytes  # 已序列化的二进制数据
    file_name: str


def extract_density_from_map_name(map_name: str) -> int:
    """从地图名称提取密度字段"""
    # Expected: maze-32-32-10-1-75-0  -> density field is 10.
    parts = map_name.split("-")
    if len(parts) < 4:
        return 0
    try:
        return int(parts[3])
    except ValueError:
        return 0


def offline_num_paths_weight(density: int, agent_num: int) -> int:
    """计算采样权重（与 MAPF_online_dataset.py 保持一致，但添加 512/1024）"""
    d = float(density)
    if agent_num == 1024:
        value = 5 + d * 0.2  # 低权重，因为很难求解
    elif agent_num == 512:
        value = 10 + d * 0.3
    elif agent_num == 256:
        value = 20 + d * 0.5
    elif agent_num == 128:
        value = 60 + d * 2.0
    elif agent_num == 96:
        value = 40 + d * 1.0
    elif agent_num == 64:
        value = 20 + d * 0.8
    elif agent_num == 32:
        value = 5 + d * 0.1
    elif agent_num == 16:
        value = 2 + d * 0.1
    else:
        return 0
    return int(math.floor(value + 0.5))


def build_pair_configs(
    map_files: Sequence[str],
    per_map_agents: Dict[str, List[int]],
) -> List[PairConfig]:
    """构建 (地图, agent数量) 配置对列表，每个地图有独立的 agent 数量列表"""
    pairs: List[PairConfig] = []
    for map_file in map_files:
        map_name = os.path.splitext(os.path.basename(map_file))[0]
        density = extract_density_from_map_name(map_name)
        for agent_num in per_map_agents.get(map_name, []):
            weight = offline_num_paths_weight(density, agent_num)
            if weight == 0:
                weight = 1  # fallback for counts not in the weight table
            pairs.append(
                    PairConfig(
                        map_file=map_file,
                        map_name=map_name,
                        density=density,
                        agent_num=int(agent_num),
                        weight=int(weight),
                    )
                )
    return pairs


def parse_scen_file(scen_file: str) -> Optional[np.ndarray]:
    """Parse a .scen file into shape (N, 4): [start_row, start_col, goal_row, goal_col].

    .scen column order: bucket map_file cols rows start_col start_row goal_col goal_row dist
    """
    rows = []
    try:
        with open(scen_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("version"):
                    continue
                parts = line.split("\t")
                if len(parts) < 8:
                    continue
                # x = col (parts[4]/[6]), y = row (parts[5]/[7])
                rows.append((
                    int(parts[5]),  # start_row
                    int(parts[4]),  # start_col
                    int(parts[7]),  # goal_row
                    int(parts[6]),  # goal_col
                ))
    except (OSError, ValueError):
        return None
    return np.array(rows, dtype=np.int64) if rows else None


def load_scen_files(
    scen_dir: str, map_names: set
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, int], Dict[str, List[str]]]:
    """Load all .scen files from scen_dir/scen-even/ and scen_dir/scen-random/.

    Returns:
        scen_data:       {map_name -> list of np.ndarray shape (num_entries, 4)}
        scen_counts:     {map_name -> number of scen files loaded for that map}
        scen_file_paths: {map_name -> list of .scen file paths (same order as scen_data)}
    """
    scen_data: Dict[str, List[np.ndarray]] = {}
    scen_counts: Dict[str, int] = {}
    scen_file_paths: Dict[str, List[str]] = {}

    for scen_type in ("even", "random"):
        pattern = os.path.join(scen_dir, f"scen-{scen_type}", "*.scen")
        for scen_file in sorted(glob.glob(pattern)):
            basename = os.path.splitext(os.path.basename(scen_file))[0]
            sep = f"-{scen_type}-"
            idx = basename.rfind(sep)
            if idx == -1:
                continue
            map_name = basename[:idx]
            if map_name not in map_names:
                continue
            arr = parse_scen_file(scen_file)
            if arr is None or len(arr) == 0:
                continue
            scen_data.setdefault(map_name, []).append(arr)
            scen_file_paths.setdefault(map_name, []).append(scen_file)

    for map_name, entries in scen_data.items():
        scen_counts[map_name] = len(entries)

    return scen_data, scen_counts, scen_file_paths


def derive_actions_from_positions(positions: np.ndarray) -> np.ndarray:
    """从位置序列推导动作序列"""
    steps, agent_num, _ = positions.shape
    actions = np.zeros((steps, agent_num), dtype=np.uint8)
    if steps <= 1:
        return actions

    delta = positions[1:] - positions[:-1]
    dx = delta[:, :, 0]
    dy = delta[:, :, 1]

    step_actions = np.zeros_like(dx, dtype=np.uint8)
    step_actions[(dx == 0) & (dy == 1)] = 1   # 右
    step_actions[(dx == 0) & (dy == -1)] = 2  # 左
    step_actions[(dx == -1) & (dy == 0)] = 3  # 上
    step_actions[(dx == 1) & (dy == 0)] = 4   # 下
    actions[:-1] = step_actions
    return actions


def parse_lacam_output(raw) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """解析 LACAM 输出为 (positions, actions, goals)"""
    if raw is None:
        return None

    if isinstance(raw, dict):
        success = raw.get("success", raw.get("ok", True))
        if not success:
            return None

        positions = None
        for key in ("positions", "agent_positions", "agent_locations", "paths", "trajectory", "solution"):
            if key in raw:
                positions = raw[key]
                break

        actions = None
        for key in ("actions", "agent_actions", "action"):
            if key in raw:
                actions = raw[key]
                break

        goals = raw.get("goals", None)

    elif isinstance(raw, (tuple, list)):
        if len(raw) == 0:
            return None
        if len(raw) >= 3 and isinstance(raw[0], (bool, np.bool_)):
            if not bool(raw[0]):
                return None
            positions = raw[1]
            actions = raw[2]
            goals = raw[3] if len(raw) >= 4 else None
        elif len(raw) >= 2:
            positions = raw[0]
            actions = raw[1]
            goals = raw[2] if len(raw) >= 3 else None
        else:
            positions = raw[0]
            actions = None
            goals = None
    else:
        positions = raw
        actions = None
        goals = None

    if positions is None:
        return None

    positions = np.asarray(positions, dtype=np.int64)
    if positions.ndim != 3 or positions.shape[2] != 2:
        return None

    steps, agent_num, _ = positions.shape
    if steps <= 0 or agent_num <= 0:
        return None

    if goals is None:
        goals = positions[-1]
    else:
        goals = np.asarray(goals, dtype=np.int64)
        if goals.ndim != 2 or goals.shape != (agent_num, 2):
            return None

    if actions is None:
        actions = derive_actions_from_positions(positions)
    else:
        actions = np.asarray(actions, dtype=np.int64)
        if actions.ndim == 3 and actions.shape[2] == 1:
            actions = actions[:, :, 0]
        if actions.ndim != 2 or actions.shape[1] != agent_num:
            return None
        if actions.shape[0] == steps - 1:
            padded = np.zeros((steps, agent_num), dtype=np.uint8)
            padded[:-1] = actions
            actions = padded
        elif actions.shape[0] != steps:
            return None

    return positions.astype(np.uint8), actions.astype(np.uint8), goals.astype(np.uint8)


def serialize_scenario(positions: np.ndarray, actions: np.ndarray) -> bytes:
    """将 scenario 序列化为 .mbin 格式的二进制数据"""
    steps, agent_num = positions.shape[:2]

    # 格式：steps(2) + agent_num(2) + [每个 timestep: positions(agent_num*2) + actions(agent_num)]
    data = bytearray()
    data.extend(struct.pack('<H', steps))
    data.extend(struct.pack('<H', agent_num))

    for t in range(steps):
        # 位置 (x, y) for each agent
        for agent_id in range(agent_num):
            data.append(positions[t, agent_id, 0])
            data.append(positions[t, agent_id, 1])
        # 动作 for each agent
        for agent_id in range(agent_num):
            data.append(actions[t, agent_id])

    return bytes(data)


def generate_one_scenario(
    pair: PairConfig,
    starts: np.ndarray,
    goals: np.ndarray,
    time_limit_sec: int,
    verbose: int,
) -> Optional[ScenarioData]:
    """生成单个 scenario，使用 .scen 文件中的显式起点/终点"""
    try:
        raw = generate_lacam_solution_from_positions_cpp(
            map_file=pair.map_file,
            starts=starts,
            goals=goals,
            time_limit_sec=int(time_limit_sec),
            verbose=int(verbose),
        )
    except (RuntimeError, ValueError):
        return None
    except Exception:
        return None

    parsed = parse_lacam_output(raw)
    if parsed is None:
        return None

    positions, actions, _goals = parsed
    if positions.shape[0] == 0 or positions.shape[1] == 0:
        return None

    data = serialize_scenario(positions, actions)
    file_name = f"{pair.map_name}-{pair.agent_num}"

    return ScenarioData(
        steps=int(positions.shape[0]),
        agent_num=int(pair.agent_num),
        data=data,
        file_name=file_name,
    )


# ---------------------------------------------------------------------------
# Solver routing helpers
# ---------------------------------------------------------------------------

def get_map_dimensions(map_file: str) -> Tuple[int, int]:
    """Read (rows, cols) from a .map file header."""
    rows = cols = 0
    try:
        with open(map_file) as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("height "):
                    rows = int(line.split()[1])
                elif line.startswith("width "):
                    cols = int(line.split()[1])
                elif line == "map":
                    break
    except (OSError, ValueError):
        pass
    return rows, cols


def classify_solver_class(rows: int, cols: int) -> str:
    """Classify a map into solver class based on dimensions only.

    CBS    — both dimensions <= 32  (agent counts: 4, 8, 16)
    EECBS  — both dimensions <= 64 and at least one > 32  (agent counts: 4, 8, 16, 32, 64, 128)
    LaCAM3 — at least one dimension > 64  (agent counts from .scen file)
    """
    if rows <= 32 and cols <= 32:
        return "cbs"
    if rows <= 64 and cols <= 64:
        return "eecbs"
    return "lacam"


def select_solver(map_rows: int, map_cols: int, agent_num: int) -> str:
    """Choose the solver based on map dimensions and agent count.

    Routing policy:
      CBS    — both dimensions <= 32  AND  agent_num <= 16
      EECBS  — both dimensions <= 64 AND  agent_num <= 128
      LaCAM3 — everything else
    """
    if map_rows <= 32 and map_cols <= 32 and agent_num <= 16:
        return "cbs"
    if map_rows <= 64 and map_cols <= 64 and agent_num <= 128:
        return "eecbs"
    return "lacam"


def _parse_eecbs_paths(paths_file: str) -> Optional[np.ndarray]:
    """Parse an EECBS --outputPaths file into shape (steps, agents, 2) [row, col].

    Line format: Agent N: (row,col)->(row,col)->...->\n
    """
    agent_paths: Dict[int, list] = {}
    try:
        with open(paths_file) as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("Agent "):
                    continue
                colon = line.index(":")
                agent_id = int(line[6:colon].strip())
                rest = line[colon + 1:].strip()
                steps = []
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
        return None

    max_steps = max(len(p) for p in agent_paths.values())
    positions = np.zeros((max_steps, n_agents, 2), dtype=np.int64)
    for aid in range(n_agents):
        path = agent_paths[aid]
        for t, (r, c) in enumerate(path):
            positions[t, aid] = [r, c]
        if len(path) < max_steps:
            positions[len(path):, aid] = positions[len(path) - 1, aid]
    return positions


def run_eecbs_task(
    map_file: str,
    scen_file: str,
    agent_num: int,
    time_limit: int,
    solver_mode: str,
    eecbs_bin: str,
) -> Optional[ScenarioData]:
    """Run EECBS or CBS as a subprocess and return ScenarioData, or None on failure."""
    suboptimality = "1.0" if solver_mode == "cbs" else "1.2"
    high_level_solver = "A*" if solver_mode == "cbs" else "EES"
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths_file = os.path.join(tmpdir, "paths.txt")
            cmd = [
                eecbs_bin,
                "-m", os.path.abspath(map_file),
                "-a", os.path.abspath(scen_file),
                "-k", str(agent_num),
                "-t", str(time_limit),
                "-o", "/dev/null",
                f"--outputPaths={paths_file}",
                "--suboptimality", suboptimality,
                "--highLevelSolver", high_level_solver,
                "--screen", "0",
            ]
            # CBS (A*) requires the exact low-level solver and no WDG heuristic
            if solver_mode == "cbs":
                cmd += ["--lowLevelSolver", "false", "--heuristics", "Zero"]
            subprocess.run(cmd, capture_output=True, timeout=time_limit + 30)
            if not os.path.exists(paths_file):
                return None
            positions = _parse_eecbs_paths(paths_file)
    except Exception:
        return None

    if positions is None:
        return None

    actions = derive_actions_from_positions(positions)
    data = serialize_scenario(positions.astype(np.uint8), actions)
    map_name = os.path.splitext(os.path.basename(map_file))[0]
    return ScenarioData(
        steps=int(positions.shape[0]),
        agent_num=agent_num,
        data=data,
        file_name=f"{map_name}-{agent_num}",
    )


def worker_process(
    worker_id: int,
    pairs: List[PairConfig],
    pair_probs: np.ndarray,
    base_seed: int,
    time_limit_sec: int,
    verbose: int,
    retry_limit: int,
    num_scenarios: int,
    result_queue: mp.Queue,
    progress_queue: mp.Queue,
    scen_data: Dict[str, List[np.ndarray]],
    scen_counts: Dict[str, int],
    scen_file_paths: Dict[str, List[str]],
    map_dims: Dict[str, Tuple[int, int]],
    eecbs_bin: str,
    eecbs_time_limit: int,
):
    """Worker 进程：根据地图大小自动选择 CBS/EECBS/LaCAM3 求解器"""
    rng = np.random.default_rng(base_seed + worker_id * 104_729)
    # Per-pair scen file counters, offset by worker_id so workers don't repeat the same entries
    pair_scen_counters: Dict[Tuple[str, int], int] = {}

    for _ in range(num_scenarios):
        success = False
        for _ in range(retry_limit):
            pair_idx = int(rng.choice(len(pairs), p=pair_probs))
            pair = pairs[pair_idx]

            scen_path_list = scen_file_paths.get(pair.map_name)
            if not scen_path_list:
                continue

            key = (pair.map_name, pair.agent_num)
            count = pair_scen_counters.get(key, worker_id)
            scen_file_idx = count % scen_counts[pair.map_name]
            pair_scen_counters[key] = count + 1

            # Route to the appropriate solver based on map size and agent count
            rows, cols = map_dims.get(pair.map_name, (0, 0))
            solver = select_solver(rows, cols, pair.agent_num)

            if solver in ("cbs", "eecbs") and eecbs_bin:
                scenario = run_eecbs_task(
                    pair.map_file,
                    scen_path_list[scen_file_idx],
                    pair.agent_num,
                    eecbs_time_limit,
                    solver,
                    eecbs_bin,
                )
            else:
                entries_list = scen_data.get(pair.map_name)
                if not entries_list:
                    continue
                entries = entries_list[scen_file_idx]  # shape (N, 4)
                n = len(entries)
                if n == 0:
                    continue
                # Take agent_num entries, cycling if the scen file has fewer
                idx = np.arange(pair.agent_num) % n
                selected = entries[idx]
                starts = np.ascontiguousarray(selected[:, :2])  # [row, col]
                goals  = np.ascontiguousarray(selected[:, 2:])  # [row, col]
                scenario = generate_one_scenario(pair, starts, goals, time_limit_sec, verbose)
            if scenario is not None:
                result_queue.put((pair.map_name, pair.agent_num, scenario))
                progress_queue.put(1)
                success = True
                break

        if not success:
            progress_queue.put(0)  # 失败


def write_mbin_file(output_path: str, scenarios: List[ScenarioData]):
    """写入 .mbin 文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "wb") as f:
        # 文件头部 (16字节)
        num_scenarios = len(scenarios)
        f.write(struct.pack('<I', num_scenarios))
        f.write(b'\x00' * 12)  # 预留空间

        # 计算偏移量
        header_size = 16
        index_table_size = num_scenarios * 272  # 每个索引 272 字节
        data_start_offset = header_size + index_table_size

        # 写入索引表
        current_offset = data_start_offset
        for scenario in scenarios:
            data_size = len(scenario.data)
            f.write(struct.pack('<Q', current_offset))  # offset (8 bytes)
            f.write(struct.pack('<I', data_size))       # data_size (4 bytes)
            f.write(struct.pack('<H', scenario.steps))  # steps (2 bytes)
            f.write(struct.pack('<H', scenario.agent_num))  # agent_num (2 bytes)

            # 文件名 (256 bytes)
            file_name_bytes = scenario.file_name.encode('utf-8')[:255]
            f.write(file_name_bytes + b'\x00' * (256 - len(file_name_bytes)))

            current_offset += data_size

        # 写入 scenario 数据
        for scenario in scenarios:
            f.write(scenario.data)


def main():
    parser = argparse.ArgumentParser(description="并行生成离线训练数据")
    parser.add_argument("--config", default="config.online.yaml", help="配置文件路径")
    parser.add_argument("--output_dir", default="data/input_data", help="输出目录")
    parser.add_argument("--num_scenarios", type=int, default=100000, help="生成的 scenario 总数")
    parser.add_argument("--workers", type=int, default=20, help="并行 worker 数量")
    parser.add_argument("--time_limit", type=int, default=5, help="LACAM 求解时间限制（秒）")
    parser.add_argument("--retry_limit", type=int, default=3, help="每个 scenario 的重试次数")
    parser.add_argument("--seed", type=int, default=1919180, help="随机种子")
    parser.add_argument("--map_pattern", default="data/map_files/maze-*/*.map",
                        help="地图文件匹配模式")
    parser.add_argument("--scenarios_per_file", type=int, default=1000,
                        help="每个 .mbin 文件包含的 scenario 数量")
    parser.add_argument("--scen_dir", default="benchmark",
                        help="包含 scen-even/ 和 scen-random/ 子目录的基准场景目录")
    parser.add_argument("--eecbs_bin", default=None,
                        help="EECBS/CBS 二进制路径（默认自动检测 data_generation_EECBS/EECBS/eecbs）")
    parser.add_argument("--eecbs_time_limit", type=int, default=30,
                        help="EECBS/CBS 求解时间限制（秒，默认 30）")
    args = parser.parse_args()

    # 解析 EECBS 二进制路径
    eecbs_bin = os.path.abspath(args.eecbs_bin or _DEFAULT_EECBS_BIN)
    if not os.path.isfile(eecbs_bin) or not os.access(eecbs_bin, os.X_OK):
        print(f"⚠  EECBS 二进制未找到: {eecbs_bin}")
        print("   CBS/EECBS 任务将回退至 LaCAM3")
        eecbs_bin = ""
    else:
        print(f"✓ EECBS/CBS 二进制: {eecbs_bin}")

    # 加载地图文件
    map_files = sorted(glob.glob(args.map_pattern))
    if not map_files:
        print(f"❌ 未找到地图文件: {args.map_pattern}")
        return 1

    # 预计算地图尺寸（供求解器路由使用）
    map_dims: Dict[str, Tuple[int, int]] = {
        os.path.splitext(os.path.basename(mf))[0]: get_map_dimensions(mf)
        for mf in map_files
    }

    print(f"✓ 找到 {len(map_files)} 个地图文件")

    # 加载 .scen 文件（需要在构建配置对之前加载，以便确定 LaCAM 地图的 agent 数量）
    all_map_names = {os.path.splitext(os.path.basename(mf))[0] for mf in map_files}
    scen_data, scen_counts, scen_file_paths = load_scen_files(args.scen_dir, all_map_names)
    if not scen_data:
        print(f"❌ 在 {args.scen_dir} 中未找到匹配的 .scen 文件")
        return 1

    # 按求解器类型分类地图，并确定每个地图的 agent 数量
    # CBS:    两维 <= 32  → agent 数量: 4, 8, 16
    # EECBS:  两维 <= 64（至少一维 > 32）→ agent 数量: 4, 8, 16, 32, 64, 128
    # LaCAM3: 至少一维 > 64 → agent 数量来自 .scen 文件
    per_map_agents: Dict[str, List[int]] = {}
    solver_class_counts = {"cbs": 0, "eecbs": 0, "lacam": 0}
    for map_name, (rows, cols) in map_dims.items():
        if map_name not in scen_data:
            continue
        cls = classify_solver_class(rows, cols)
        solver_class_counts[cls] += 1
        if cls == "cbs":
            per_map_agents[map_name] = _CBS_AGENT_COUNTS
        elif cls == "eecbs":
            per_map_agents[map_name] = _EECBS_AGENT_COUNTS
        else:  # lacam — use however many agents are in the first scen file
            n_agents = len(scen_data[map_name][0])
            per_map_agents[map_name] = [n_agents]

    print(
        f"✓ 地图分类: CBS={solver_class_counts['cbs']}, "
        f"EECBS={solver_class_counts['eecbs']}, "
        f"LaCAM3={solver_class_counts['lacam']}"
    )

    # 构建配置对
    pairs = build_pair_configs(map_files, per_map_agents)
    if not pairs:
        print("❌ 没有有效的 (地图, agent数量) 配置对")
        return 1

    # 过滤掉没有 scen 文件的配置对
    pairs = [p for p in pairs if p.map_name in scen_data]
    if not pairs:
        print("❌ 过滤后没有有效的配置对（检查地图名称是否与 .scen 文件匹配）")
        return 1

    weights = np.array([pair.weight for pair in pairs], dtype=np.float64)
    pair_probs = weights / weights.sum()

    maps_with_scen = sorted(scen_data.keys())
    total_scen_files = sum(scen_counts.values())
    print(f"✓ 加载了 {total_scen_files} 个 .scen 文件，覆盖 {len(maps_with_scen)} 个地图")
    print(f"✓ 构建了 {len(pairs)} 个配置对")

    if eecbs_bin:
        pair_solver_counts = {"cbs": 0, "eecbs": 0, "lacam": 0}
        for p in pairs:
            r, c = map_dims.get(p.map_name, (0, 0))
            pair_solver_counts[select_solver(r, c, p.agent_num)] += 1
        print(
            f"✓ 求解器路由: CBS={pair_solver_counts['cbs']} 对, "
            f"EECBS={pair_solver_counts['eecbs']} 对, "
            f"LaCAM3={pair_solver_counts['lacam']} 对"
        )

    # 创建队列
    result_queue = mp.Queue(maxsize=args.workers * 10)
    progress_queue = mp.Queue()

    # 启动 worker 进程
    scenarios_per_worker = args.num_scenarios // args.workers
    processes = []

    print(f"\n🚀 启动 {args.workers} 个 worker 进程...")
    for worker_id in range(args.workers):
        p = mp.Process(
            target=worker_process,
            args=(
                worker_id,
                pairs,
                pair_probs,
                args.seed,
                args.time_limit,
                0,  # verbose
                args.retry_limit,
                scenarios_per_worker,
                result_queue,
                progress_queue,
                scen_data,
                scen_counts,
                scen_file_paths,
                map_dims,
                eecbs_bin,
                args.eecbs_time_limit,
            ),
            daemon=True,
        )
        p.start()
        processes.append(p)

    # 收集结果并写入文件
    scenarios_by_group: Dict[Tuple[str, int], List[ScenarioData]] = defaultdict(list)
    total_generated = 0
    total_failed = 0
    start_time = time.time()

    print(f"📊 生成进度:")

    while total_generated + total_failed < args.num_scenarios:
        # 处理进度更新
        try:
            success = progress_queue.get(timeout=0.1)
            if success:
                total_generated += 1
            else:
                total_failed += 1

            if (total_generated + total_failed) % 100 == 0:
                elapsed = time.time() - start_time
                rate = total_generated / elapsed if elapsed > 0 else 0
                eta = (args.num_scenarios - total_generated) / rate if rate > 0 else 0
                print(f"\r  生成: {total_generated}/{args.num_scenarios} "
                      f"({100*total_generated/args.num_scenarios:.1f}%), "
                      f"失败: {total_failed}, "
                      f"速率: {rate:.1f} scenarios/s, "
                      f"ETA: {eta/60:.1f} min", end="", flush=True)
        except:
            pass

        # 处理结果
        try:
            map_name, agent_num, scenario = result_queue.get_nowait()
            key = (map_name, agent_num)
            scenarios_by_group[key].append(scenario)

            # 如果达到文件大小限制，写入文件
            if len(scenarios_by_group[key]) >= args.scenarios_per_file:
                output_path = os.path.join(
                    args.output_dir,
                    f"{map_name}-{agent_num}",
                    f"{map_name}-{agent_num}-{len(scenarios_by_group[key])}.mbin"
                )
                write_mbin_file(output_path, scenarios_by_group[key])
                print(f"\n  ✓ 写入 {output_path} ({len(scenarios_by_group[key])} scenarios)")
                scenarios_by_group[key] = []
        except:
            pass

    # 等待所有进程结束
    for p in processes:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()

    # 写入剩余的 scenario
    print(f"\n\n📝 写入剩余数据...")
    for (map_name, agent_num), scenarios in scenarios_by_group.items():
        if scenarios:
            output_path = os.path.join(
                args.output_dir,
                f"{map_name}-{agent_num}",
                f"{map_name}-{agent_num}-final.mbin"
            )
            write_mbin_file(output_path, scenarios)
            print(f"  ✓ 写入 {output_path} ({len(scenarios)} scenarios)")

    elapsed = time.time() - start_time
    print(f"\n✅ 完成！")
    print(f"  总生成: {total_generated} scenarios")
    print(f"  总失败: {total_failed} scenarios")
    print(f"  总耗时: {elapsed/60:.1f} 分钟")
    print(f"  平均速率: {total_generated/elapsed:.1f} scenarios/s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
