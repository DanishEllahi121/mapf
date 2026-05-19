# CHANGELOG — RAILGUN-main

All significant changes made to the project are documented here.

---

## [Unreleased] — 2026-05-19

### Summary of changes across this multi-session effort

---

### 1. Benchmark Maps — `data/map_files/`

**What was done:**  
Copied all 20 benchmark `.map` files from `benchmark/maps/` into a new
`data/map_files/<name>/<name>.map` directory structure.  
This is required by `tools/cached_distance_reader.py`, which derives distance-map
paths by looking for a `map_files` component in the path.

**Maps added:**

| Map | Size |
|-----|------|
| `empty-8-8` | 8 × 8 |
| `empty-16-16` | 16 × 16 |
| `empty-32-32` | 32 × 32 |
| `empty-48-48` | 48 × 48 |
| `maze-32-32-2` | 32 × 32 |
| `maze-32-32-4` | 32 × 32 |
| `maze-128-128-1` | 128 × 128 |
| `maze-128-128-2` | 128 × 128 |
| `maze-128-128-10` | 128 × 128 |
| `random-32-32-10` | 32 × 32 |
| `random-32-32-20` | 32 × 32 |
| `random-64-64-10` | 64 × 64 |
| `random-64-64-20` | 64 × 64 |
| `room-32-32-4` | 32 × 32 |
| `room-64-64-8` | 64 × 64 |
| `room-64-64-16` | 64 × 64 |
| `warehouse-10-20-10-2-1` | large |
| `warehouse-10-20-10-2-2` | large |
| `warehouse-20-40-10-2-1` | large |
| `warehouse-20-40-10-2-2` | large |

**Config updated:** `config.online.yaml` — `train_map_path` set to `data/map_files`.

---

### 2. EECBS Solver — `data_generation_EECBS/EECBS/`

**What was done:**  
Cloned and built [EECBS](https://github.com/Jiaoyang-Li/EECBS) from source on macOS arm64.

**Build fix applied** (`data_generation_EECBS/EECBS/CMakeLists.txt`):  
Removed `system` from `find_package(Boost ...)` — Boost ≥ 1.69 ships `boost_system`
as a header-only library with no compiled component.

```diff
- find_package(Boost REQUIRED COMPONENTS program_options system filesystem)
+ find_package(Boost REQUIRED COMPONENTS program_options filesystem)
```

**Build commands:**
```bash
cd data_generation_EECBS/EECBS
cmake -DCMAKE_BUILD_TYPE=RELEASE -DCMAKE_POLICY_VERSION_MINIMUM=3.5 .
make
```

**Prerequisites:**
```bash
brew install boost   # tested with 1.90.0
```

---

### 3. CBS Segfault Fix

**Problem:**  
Running the EECBS binary with `--highLevelSolver "A*"` (CBS mode) caused a
segmentation fault on macOS arm64.

**Root cause:**  
The binary defaults to `--lowLevelSolver true`, which enables the suboptimal FOCAL
low-level search. This is designed for EECBS and is incompatible with CBS's exact
A* high-level search, causing a memory error at runtime.

**Fix applied** in both `tools/generate_offline_data.py` and
`data_generation_EECBS/generate_data.py`:  
When invoking CBS mode, two extra flags are appended:

```
--lowLevelSolver false   # use exact A* in the low level
--heuristics Zero        # disable WDG (requires suboptimal low-level)
```

---

### 4. New script — `data_generation_EECBS/generate_data.py`

**Purpose:**  
Standalone script that invokes the EECBS binary for a given set of maps and
scenario files, then converts the output paths to `.mbin` format identical to
what `tools/generate_offline_data.py` produces.

**Key features:**
- Supports both EECBS (`--high_level_solver EES`) and CBS (`--high_level_solver A*`)
- Multiprocessing worker pool
- Automatic path→action encoding (0=stay, 1=right, 2=left, 3=up, 4=down)
- Writes `.mbin` files with correct header, index table, and data blobs

**Usage:**
```bash
# EECBS mode (suboptimal, fast)
python data_generation_EECBS/generate_data.py \
    --map_dir    data/map_files \
    --scen_dir   benchmark \
    --output_dir data/input_data \
    --agent_counts 16 32 64 128 \
    --workers 8 \
    --time_limit 30 \
    --suboptimality 1.2 \
    --high_level_solver EES

# CBS mode (optimal, slower)
python data_generation_EECBS/generate_data.py \
    --map_dir    data/map_files \
    --scen_dir   benchmark \
    --output_dir data/input_data \
    --agent_counts 4 8 16 \
    --workers 4 \
    --time_limit 60 \
    --suboptimality 1.0 \
    --high_level_solver "A*"
```

**All CLI flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--map_dir` | *(required)* | Directory containing map files |
| `--scen_dir` | *(required)* | Directory with `scen-even/` and `scen-random/` subdirectories |
| `--output_dir` | *(required)* | Root output directory for `.mbin` files |
| `--agent_counts` | `[16, 32, 64]` | Agent counts to generate data for |
| `--workers` | `4` | Number of parallel worker processes |
| `--time_limit` | `30` | Per-instance solver time limit (seconds) |
| `--suboptimality` | `1.2` | EECBS suboptimality bound (1.0 = optimal/CBS) |
| `--high_level_solver` | `EES` | `EES` (EECBS) or `A*` (CBS) |
| `--scenarios_per_file` | `1000` | Scenarios per output `.mbin` file |
| `--eecbs_bin` | auto-detect | Path to the `eecbs` binary |

**Output structure:**
```
{output_dir}/
  {map_name}-{agent_num}/
    {map_name}-{agent_num}-1.mbin
    {map_name}-{agent_num}-2.mbin
    ...
```

---

### 5. New script — `data_generation_CBS/generate_data.py`

**Purpose:**  
Thin wrapper around `data_generation_EECBS/generate_data.py` that injects CBS
defaults (`--suboptimality 1.0 --high_level_solver A*`) so CBS data generation
has its own entry point.

**Usage:**
```bash
python data_generation_CBS/generate_data.py \
    --map_dir    data/map_files \
    --scen_dir   benchmark \
    --output_dir data/input_data \
    --agent_counts 4 8 16 \
    --workers 4 \
    --time_limit 60
```

Accepts all the same flags as `data_generation_EECBS/generate_data.py`.

---

### 6. Unified solver routing — `tools/generate_offline_data.py`

**What was done:**  
Extended the main data-generation script with automatic solver selection based on
map dimensions and agent count. The routing policy is:

| Map size | Agent counts | Solver |
|----------|-------------|--------|
| both dims ≤ 32 | 4, 8, 16 | CBS (optimal) |
| both dims ≤ 64 (at least one > 32) | 4, 8, 16, 32, 64, 128 | EECBS (1.2-suboptimal) |
| at least one dim > 64 | from `.scen` file | LaCAM3 |

**New functions added:**

- `get_map_dimensions(map_file)` — reads `height`/`width` from `.map` header
- `classify_solver_class(rows, cols)` — classifies map into `"cbs"`, `"eecbs"`, or `"lacam"` by dimensions only
- `select_solver(rows, cols, agent_num)` — full runtime routing including agent count
- `_parse_eecbs_paths(paths_file)` — parses EECBS `--outputPaths` file into `(steps, agents, 2)` array
- `run_eecbs_task(map_file, scen_file, agent_num, time_limit, solver_mode, eecbs_bin)` — runs EECBS/CBS subprocess and returns `ScenarioData`

**Modified:**

- `build_pair_configs()` — now takes `Dict[str, List[int]]` (per-map agent counts) instead of a flat list
- `load_scen_files()` — returns a 3-tuple including `scen_file_paths` for EECBS tasks
- `worker_process()` — routes each task to CBS, EECBS, or LaCAM3; has 4 new params
- `main()` — removes `--agent_counts` CLI flag; loads scen files before building pairs; computes per-map agent counts automatically; adds `--eecbs_bin` and `--eecbs_time_limit` flags

**New CLI flags for `tools/generate_offline_data.py`:**

| Flag | Default | Description |
|------|---------|-------------|
| `--eecbs_bin` | auto-detect | Path to `eecbs` binary |
| `--eecbs_time_limit` | `30` | Time limit for CBS/EECBS tasks (seconds) |

(`--agent_counts` has been removed; counts are now fixed per solver class.)

---

## Usage — Generating Training Data

### Full workflow (replaces original README steps 2–4)

The original workflow used `gen_mapfile.sh` (step 2) which only generated
procedural maze maps. That step is now **replaced** by the benchmark maps already
placed in `data/map_files/`. The rest of the pipeline is unchanged.

```
Original:  gen_mapfile.sh  →  precompute_distance_maps  →  generate_offline_data.py
New:       (maps already in data/map_files/)
                            ↓
                  precompute_distance_maps  →  generate_offline_data.py
```

#### Step 1 — Build C++ tools and extensions (unchanged from README)

```bash
cd tools
bash build.sh build
cd ..
```

#### Step 2 — Build the EECBS solver (new)

Only needed once. Requires Boost (`brew install boost` on macOS).

```bash
cd data_generation_EECBS/EECBS
cmake -DCMAKE_BUILD_TYPE=RELEASE -DCMAKE_POLICY_VERSION_MINIMUM=3.5 .
make
cd ../..
```

#### Step 3 — Precompute distance maps (unchanged from README)

`precompute_distance_maps.py` requires no changes. It derives output paths by
replacing `map_files` with `distance_maps` in the input path, so
`data/map_files/<name>/<name>.map` → `data/distance_maps/<name>/<name>.pkl`,
which is exactly what `tools/cached_distance_reader.py` expects.

```bash
python -m tools.precompute_distance_maps data/map_files
```

Expected output: distance maps under `data/distance_maps/`.

#### Step 4 — Generate training data (updated)

The unified script now auto-selects CBS / EECBS / LaCAM3 per map. The
`--agent_counts` flag has been removed; counts are fixed per solver class.

```bash
python tools/generate_offline_data.py \
    --map_pattern "data/map_files/**/*.map" \
    --scen_dir    benchmark \
    --output_dir  data/input_data \
    --num_scenarios 100000 \
    --workers 16 \
    --time_limit 5 \
    --eecbs_time_limit 30
```

Expected output: `.mbin` files under `data/input_data/`.

---

### Standalone CBS generation (small maps, optimal)

```bash
python data_generation_CBS/generate_data.py \
    --map_dir    data/map_files \
    --scen_dir   benchmark \
    --output_dir data/input_data \
    --agent_counts 4 8 16 \
    --workers 8 \
    --time_limit 60
```

### Standalone EECBS generation (medium maps, near-optimal)

```bash
python data_generation_EECBS/generate_data.py \
    --map_dir    data/map_files \
    --scen_dir   benchmark \
    --output_dir data/input_data \
    --agent_counts 4 8 16 32 64 128 \
    --workers 8 \
    --time_limit 30 \
    --suboptimality 1.2
```

---

## File Inventory of Changed/Created Files

| File | Status | Description |
|------|--------|-------------|
| `data/map_files/*/` | **Created** | 20 benchmark maps in distance-map-compatible layout |
| `data_generation_EECBS/EECBS/` | **Created** | EECBS solver built from source |
| `data_generation_EECBS/EECBS/CMakeLists.txt` | **Modified** | Removed `boost_system` component |
| `data_generation_EECBS/generate_data.py` | **Created** | EECBS/CBS standalone data generator |
| `data_generation_CBS/generate_data.py` | **Created** | CBS wrapper (calls EECBS script with CBS defaults) |
| `tools/generate_offline_data.py` | **Modified** | Auto solver routing, per-map agent counts, CBS/EECBS subprocess support |
| `config.online.yaml` | **Modified** | `train_map_path` updated to `data/map_files` |
