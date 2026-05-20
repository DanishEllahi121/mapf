# RAILGUN — Usage Guide

Full workflow for adding maps, generating training data, and training the model offline.

---

## Overview

```
Step 1 — Add maps + scen files  →  data/map_files/  +  benchmark/scen-{even,random}/
Step 2 — Precompute distance maps  →  data/distance_maps/
Step 3 — Generate offline training data  →  data/input_data/
Step 4 — Train  →  runs/
```

---

## Step 1 — Add Maps and Scenario Files

### Map files

Place each map in its own subfolder:

```
data/map_files/
    <map-name>/
        <map-name>.map
```

Example:
```
data/map_files/empty-16-16/empty-16-16.map
data/map_files/maze-32-32-4/maze-32-32-4.map
```

The `.map` file format (MovingAI benchmark format):
```
type octile
height 16
width 16
map
@@@@@@@@@@@@@@@@
@..............@
...
```

### Scenario files

Scenario files define start/goal pairs for agents. Place them in:

```
benchmark/
    scen-even/
        <map-name>-even-1.scen
        <map-name>-even-2.scen
        ...
    scen-random/
        <map-name>-random-1.scen
        <map-name>-random-2.scen
        ...
```

- `scen-even` — agents placed on a uniform grid (good coverage)
- `scen-random` — agents placed randomly (more variety)

Both types are loaded automatically. Having more `.scen` files per map = more diverse training data.

You can download pre-made maps and scen files from the [MovingAI benchmark](https://movingai.com/benchmarks/).

The `.scen` file format:
```
version 1
<bucket>  <map_path>  <cols>  <rows>  <start_col>  <start_row>  <goal_col>  <goal_row>  <dist>
```

---

## Step 2 — Precompute Distance Maps

Distance maps are required by the model for feature computation. Run once after adding new maps.

```bash
python3 -m tools.precompute_distance_maps data/map_files
```

Output goes to `data/distance_maps/<map-name>/<map-name>.pkl`.

**Re-run whenever you add new maps.** Existing maps are skipped automatically.

---

## Step 3 — Generate Offline Training Data

```bash
python3 tools/generate_offline_data.py \
    --map_pattern "data/map_files/**/*.map" \
    --scen_dir    benchmark \
    --output_dir  data/input_data \
    --workers     16 \
    --num_scenarios 999999999
```

Press **Ctrl+C** to stop. All buffered data is flushed to disk on exit.

Output: `data/input_data/<map-name>-<agent_count>/<map-name>-<agent_count>-<N>.mbin`

### Solver routing (automatic)

The script picks the best solver based on map size:

| Map size | Solver | Default agent counts |
|---|---|---|
| ≤ 32×32 | CBS (exact) | 4, 8, 16 |
| ≤ 64×64 (but > 32) | EECBS (suboptimal) | 4, 8, 16, 32, 64, 128 |
| > 64 on either dim | LaCAM3 (scalable) | from .scen file |

### All parameters

| Flag | Default | Description |
|---|---|---|
| `--map_pattern` | `data/map_files/maze-*/*.map` | Glob pattern to select which maps to use. Use `"data/map_files/**/*.map"` for all maps. |
| `--scen_dir` | `benchmark` | Directory containing `scen-even/` and `scen-random/` subdirectories. |
| `--output_dir` | `data/input_data` | Where to write `.mbin` output files. |
| `--num_scenarios` | `100000` | Total solver attempts before stopping. Set to `999999999` to run until Ctrl+C. |
| `--workers` | `20` | Number of parallel worker processes. Set to your CPU core count. |
| `--time_limit` | `5` | Time limit in seconds for LaCAM3 solver per scenario. |
| `--eecbs_time_limit` | `30` | Time limit in seconds for CBS/EECBS solver per scenario. |
| `--retry_limit` | `3` | How many times to retry a failed (map, agent_count) pair before counting it as a failure. |
| `--scenarios_per_file` | `1000` | How many scenarios to pack into a single `.mbin` file before starting a new one. |
| `--agent_counts` | _(auto)_ | Override agent counts for all maps. E.g. `--agent_counts 16 32 64 128`. Bypasses the automatic per-map routing. |
| `--eecbs_bin` | _(auto-detect)_ | Path to the EECBS binary. Auto-detected at `data_generation_EECBS/EECBS/eecbs`. |
| `--seed` | `1919180` | Random seed for reproducibility. |

### Examples

**All maps, automatic agent counts:**
```bash
python3 tools/generate_offline_data.py \
    --map_pattern "data/map_files/**/*.map" \
    --scen_dir benchmark \
    --output_dir data/input_data \
    --workers 16 \
    --num_scenarios 999999999
```

**Only maze maps, specific agent counts:**
```bash
python3 tools/generate_offline_data.py \
    --map_pattern "data/map_files/maze-*/*.map" \
    --scen_dir benchmark \
    --output_dir data/input_data \
    --workers 16 \
    --agent_counts 16 32 64 96 128 256 512 1024 \
    --scenarios_per_file 500 \
    --num_scenarios 999999999
```

**Quick test (small run to verify pipeline):**
```bash
python3 tools/generate_offline_data.py \
    --map_pattern "data/map_files/**/*.map" \
    --scen_dir benchmark \
    --output_dir data/input_data \
    --workers 4 \
    --num_scenarios 500
```

---

## Step 4 — Train

```bash
python3 train.py --config config.offline.yaml
```

### Key config parameters (`config.offline.yaml`)

| Parameter | Description |
|---|---|
| `dataset_path` | Root directory of `.mbin` training data. |
| `val_dataset_path` | Validation data directory. `null` = reuse `dataset_path`. |
| `sample_data_path` | List of `.mbin` files used for inference tests during training. Update this to point to a file that was actually generated. |
| `offline_total_steps` | Total training steps (step-based mode). Set to `0` to use epoch-based mode instead. |
| `offline_eval_interval_steps` | Run validation every N steps. |
| `offline_save_interval_steps` | Save a checkpoint every N steps. |
| `batch_size` | Training batch size. |
| `learning_rate` | Initial learning rate. |
| `first_layer_channels` | Main model size knob. Larger = more capacity but slower. |
| `model_path` | Path to a checkpoint to resume from. `null` = train from scratch. |
| `model` | `unet` or `cnn`. |

### Before training — update `sample_data_path`

The config references a sample `.mbin` file for inference tests. After generating data, update it to point to a real file:

```yaml
sample_data_path:
  - data/input_data/empty-16-16-16/empty-16-16-16-final.mbin
```

---

## Full workflow summary

```bash
# 1. Add maps to data/map_files/<name>/<name>.map
# 2. Add scen files to benchmark/scen-even/ and benchmark/scen-random/

# 3. Precompute distance maps
python3 -m tools.precompute_distance_maps data/map_files

# 4. Generate training data (Ctrl+C to stop)
python3 tools/generate_offline_data.py \
    --map_pattern "data/map_files/**/*.map" \
    --scen_dir benchmark \
    --output_dir data/input_data \
    --workers 16 \
    --num_scenarios 999999999

# 5. Update sample_data_path in config.offline.yaml to a generated .mbin file

# 6. Train
python3 train.py --config config.offline.yaml
```
