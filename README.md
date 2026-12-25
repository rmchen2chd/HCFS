# Hierarchical Coarse-to-Fine Scheduling (HCFS)

Main implementation, training records, and experimental resources for SAEV hierarchical coarse-to-fine scheduling.

## Directory Structure

- `hcfs/`：Environments, MAPPO learning variants, RCSC, charging control, traditional baselines, CCF-Basic, ROS, and training components.
- `training_records/`：99 sets of raw training records covering three scenarios, 11 learning methods, and three seeds.
- `weights/`：The day-0 initialization weights and day-40 final weights corresponding to each set, 198 files in total.
- `data/networks/`：Road networks and energy consumption calibration parameters.
- `data/inputs/`：Frozen inputs for the three formal scenarios ×2, including training and seven-day test inputs.

The inputs are processed demand, OD, vehicle initial states, and energy consumption random streams, not raw New York TLC records. Training records and weights are categorized by scenario, method, and seed.

## Obtaining Large Files

Weights and frozen inputs are managed using Git LFS. When cloning the repository, install Git LFS and run:

```bash
git lfs install
git lfs pull
```

## HCFS Training Example

Execute in the project root directory under the MASAV environment. The startup check only loads resources and models, without advancing the environment or updating the model:

```bash
python -B -u -m hcfs.training --scene siouxfalls --seed 41002 --check
```

Start 40-episode HCFS training:

```bash
python -B -u -m hcfs.training --scene siouxfalls --seed 41002 --episodes 40 \
  --output "./runs/hcfs_siouxfalls_41002_$(date +%Y%m%d_%H%M%S)"
```

The terminal prints progress every 120 scheduling steps, and weights are saved at the end of each episode. New run results are written to a separate runs/ directory, and existing directories will not be overwritten.
