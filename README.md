# Minesweeper RL & Parallel Solver

A hybrid Minesweeper engine combining **Deep Reinforcement Learning** (Double DQN, DQfD, PPO, and solver-in-the-loop hybrid agents) with a **multithreaded C++20 parallel chunk solver** and an **interactive `512 × 512` live visualizer demo**.

For full technical details on the MDP formulation, loss functions, boundary/halo synchronization, and module layout, see [architecture_overview.md](architecture_overview.md).

## Key Components

- **RL Comparison Lab (`train.py`):** Side-by-side training and live comparison across `solver`, `solver_random`, `dqn`, `dqfd`, `dqfd_logic`, `ppo`, and `ppo_logic`, with an exact constraint solver (`MineSolver`) and interactive evaluation window.
- **Interactive Hybrid Demo (`demo.py`):** Visualizes a `512 × 512` board partitioned into `4 × 4` worker blocks (`128 × 128` each) using a 4-pass escalating solver (single-point logic, coupled subset/overlap reduction, bounded exact component CSP, and zero-shot `27 × 27` `HybridDQfDGuesser` patch inference from `checkpoints/dqfd_logic_best.pt`).
- **C++20 Parallel Engine (`cpp/`):** Cache-line aligned (`alignas(64)`) `25 × 25` chunk cores with `1`-cell halos (`27 × 27` views), thread-safe `ActiveChunkQueue` work distribution, cross-boundary zero-cascades, and single-point + subset `CSPSolver`.

## Quickstart

### 1. Python Environment (Python 3.12)
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Interactive Parallel Hybrid Demo
```bash
# Live 512x512 GUI (auto-loads checkpoints/dqfd_logic_best.pt if present)
python demo.py

# Strict 1-life mode (halt on first mine hit) or headless benchmark
python demo.py --strict
python demo.py --headless --size 512 --blocks 4 --density 0.18
```

### 3. Train & Compare RL Agents
```bash
# Train all methods with the live comparison window
python train.py

# Train specific methods headlessly
python train.py --methods solver,dqn,dqfd_logic,ppo_logic --total_steps 200000 --no-viz

# Replay saved checkpoints alongside the exact solver
python train.py --replay checkpoints/dqfd_logic_best.pt solver
```
For standalone 11-channel DQN evaluation:
```bash
python evaluate.py --checkpoint checkpoints/<dqn_checkpoint>.pt --episodes 1000
```

### 4. Build & Run the C++20 Parallel Engine
```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build --config Release

# Run benchmark: <width> <height> <mines> <workers>
./cpp/build/minesweeper_solver 1000 1000 200000 4
```

## Testing

```bash
# Python unit test suite (environment, model, training, evaluation, demo)
python -m unittest discover -s tests -p "test_*.py" -v

# C++ parallel engine tests (via CMake/CTest or built executable)
ctest --test-dir cpp/build --output-on-failure
```

## Repository Setup (GitHub)

Clone via SSH or HTTPS (using a GitHub Personal Access Token with `repo` scope):
```bash
git clone git@github.com:aolener/Minesweeper.git
```
