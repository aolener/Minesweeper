# Minesweeper RL & Parallel Solver: System Architecture Overview

This document details the formal Markov Decision Process (MDP) design, reinforcement learning algorithms, exact constraint solver, C++20 parallel chunk/halo architecture, and module responsibilities across the repository.

---

## 1. MDP Formulation (`minesweeper_env.py` & `SolverEnv`)

Minesweeper is modeled as a Partially Observable Markov Decision Process $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$.

### State Space ($\mathcal{S}$)
The base observation $s_t \in \mathbb{R}^{11 \times H \times W}$ from `MinesweeperEnv` is an 11-channel binary spatial tensor:

| Channel Index | Representation |
| :--- | :--- |
| **Channels 0–8** | One-hot indicator grids for revealed numbers `0` through `8`. |
| **Channel 9** | Binary mask for unrevealed / covered tiles (`1` = covered, including flagged tiles). |
| **Channel 10** | Binary mask for flagged tiles (`1` = flagged, `0` = unflagged). |

For **hybrid probability-aware agents** (`dqfd_logic`, `ppo_logic` with `--use_probs` enabled by default) and `HybridDQfDGuesser` in `demo.py`, `add_prob_channel` appends a **12th channel** ($12 \times H \times W$) encoding the constraint solver's per-tile mine probability $P(\text{mine})$.

### Action Space ($\mathcal{A}$) & Action Masking ($\mathcal{M}$)
* **Discrete spatial actions:** $a_t \in [0, H \cdot W - 1]$ maps to $(r, c) = (\lfloor a / W \rfloor, a \bmod W)$.
  * **Covered, unflagged tile:** Executes **Reveal** (with first-click mine relocation safety).
  * **Revealed tile ($1 \le k \le 8$):** Executes **Chord** when adjacent flag count equals $k$ and at least one adjacent unflagged covered tile exists.
* **Masked selection (`mask_q` / `masked_argmax`):** Illegal moves ($M(s, a) = 0$) are set to $-\infty$:

$$\hat{Q}(s, a) = \begin{cases} Q(s, a) & \text{if } M(s, a) = 1 \\ -\infty & \text{if } M(s, a) = 0 \end{cases}$$

### Reward Modes ($\mathcal{R}$)
* **Dense environment rewards (`MinesweeperEnv`, `reward_mode="env"`):**
  $$R_t = \begin{cases} +0.1 \cdot m & \text{if } m \text{ safe tiles are revealed} \\ -1.0 & \text{if a mine is detonated (loss)} \\ +1.0 + 0.1 \cdot m & \text{if all non-mine tiles are cleared (win)} \end{cases}$$
* **Hybrid terminal rewards (`SolverEnv`, `reward_mode="win"`):** Because deterministic logic executes all forced moves automatically, hybrid agents (`dqfd_logic`, `ppo_logic`) receive `+1.0` on terminal win and `0.0` otherwise, focusing learning strictly on surviving guesses.

---

## 2. Models, Exact Solver & RL Training (`model.py` & `train.py`)

### Fully Convolutional Networks (`MinesweeperDQN` & `MinesweeperActorCritic`)
* **`MinesweeperDQN` (`model.py`):** `6` layers of `3×3` padded convolutions (`padding=1`, `64` channels, `ReLU`) followed by a `1×1` conv head mapping `(B, C, H, W) -> (B, H*W)`. Because the network is purely convolutional, weights trained on `8 × 8` boards transfer zero-shot to arbitrary spatial patch sizes (such as `27 × 27` frontier windows in `demo.py`).
* **`MinesweeperActorCritic` (`train.py`):** Shares the same `6`-layer conv body with a `1×1` policy logit head and a board-size-invariant value head using concatenated global `(mean, max)` spatial pooling.

### Exact Constraint Solver (`MineSolver` & `SolverAgent`)
`MineSolver` extracts constraints from revealed numbers, partitions the frontier into connected components, enumerates valid assignments via pruned DFS (capped at `max_nodes = 300_000`), and convolves component solution polynomials with the global remaining mine count $\binom{U}{M - s}$ to compute exact marginal probabilities:
* `prob == 0.0`: certainly safe; `prob == 1.0`: certainly a mine.
* `SolverAgent` plays forced safe moves first and breaks ties on guesses by lowest $P(\text{mine})$ (then highest probability of revealing a `0`-cascade).

### Training Algorithms (`train.py`)
1. **Double DQN (`dqn`):** Standard `ReplayBuffer` with Huber (`smooth_l1_loss`) against Double-DQN targets:
   $$Y_t = R_{t+1} + \gamma (1 - d_t)\, Q\left(s_{t+1}, \arg\max_a \hat{Q}(s_{t+1}, a; \theta); \theta^-\right)$$
2. **DQfD (`dqfd` & Hybrid `dqfd_logic`):**
   * Pre-populates a permanent demonstration partition inside `PrioritizedNStepReplay` (`n_step = 5`, PER importance weights, 8-fold dihedral board symmetry augmentation) using `SolverAgent` rollouts, followed by demonstration pre-training and self-play.
   * Optimizes $J = J_{\text{1step}} + \lambda_n J_{\text{nstep}} + \lambda_E J_E$, where $J_E$ is a **set-valued large-margin expert loss** over `SolverAgent.expert_set` (`b.expert`) so the best acceptable solver action must beat every non-expert legal move by `margin` without penalizing ties among equally good moves.
3. **PPO (`ppo` & Hybrid `ppo_logic`):** Vectorized `SyncVectorEnv` rollouts (`16` envs × `128` steps) with masked categorical policies, GAE ($\gamma=0.99, \lambda=0.95$), and clipped surrogate updates.

---

## 3. Parallel Large-Board Architecture (`cpp/` & `demo.py`)

### C++20 Chunk & Halo Design (`cpp/`)
* **Spatial Decomposition (`constants.hpp`, `chunk.hpp`):** Boards (default `1000 × 1000`) are tiled into `25 × 25` core chunks (`CHUNK_CORE_SIZE = 25`), each padded with a `1`-cell halo (`HALO_SIZE = 1`) into a `27 × 27` local view (`CHUNK_VIEW_SIZE = 27`). Board edges are initialized to `TILE_OUT_OF_BOUNDS (-2)`.
* **Cache-Line Alignment:** `Chunk` is aligned via `alignas(CACHE_LINE_SIZE)` (`64` bytes) to prevent false sharing when worker threads mutate adjacent chunks.
* **Boundary Synchronization (`board.cpp`, `engine.cpp`):**
  * Workers acquire one `chunk.mtx` to run `CSPSolver::solve(chunk)` (Pass 1 single-point deductions, Pass 2 pairwise subset reductions for `|Δr|, |Δc| <= 2`), release the lock, and then apply moves via `Board::apply_reveal` / `Board::apply_flag`.
  * `Board::sync_cell_to_halos` mirrors revealed/flagged core updates into the halos of up to 8 adjacent chunks, and cross-boundary zero-cascades return `affected_chunks` to re-enqueue dormant neighbor chunks.
  * Because `chunk.mtx` is released between solve and apply, reveal/flag writes check `TILE_COVERED` / `!flags` idempotently, avoiding multi-lock deadlocks.
* **Work Distribution & Termination (`work_queue.hpp`):** `ActiveChunkQueue` tracks `active_workers_` alongside `queue_.empty()` so worker threads terminate only when all queues are empty and no worker is mid-cascade.

### Interactive Parallel Hybrid Demo (`demo.py`)
`ParallelBoardSimulator` visualizes a `512 × 512` board divided into `4 × 4` worker blocks (`128 × 128` each) using a 4-pass escalating pipeline:
1. **Pass 1 (`_pass1_single_point`):** Parallel single-point reveals/flags per worker block, waking cross-border clues via `_wake_adjacent_clues`.
2. **Pass 2 (`_pass2_subset_reduction`):** Pairwise overlap/subset constraint deduction (`rem_a - rem_b == len(only_a)`) across adjacent active clues, including across block boundaries.
3. **Pass 3 (`_analyze_components_csp`):** Connected-component exact backtracking (`<= 24` variables, `<= 25,000` DFS nodes) to extract forced moves and exact local mine probabilities.
4. **Pass 4 (`HybridDQfDGuesser`):** When deterministic logic stalls (or only isolated unrevealed pockets remain), loads `checkpoints/dqfd_logic_best.pt` (or fallback `dqfd_*.pt`), constructs a `27 × 27` local patch centered on the lowest-risk frontier cluster (with channel 11 local CSP probabilities), masks `prob == 1.0`, and chooses the highest-Q move. Supports **Full Solve** (flags detonated guess mines and solves to 100%) and **Strict 1-Life** (`--strict`).

---

## 4. Codebase Structure & File Responsibilities

```text
Minesweeper/
├── architecture_overview.md        # System MDP, RL, and parallel engine specs
├── README.md                       # Project summary, quickstart, and test commands
├── config.py                       # Global Config dataclass (board, network, DQN, run)
├── minesweeper_env.py              # Gymnasium MinesweeperEnv (11-ch obs, action masks, cascades)
├── model.py                        # Fully convolutional MinesweeperDQN & mask_q / masked_argmax
├── train.py                        # Multi-method RL lab (MineSolver, SolverEnv, DQN, DQfD, PPO, GUI)
├── evaluate.py                     # Deterministic evaluation CLI for 11-channel DQN checkpoints
├── demo.py                         # 512x512 parallel 4-pass CSP + Hybrid DQfD live Matplotlib demo
├── requirements.txt                # Pinned Python dependencies (gymnasium, matplotlib, numpy, torch)
├── checkpoints/                    # Saved RL model checkpoints (e.g., dqfd_logic_best.pt)
├── tests/                          # Python unittest suite
│   ├── test_env.py
│   ├── test_model.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   └── test_demo.py
├── cpp/                            # C++20 multithreaded parallel solver engine
│   ├── CMakeLists.txt
│   ├── include/
│   │   ├── constants.hpp           # Board/chunk geometry, tile sentinels, cache-line constants
│   │   ├── chunk.hpp               # alignas(64) Chunk struct with 27x27 halo view
│   │   ├── board.hpp               # Board state, chunk lookup, halo sync declarations
│   │   ├── csp_solver.hpp          # Pass 1 single-point + Pass 2 subset CSPSolver
│   │   ├── work_queue.hpp          # Thread-safe ActiveChunkQueue with idle barrier
│   │   ├── inference_stub.hpp      # IInferenceEngine, HeuristicInferenceEngine, 27x27 extractor
│   │   └── engine.hpp              # ParallelEngine orchestrator & EngineStats
│   ├── src/
│   │   ├── board.cpp               # Mine placement, first-click safety, BFS cascade, halo sync
│   │   ├── engine.cpp              # Worker loop & deterministic/guess fallback coordination
│   │   └── main.cpp                # CLI benchmark runner
│   └── tests/
│       └── test_cpp_engine.cpp     # C++ unit & end-to-end engine tests
└── .github/workflows/
    ├── tests.yaml                  # CI unittest discovery
    └── update-requirements.yaml    # Automated requirements pinning
```
