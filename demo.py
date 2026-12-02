"""Interactive Parallel Minesweeper Live Visualizer Demo (Hybrid CSP + DQfD).

Replicates and extends the visual interface from MinesweeperDemoImage.jpg:
  * 512 x 512 board divided into 4x4 worker blocks (128x128 each).
  * Color-coded worker block clusters with cross-boundary frontier cascades.
  * Coral dots for flagged mines, active-clue highlights, and crimson markers for
    mine hits on forced guesses.
  * Hybrid solving pipeline per parallel step:
      1. Pass 1: Single-point deterministic rules (1A safe reveal, 1B mine flag)
         across every worker block.
      2. Pass 2: Coupled subset / overlap constraint reduction across nearby clues
         (including cross-block boundaries).
      3. Pass 3: Local connected-component exact CSP enumeration for stalled
         frontiers to extract forced moves and exact local mine probabilities.
      4. Pass 4: Forced-guess resolution using a trained DQfD / Hybrid DQfD
         Q-network (from checkpoints/dqfd_logic_*.pt or checkpoints/dqfd_*.pt)
         over a local 27x27 patch, falling back to minimum-risk CSP probability
         if no checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from collections import defaultdict, deque

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyBboxPatch
from matplotlib.widgets import Button

from config import Config
from model import MinesweeperDQN, mask_q

# -----------------------------------------------------------------------------
# Color Palette matching MinesweeperDemoImage.jpg
# -----------------------------------------------------------------------------
BG_COLOR = "#070b12"         # Deep dark canvas background
CARD_BG = "#0d1322"          # Dark blue-gray card fill
CARD_BORDER = "#1b253b"      # Subtle card outline
GRID_LINE = "#1f293d"        # Subtle block boundary lines
TEXT_MUTED = "#64748b"       # Muted gray label
TEXT_LIGHT = "#94a3b8"       # Light gray text
TEXT_WHITE = "#f8fafc"       # Crisp white
ACCENT_CYAN = "#38bdf8"      # Teal/cyan progress fill
ACCENT_GREEN = "#4ade80"     # Solved status highlight
MINE_CORAL = "#f87171"       # Coral red for flagged mines
DETONATED_RED = "#ef4444"    # Bright red for mine hits on guesses
ACTIVE_CLUE = "#5eead4"      # Teal highlight for active frontier clues

# 16 distinct block colors (4x4 grid in image)
BLOCK_COLORS = [
    "#254e70", "#f472b6", "#fde047", "#6ee7b7",
    "#fb923c", "#93c5fd", "#c084fc", "#2dd4bf",
    "#fef08a", "#86efac", "#334155", "#1e293b",
    "#e879f9", "#3b4252", "#fed7aa", "#bae6fd",
]


def hex_to_rgb(hex_str: str) -> list[float]:
    hex_str = hex_str.lstrip("#")
    return [int(hex_str[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


BLOCK_RGB = np.array([hex_to_rgb(c) for c in BLOCK_COLORS], dtype=np.float32)
CORAL_RGB = np.array(hex_to_rgb(MINE_CORAL), dtype=np.float32)
DETONATED_RGB = np.array(hex_to_rgb(DETONATED_RED), dtype=np.float32)
ACTIVE_RGB = np.array(hex_to_rgb(ACTIVE_CLUE), dtype=np.float32)
BG_RGB = np.array([11 / 255.0, 16 / 255.0, 26 / 255.0], dtype=np.float32)

DEFAULT_CHECKPOINT_CANDIDATES = (
    "checkpoints/dqfd_logic_best.pt",
    "checkpoints/dqfd_logic_latest.pt",
    "checkpoints/dqfd_best.pt",
    "checkpoints/dqfd_latest.pt",
)


# -----------------------------------------------------------------------------
# Hybrid DQfD Guesser (loads trained FCN checkpoint; scores 27x27 patches)
# -----------------------------------------------------------------------------
class HybridDQfDGuesser:
    """Loads a trained DQfD / Hybrid DQfD MinesweeperDQN checkpoint and scores
    ambiguous 27x27 frontier patches when deterministic logic stalls."""

    PATCH_SIZE = 27

    def __init__(self, checkpoint_path: str | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: MinesweeperDQN | None = None
        self.in_channels = 11
        self.hybrid = False
        self.use_probs = False
        self.algo = "csp"
        self.checkpoint_path: str | None = None

        path = self._resolve_checkpoint(checkpoint_path)
        if path is not None:
            self._load(path)

    @staticmethod
    def _resolve_checkpoint(requested: str | None) -> str | None:
        if requested:
            return requested if os.path.isfile(requested) else None
        for cand in DEFAULT_CHECKPOINT_CANDIDATES:
            if os.path.isfile(cand):
                return cand
        return None

    def _load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        cfg_dict = ck.get("config", {})
        cfg = Config(**cfg_dict) if cfg_dict else Config()
        in_ch = int(ck.get("in_channels", 11))
        net = MinesweeperDQN(in_ch, cfg.hidden_channels, cfg.num_conv_layers).to(self.device)
        net.load_state_dict(ck["model"])
        net.eval()

        self.net = net
        self.in_channels = in_ch
        self.hybrid = bool(ck.get("hybrid", in_ch > 11))
        self.use_probs = bool(ck.get("use_probs", in_ch > 11))
        self.algo = str(ck.get("algo", "dqfd"))
        self.checkpoint_path = path

    @property
    def label(self) -> str:
        if self.net is None:
            return "CSP Min-Risk (no ckpt)"
        name = os.path.basename(self.checkpoint_path or "dqfd")
        mode = "Hybrid DQfD" if self.hybrid or self.use_probs else "DQfD"
        return f"{mode} ({name})"

    @torch.no_grad()
    def choose_guess(
        self,
        visible: np.ndarray,
        flags: np.ndarray,
        candidates: list[tuple[int, int]],
        local_probs: dict[tuple[int, int], float],
        default_prob: float,
    ) -> tuple[int, int]:
        """Select a guess from `candidates`. Uses the loaded DQfD network over a
        27x27 local patch centered on the lowest-risk candidate cluster, or
        minimum-risk CSP probability if no network is loaded."""
        if not candidates:
            raise ValueError("choose_guess called with no candidates")

        # Always keep track of lowest local probability for fallback & tie-breaking
        safest = min(candidates, key=lambda rc: local_probs.get(rc, default_prob))
        if self.net is None:
            return safest

        # Center the 27x27 patch around the safest candidate so the network sees
        # the relevant local frontier context (matching the C++ 27x27 view).
        cr, cc = safest
        h, w = visible.shape
        half = self.PATCH_SIZE // 2
        r0 = max(0, min(h - self.PATCH_SIZE, cr - half)) if h >= self.PATCH_SIZE else 0
        c0 = max(0, min(w - self.PATCH_SIZE, cc - half)) if w >= self.PATCH_SIZE else 0
        ph = min(self.PATCH_SIZE, h)
        pw = min(self.PATCH_SIZE, w)

        vis_p = visible[r0:r0 + ph, c0:c0 + pw]
        flg_p = flags[r0:r0 + ph, c0:c0 + pw]

        obs = np.zeros((self.in_channels, ph, pw), dtype=np.float32)
        for k in range(9):
            obs[k] = (vis_p == k)
        obs[9] = (vis_p == -1)  # covered includes flagged (matches MinesweeperEnv)
        obs[10] = flg_p
        if self.in_channels > 11:
            prob_patch = np.where(vis_p == -1, default_prob, 0.0).astype(np.float32)
            prob_patch[flg_p] = 1.0
            for (r, c), pval in local_probs.items():
                if r0 <= r < r0 + ph and c0 <= c < c0 + pw:
                    prob_patch[r - r0, c - c0] = float(pval)
            obs[11] = prob_patch

        # Restrict mask to candidate tiles inside the patch that aren't certain mines
        mask = np.zeros((ph, pw), dtype=bool)
        in_patch = []
        for r, c in candidates:
            if r0 <= r < r0 + ph and c0 <= c < c0 + pw:
                if local_probs.get((r, c), default_prob) < 1.0 - 1e-9:
                    mask[r - r0, c - c0] = True
                    in_patch.append((r, c))

        if not in_patch:
            return safest

        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mt = torch.as_tensor(mask.ravel(), dtype=torch.bool, device=self.device).unsqueeze(0)
        q = self.net(x)
        flat_a = int(mask_q(q, mt).argmax(dim=1).item())
        pr, pc = divmod(flat_a, pw)
        return (r0 + pr, c0 + pc)


# -----------------------------------------------------------------------------
# Multi-Block Parallel Solver Engine (CSP + Hybrid DQfD Guesser)
# -----------------------------------------------------------------------------
class ParallelBoardSimulator:
    def __init__(
        self,
        size: int = 512,
        blocks: int = 4,
        mine_density: float = 0.18,
        seed: int = 42,
        strict_mode: bool = False,
        guesser: HybridDQfDGuesser | None = None,
    ):
        self.size = size
        self.blocks = blocks
        self.block_size = max(1, size // blocks)
        self.total_cells = size * size
        self.mine_density = mine_density
        self.seed = seed
        self.strict_mode = strict_mode
        self.guesser = guesser or HybridDQfDGuesser()
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        np.random.seed(self.seed)
        random.seed(self.seed)

        num_mines = max(1, min(self.total_cells - 1, int(self.total_cells * self.mine_density)))
        mine_indices = np.random.choice(self.total_cells, size=num_mines, replace=False)
        self.mines = np.zeros((self.size, self.size), dtype=bool)
        self.mines.flat[mine_indices] = True
        self.total_mines = int(np.sum(self.mines))
        self.total_safe = self.total_cells - self.total_mines

        # Precompute adjacent mine counts
        padded = np.pad(self.mines.astype(np.int8), 1)
        self.adjacent = np.zeros((self.size, self.size), dtype=np.int8)
        for dr in range(3):
            for dc in range(3):
                if dr == 1 and dc == 1:
                    continue
                self.adjacent += padded[dr:dr + self.size, dc:dc + self.size]

        self.visible = np.full((self.size, self.size), -1, dtype=np.int8)
        self.flags = np.zeros((self.size, self.size), dtype=bool)
        self.detonated = np.zeros((self.size, self.size), dtype=bool)
        self.owner_block = np.full((self.size, self.size), -1, dtype=np.int8)

        self.active_frontiers = [set() for _ in range(self.blocks * self.blocks)]
        self.safe_revealed_count = 0
        self.mines_flagged_count = 0
        self.clues_count = 0
        self.deterministic_moves = 0
        self.guesses_count = 0
        self.dqfd_guesses_count = 0
        self.mine_hits = 0

        self.start_time = time.time()
        self.end_time: float | None = None
        self.game_over = False
        self.solved = False

        # Plant guaranteed-safe seed reveals across the worker blocks
        for br in range(self.blocks):
            for bc in range(self.blocks):
                bid = br * self.blocks + bc
                center_r = min(self.size - 1, br * self.block_size + self.block_size // 2)
                center_c = min(self.size - 1, bc * self.block_size + self.block_size // 2)
                seed_cell = self._find_safe_seed(center_r, center_c)
                if seed_cell is not None:
                    self._reveal_cell(seed_cell[0], seed_cell[1], bid)

        self._check_completion()

    def _find_safe_seed(self, center_r: int, center_c: int) -> tuple[int, int] | None:
        """Find a guaranteed safe 0-tile near (center_r, center_c), else any safe tile."""
        radius = min(20, max(self.block_size // 2, 4))
        fallback: tuple[int, int] | None = None
        for d in range(radius + 1):
            for dr in range(-d, d + 1):
                for dc in range(-d, d + 1):
                    if max(abs(dr), abs(dc)) != d:
                        continue
                    r, c = center_r + dr, center_c + dc
                    if 0 <= r < self.size and 0 <= c < self.size and not self.mines[r, c]:
                        if self.adjacent[r, c] == 0:
                            return (r, c)
                        if fallback is None:
                            fallback = (r, c)
        if fallback is not None:
            return fallback
        safe_pos = np.argwhere((~self.mines) & (self.visible == -1))
        if len(safe_pos) > 0:
            r, c = safe_pos[0]
            return (int(r), int(c))
        return None

    def _get_block_id(self, r: int, c: int) -> int:
        br = min(self.blocks - 1, max(0, r // self.block_size))
        bc = min(self.blocks - 1, max(0, c // self.block_size))
        return br * self.blocks + bc

    def _wake_adjacent_clues(self, r: int, c: int) -> None:
        """Re-activate revealed positive clues neighboring (r, c), across block boundaries."""
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if self.visible[nr, nc] > 0:
                        nbid = self._get_block_id(nr, nc)
                        self.active_frontiers[nbid].add((nr, nc))

    def _flag_cell(self, r: int, c: int) -> bool:
        if self.visible[r, c] != -1 or self.flags[r, c]:
            return False
        self.flags[r, c] = True
        self.mines_flagged_count += 1
        self._wake_adjacent_clues(r, c)
        return True

    def _reveal_cell(self, r: int, c: int, worker_bid: int, is_guess: bool = False) -> bool:
        """Reveal (r, c). Returns True if safe, False if mine detonated."""
        if self.visible[r, c] != -1 or self.flags[r, c]:
            return True

        if self.mines[r, c]:
            self.mine_hits += 1
            self.detonated[r, c] = True
            self.flags[r, c] = True
            self.mines_flagged_count += 1
            self._wake_adjacent_clues(r, c)
            if self.strict_mode:
                self.game_over = True
                self.end_time = time.time()
            return False

        val = int(self.adjacent[r, c])
        self.visible[r, c] = val
        self.owner_block[r, c] = worker_bid
        self.safe_revealed_count += 1
        self._wake_adjacent_clues(r, c)
        if val > 0:
            self.clues_count += 1
            self.active_frontiers[worker_bid].add((r, c))

        if val == 0:
            queue = deque([(r, c)])
            while queue:
                cr, cc = queue.popleft()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < self.size and 0 <= nc < self.size:
                            if self.visible[nr, nc] == -1 and not self.flags[nr, nc] and not self.mines[nr, nc]:
                                nval = int(self.adjacent[nr, nc])
                                self.visible[nr, nc] = nval
                                n_bid = self._get_block_id(nr, nc)
                                self.owner_block[nr, nc] = n_bid
                                self.safe_revealed_count += 1
                                self._wake_adjacent_clues(nr, nc)
                                if nval > 0:
                                    self.clues_count += 1
                                    self.active_frontiers[n_bid].add((nr, nc))
                                elif nval == 0:
                                    queue.append((nr, nc))
        return True

    def _clue_constraint(self, r: int, c: int) -> tuple[int, list[tuple[int, int]]]:
        val = int(self.visible[r, c])
        covered_nbrs: list[tuple[int, int]] = []
        flag_count = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if self.flags[nr, nc]:
                        flag_count += 1
                    elif self.visible[nr, nc] == -1:
                        covered_nbrs.append((nr, nc))
        return val - flag_count, covered_nbrs

    def _collect_frontier_constraints(self) -> dict[tuple[int, int], tuple[int, frozenset[tuple[int, int]]]]:
        """Gather unresolved active clues across all blocks and prune finished ones."""
        clue_map: dict[tuple[int, int], tuple[int, frozenset[tuple[int, int]]]] = {}
        for bid in range(self.blocks * self.blocks):
            if not self.active_frontiers[bid]:
                continue
            done: list[tuple[int, int]] = []
            for r, c in list(self.active_frontiers[bid]):
                if self.visible[r, c] <= 0:
                    done.append((r, c))
                    continue
                rem, cov = self._clue_constraint(r, c)
                if not cov:
                    done.append((r, c))
                else:
                    clue_map[(r, c)] = (rem, frozenset(cov))
            for item in done:
                self.active_frontiers[bid].discard(item)
        return clue_map

    def _pass1_single_point(self, moves_per_worker: int) -> bool:
        """Pass 1: Parallel single-point rules across all worker blocks."""
        made_progress = False
        for bid in range(self.blocks * self.blocks):
            if self.game_over or not self.active_frontiers[bid]:
                continue
            processed: list[tuple[int, int]] = []
            clues = list(self.active_frontiers[bid])
            random.shuffle(clues)
            moves_done = 0

            for r, c in clues:
                if moves_done >= moves_per_worker:
                    break
                if self.visible[r, c] <= 0:
                    processed.append((r, c))
                    continue

                remaining, covered_nbrs = self._clue_constraint(r, c)
                if not covered_nbrs:
                    processed.append((r, c))
                elif remaining <= 0:
                    for nr, nc in covered_nbrs:
                        if self.visible[nr, nc] == -1 and not self.flags[nr, nc]:
                            self._reveal_cell(nr, nc, self._get_block_id(nr, nc))
                            self.deterministic_moves += 1
                            made_progress = True
                            moves_done += 1
                    processed.append((r, c))
                elif remaining >= len(covered_nbrs):
                    for nr, nc in covered_nbrs:
                        if self._flag_cell(nr, nc):
                            self.deterministic_moves += 1
                            made_progress = True
                            moves_done += 1
                    processed.append((r, c))

            for item in processed:
                self.active_frontiers[bid].discard(item)
        return made_progress

    def _pass2_subset_reduction(self) -> bool:
        """Pass 2: Coupled pairwise subset & overlap constraint deductions across
        all active frontier clues (including cross-boundary pairs)."""
        clue_map = self._collect_frontier_constraints()
        if not clue_map:
            return False

        safe_to_reveal: set[tuple[int, int]] = set()
        mines_to_flag: set[tuple[int, int]] = set()

        for (r, c), (rem_a, set_a) in clue_map.items():
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if dr == 0 and dc == 0:
                        continue
                    nb = (r + dr, c + dc)
                    if nb <= (r, c):
                        continue
                    entry_b = clue_map.get(nb)
                    if entry_b is None:
                        continue
                    rem_b, set_b = entry_b
                    only_a = set_a - set_b
                    only_b = set_b - set_a
                    if not only_a and not only_b:
                        continue

                    # rem_a - rem_b = mines(only_a) - mines(only_b)
                    # If delta == len(only_a), only_a are all mines and only_b are all safe.
                    if rem_a - rem_b == len(only_a):
                        mines_to_flag.update(only_a)
                        safe_to_reveal.update(only_b)
                    elif rem_b - rem_a == len(only_b):
                        mines_to_flag.update(only_b)
                        safe_to_reveal.update(only_a)

        if not safe_to_reveal and not mines_to_flag:
            return False

        for r, c in mines_to_flag:
            if self._flag_cell(r, c):
                self.deterministic_moves += 1
        for r, c in safe_to_reveal:
            if self.visible[r, c] == -1 and not self.flags[r, c]:
                self._reveal_cell(r, c, self._get_block_id(r, c))
                self.deterministic_moves += 1
                if self.game_over:
                    break
        return True

    def _enumerate_component(
        self,
        variables: list[tuple[int, int]],
        constraints: list[tuple[list[int], int]],
        max_mines: int,
        max_nodes: int = 25_000,
    ) -> tuple[int, list[int]] | None:
        """Exact backtracking count on a small connected frontier component."""
        nv = len(variables)
        var_cons: list[list[int]] = [[] for _ in range(nv)]
        for ci, (vs, _) in enumerate(constraints):
            for v in vs:
                var_cons[v].append(ci)

        need = [c[1] for c in constraints]
        unassigned = [len(c[0]) for c in constraints]
        mine_counts = [0] * nv
        total_solutions = 0
        ones: list[int] = []
        nodes = 0

        def dfs(idx: int) -> bool:
            nonlocal nodes, total_solutions
            nodes += 1
            if nodes > max_nodes:
                return False
            if idx == nv:
                total_solutions += 1
                for j in ones:
                    mine_counts[j] += 1
                return True
            for val in (0, 1):
                if val and len(ones) >= max_mines:
                    continue
                ok = True
                for ci in var_cons[idx]:
                    need[ci] -= val
                    unassigned[ci] -= 1
                    if need[ci] < 0 or need[ci] > unassigned[ci]:
                        ok = False
                if ok:
                    if val:
                        ones.append(idx)
                    if not dfs(idx + 1):
                        if val:
                            ones.pop()
                        for ci in var_cons[idx]:
                            need[ci] += val
                            unassigned[ci] += 1
                        return False
                    if val:
                        ones.pop()
                for ci in var_cons[idx]:
                    need[ci] += val
                    unassigned[ci] += 1
            return True

        if not dfs(0) or total_solutions == 0:
            return None
        return total_solutions, mine_counts

    def _analyze_components_csp(self) -> tuple[set[tuple[int, int]], set[tuple[int, int]], dict[tuple[int, int], float]]:
        """Pass 3: Partition active frontier into connected components, solve exact
        CSP on tractable components, and return (certain_safe, certain_mines, probs)."""
        clue_map = self._collect_frontier_constraints()
        if not clue_map:
            return set(), set(), {}

        var_to_clues: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for clue_rc, (_, cov_set) in clue_map.items():
            for v in cov_set:
                var_to_clues[v].append(clue_rc)

        seen_vars: set[tuple[int, int]] = set()
        safe_set: set[tuple[int, int]] = set()
        mine_set: set[tuple[int, int]] = set()
        local_probs: dict[tuple[int, int], float] = {}
        rem_total_mines = max(0, self.total_mines - self.mines_flagged_count)

        for start in var_to_clues:
            if start in seen_vars:
                continue
            comp_vars: list[tuple[int, int]] = []
            comp_clues: set[tuple[int, int]] = set()
            q = deque([start])
            seen_vars.add(start)
            while q:
                v = q.popleft()
                comp_vars.append(v)
                for c_rc in var_to_clues[v]:
                    if c_rc not in comp_clues:
                        comp_clues.add(c_rc)
                        for w in clue_map[c_rc][1]:
                            if w not in seen_vars:
                                seen_vars.add(w)
                                q.append(w)

            if len(comp_vars) <= 24:
                local_idx = {v: i for i, v in enumerate(comp_vars)}
                c_list = [([local_idx[w] for w in clue_map[c_rc][1]], clue_map[c_rc][0]) for c_rc in comp_clues]
                res = self._enumerate_component(comp_vars, c_list, rem_total_mines)
                if res is not None:
                    total_sols, counts = res
                    for i, v in enumerate(comp_vars):
                        p = counts[i] / total_sols
                        local_probs[v] = p
                        if counts[i] == 0:
                            safe_set.add(v)
                        elif counts[i] == total_sols:
                            mine_set.add(v)
                    continue

            # Approximate local risk estimate for oversized/timed-out components
            for v in comp_vars:
                local_probs[v] = max(
                    clue_map[c_rc][0] / len(clue_map[c_rc][1]) for c_rc in var_to_clues[v]
                )

        return safe_set, mine_set, local_probs

    def _pass3_csp_or_pass4_guess(self) -> bool:
        """Run exact local component CSP; if still stuck, invoke Hybrid DQfD guesser."""
        safe_set, mine_set, local_probs = self._analyze_components_csp()

        if safe_set or mine_set:
            for r, c in mine_set:
                if self._flag_cell(r, c):
                    self.deterministic_moves += 1
            for r, c in safe_set:
                if self.visible[r, c] == -1 and not self.flags[r, c]:
                    self._reveal_cell(r, c, self._get_block_id(r, c))
                    self.deterministic_moves += 1
                    if self.game_over:
                        break
            return True

        # Pass 4: Forced guess!
        rem_mines = max(0, self.total_mines - self.mines_flagged_count)
        rem_covered = int(np.sum((self.visible == -1) & (~self.flags)))
        if rem_covered == 0:
            return False
        default_prob = rem_mines / rem_covered

        if local_probs:
            candidates = [
                rc for rc in local_probs
                if self.visible[rc[0], rc[1]] == -1 and not self.flags[rc[0], rc[1]]
            ]
        else:
            # Isolated unrevealed island with no active frontier clues
            unflagged = np.argwhere((self.visible == -1) & (~self.flags))
            if len(unflagged) == 0:
                return False
            # Sample up to 64 tiles from the unrevealed region for the guesser
            step = max(1, len(unflagged) // 64)
            candidates = [(int(r), int(c)) for r, c in unflagged[::step][:64]]

        if not candidates:
            return False

        gr, gc = self.guesser.choose_guess(
            self.visible, self.flags, candidates, local_probs, default_prob
        )
        self.guesses_count += 1
        if self.guesser.net is not None:
            self.dqfd_guesses_count += 1
        self._reveal_cell(gr, gc, self._get_block_id(gr, gc), is_guess=True)
        return True

    def _check_completion(self) -> None:
        if self.solved or self.game_over:
            return
        if self.safe_revealed_count >= self.total_safe:
            # Auto-flag remaining hidden mines upon clearing all safe cells
            unflagged_mines = self.mines & (~self.flags)
            if np.any(unflagged_mines):
                self.mines_flagged_count += int(np.sum(unflagged_mines))
                self.flags[unflagged_mines] = True
            for f in self.active_frontiers:
                f.clear()
            self.solved = True
            self.end_time = time.time()

    def step_parallel_workers(self, moves_per_worker: int = 60) -> bool:
        """Advance parallel solver by one batch: Pass 1 -> Pass 2 -> Pass 3 -> Guess."""
        if self.game_over or self.solved:
            return False

        progress = self._pass1_single_point(moves_per_worker=moves_per_worker)
        if not progress and not self.game_over:
            progress = self._pass2_subset_reduction()
        if not progress and not self.game_over:
            progress = self._pass3_csp_or_pass4_guess()

        self._check_completion()
        return progress

    def elapsed_seconds(self) -> float:
        end = self.end_time if self.end_time is not None else time.time()
        return max(0.0, end - self.start_time)


# -----------------------------------------------------------------------------
# Matplotlib Live Demo Interface matching MinesweeperDemoImage.jpg
# -----------------------------------------------------------------------------
class MinesweeperDemoGUI:
    def __init__(
        self,
        size: int = 512,
        blocks: int = 4,
        mine_density: float = 0.18,
        seed: int = 42,
        strict_mode: bool = False,
        checkpoint_path: str | None = None,
    ):
        self.guesser = HybridDQfDGuesser(checkpoint_path=checkpoint_path)
        self.engine = ParallelBoardSimulator(
            size=size,
            blocks=blocks,
            mine_density=mine_density,
            seed=seed,
            strict_mode=strict_mode,
            guesser=self.guesser,
        )
        self.is_running = True
        self.size = size
        self.blocks = blocks

        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(15.5, 8.8), facecolor=BG_COLOR)
        if getattr(self.fig.canvas, "manager", None) is not None:
            self.fig.canvas.manager.set_window_title(
                f"Parallel Minesweeper - Hybrid CSP + {self.guesser.label}"
            )

        # ---- Header Titles
        self.fig.text(
            0.50, 0.955, "Parallel Minesweeper",
            fontsize=24, fontweight="bold", color=TEXT_WHITE, ha="center", va="top",
        )
        self.fig.text(
            0.50, 0.915,
            f"Parallel worker-block CSP solver + {self.guesser.label} guesser",
            fontsize=12, color=TEXT_LIGHT, ha="center", va="top",
        )
        self.fig.text(
            0.295, 0.865,
            f"{size} × {size}  ·  {blocks}×{blocks} worker blocks  ·  {self.engine.total_mines:,} mines",
            fontsize=13, color=TEXT_LIGHT, ha="center", va="top",
        )

        # ---- Left: Board Grid Axis
        self.ax_board = self.fig.add_axes([0.07, 0.08, 0.45, 0.77], facecolor=BG_COLOR)
        self.ax_board.set_xlim(0, size)
        self.ax_board.set_ylim(0, size)
        self.ax_board.set_aspect("equal")

        step = max(1, size // blocks)
        ticks = [i * step for i in range(blocks + 1)]
        self.ax_board.set_xticks(ticks)
        self.ax_board.set_yticks(ticks)
        self.ax_board.tick_params(colors=TEXT_MUTED, labelsize=9)
        for spine in ("top", "bottom", "left", "right"):
            self.ax_board.spines[spine].set_color(GRID_LINE)

        for t in ticks[1:-1]:
            self.ax_board.axhline(t, color=GRID_LINE, lw=1.2, alpha=0.85)
            self.ax_board.axvline(t, color=GRID_LINE, lw=1.2, alpha=0.85)

        self.img_buffer = np.zeros((size, size, 3), dtype=np.float32)
        self.img_buffer[:, :] = BG_RGB
        self.im = self.ax_board.imshow(
            self.img_buffer, origin="lower", extent=[0, size, 0, size], interpolation="nearest"
        )

        # ---- Right: Status & Worker Blocks Card Panel
        self.ax_card = self.fig.add_axes([0.62, 0.12, 0.32, 0.73], facecolor=BG_COLOR)
        self.ax_card.set_xlim(0, 1)
        self.ax_card.set_ylim(0, 1)
        self.ax_card.axis("off")

        card_box = FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.03,rounding_size=0.04",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.6,
            transform=self.ax_card.transAxes, zorder=1,
        )
        self.ax_card.add_patch(card_box)

        # --- Section 1: STATUS
        self.ax_card.text(
            0.08, 0.93, "STATUS", fontsize=15, fontweight="bold",
            color=ACCENT_CYAN, va="top", zorder=2,
        )
        self.txt_state = self.ax_card.text(
            0.92, 0.925, "SOLVING", fontsize=11, fontweight="bold",
            color=ACCENT_CYAN, ha="right", va="top", zorder=2,
        )

        self.ax_card.text(0.08, 0.845, "Resolved", fontsize=12, color=TEXT_LIGHT, va="center", zorder=2)
        self.txt_resolved_pct = self.ax_card.text(
            0.92, 0.845, "0.0%", fontsize=13, fontweight="bold",
            color=TEXT_WHITE, ha="right", va="center", zorder=2,
        )

        pbar_bg = FancyBboxPatch(
            (0.08, 0.785), 0.84, 0.030, boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor="#161f33", edgecolor="none", zorder=2,
        )
        self.ax_card.add_patch(pbar_bg)
        self.pbar_fill = FancyBboxPatch(
            (0.08, 0.785), 0.01, 0.030, boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor=ACCENT_CYAN, edgecolor="none", zorder=3,
        )
        self.ax_card.add_patch(self.pbar_fill)

        y_labels = [0.715, 0.655, 0.595, 0.535, 0.475]
        labels = ["Clues", "Safe revealed", "Mines flagged", "Guesses (hits)", "Elapsed"]
        for y, lbl in zip(y_labels, labels):
            self.ax_card.text(0.08, y, lbl, fontsize=11.5, color=TEXT_LIGHT, va="center", zorder=2)

        self.txt_clues = self.ax_card.text(0.92, 0.715, "0", fontsize=11.5, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_safe = self.ax_card.text(0.92, 0.655, "0", fontsize=11.5, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_mines = self.ax_card.text(0.92, 0.595, "0", fontsize=11.5, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_guesses = self.ax_card.text(0.92, 0.535, "0 (0)", fontsize=11.5, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_elapsed = self.ax_card.text(0.92, 0.475, "0.0s", fontsize=11.5, color=TEXT_WHITE, ha="right", va="center", zorder=2)

        self.ax_card.plot([0.08, 0.92], [0.42, 0.42], color=CARD_BORDER, lw=1.2, zorder=2)

        # --- Section 2: WORKER BLOCKS
        self.ax_card.text(
            0.08, 0.38, "WORKER BLOCKS", fontsize=14, fontweight="bold",
            color=ACCENT_CYAN, va="top", zorder=2,
        )

        chip_w, chip_h = 0.17, 0.052
        gap_x, gap_y = 0.045, 0.018
        start_x, start_y = 0.14, 0.29
        for r in range(4):
            for c in range(4):
                bid = r * 4 + c
                cx = start_x + c * (chip_w + gap_x)
                cy = start_y - r * (chip_h + gap_y)
                chip = FancyBboxPatch(
                    (cx, cy), chip_w, chip_h, boxstyle="round,pad=0.005,rounding_size=0.016",
                    facecolor=BLOCK_COLORS[bid], edgecolor="none", zorder=2,
                )
                self.ax_card.add_patch(chip)
                rgb = BLOCK_RGB[bid]
                luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                txt_col = "#000000" if luminance > 0.55 else "#ffffff"
                self.ax_card.text(
                    cx + chip_w / 2, cy + chip_h / 2, str(bid),
                    fontsize=9, fontweight="bold", color=txt_col,
                    ha="center", va="center", zorder=3,
                )

        self.ax_card.text(
            0.50, 0.04, "colored = reveal  ·  coral = mine  ·  teal = active clue",
            fontsize=10, color=TEXT_LIGHT, ha="center", va="center", zorder=2,
        )

        # ---- Controls
        self.btn_ax_play = self.fig.add_axes([0.62, 0.045, 0.095, 0.045])
        self.btn_play = Button(self.btn_ax_play, "Pause", color="#1e293b", hovercolor="#334155")
        self.btn_play.label.set_color(TEXT_WHITE)
        self.btn_play.label.set_fontweight("bold")
        self.btn_play.on_clicked(self._toggle_play)

        self.btn_ax_reset = self.fig.add_axes([0.725, 0.045, 0.105, 0.045])
        self.btn_reset = Button(self.btn_ax_reset, "New Board", color="#1e293b", hovercolor="#334155")
        self.btn_reset.label.set_color(TEXT_WHITE)
        self.btn_reset.label.set_fontweight("bold")
        self.btn_reset.on_clicked(self._reset_board)

        mode_lbl = "Strict 1-Life" if self.engine.strict_mode else "Full Solve"
        self.btn_ax_mode = self.fig.add_axes([0.84, 0.045, 0.10, 0.045])
        self.btn_mode = Button(self.btn_ax_mode, mode_lbl, color="#1e293b", hovercolor="#334155")
        self.btn_mode.label.set_color(ACCENT_CYAN)
        self.btn_mode.label.set_fontweight("bold")
        self.btn_mode.on_clicked(self._toggle_mode)

        self.anim = FuncAnimation(self.fig, self._update_frame, interval=35, cache_frame_data=False)

    def _toggle_play(self, _event) -> None:
        self.is_running = not self.is_running
        self.btn_play.label.set_text("Resume" if not self.is_running else "Pause")
        self.fig.canvas.draw_idle()

    def _toggle_mode(self, _event) -> None:
        self.engine.strict_mode = not self.engine.strict_mode
        self.btn_mode.label.set_text("Strict 1-Life" if self.engine.strict_mode else "Full Solve")
        self.fig.canvas.draw_idle()

    def _reset_board(self, _event) -> None:
        self.engine.reset(seed=random.randint(1, 999_999))
        self.img_buffer[:, :] = BG_RGB
        self.im.set_data(self.img_buffer)
        self.fig.canvas.draw_idle()

    def _update_frame(self, _frame):
        if self.is_running and not self.engine.solved and not self.engine.game_over:
            self.engine.step_parallel_workers(moves_per_worker=60)

        # 1. Revealed cells colored by worker owner
        self.img_buffer[:, :] = BG_RGB
        rev_mask = self.engine.visible >= 0
        owners = self.engine.owner_block
        for bid in range(len(BLOCK_RGB)):
            b_mask = rev_mask & (owners == bid)
            if np.any(b_mask):
                self.img_buffer[b_mask] = BLOCK_RGB[bid]

        # 2. Active frontier clues highlighted in teal
        for fset in self.engine.active_frontiers:
            if fset:
                coords = np.array(list(fset), dtype=np.intp)
                self.img_buffer[coords[:, 0], coords[:, 1]] = ACTIVE_RGB

        # 3. Flagged mines in coral, detonated mines in bright red
        flag_mask = self.engine.flags
        if np.any(flag_mask):
            self.img_buffer[flag_mask] = CORAL_RGB
        if np.any(self.engine.detonated):
            self.img_buffer[self.engine.detonated] = DETONATED_RGB

        self.im.set_data(self.img_buffer)

        cleared = self.engine.safe_revealed_count
        total_safe = self.engine.total_safe
        pct = (cleared / max(1, total_safe)) * 100.0

        self.txt_resolved_pct.set_text(f"{pct:.1f}%")
        self.pbar_fill.set_width(max(0.01, 0.84 * (pct / 100.0)))

        if self.engine.solved:
            self.txt_state.set_text("SOLVED 100%")
            self.txt_state.set_color(ACCENT_GREEN)
            self.pbar_fill.set_facecolor(ACCENT_GREEN)
        elif self.engine.game_over:
            self.txt_state.set_text("LOST (MINE)")
            self.txt_state.set_color(DETONATED_RED)
            self.pbar_fill.set_facecolor(DETONATED_RED)
        else:
            self.txt_state.set_text("SOLVING" if self.is_running else "PAUSED")
            self.txt_state.set_color(ACCENT_CYAN)
            self.pbar_fill.set_facecolor(ACCENT_CYAN)

        self.txt_clues.set_text(f"{self.engine.clues_count:,}")
        self.txt_safe.set_text(f"{cleared:,}")
        self.txt_mines.set_text(f"{self.engine.mines_flagged_count:,}")
        self.txt_guesses.set_text(f"{self.engine.guesses_count:,} ({self.engine.mine_hits:,})")
        self.txt_elapsed.set_text(f"{self.engine.elapsed_seconds():.1f}s")

        return [
            self.im, self.pbar_fill, self.txt_state, self.txt_resolved_pct,
            self.txt_clues, self.txt_safe, self.txt_mines, self.txt_guesses, self.txt_elapsed,
        ]

    def show(self) -> None:
        plt.show()


def run_headless(args: argparse.Namespace) -> None:
    guesser = HybridDQfDGuesser(checkpoint_path=args.checkpoint)
    sim = ParallelBoardSimulator(
        size=args.size,
        blocks=args.blocks,
        mine_density=args.density,
        seed=args.seed,
        strict_mode=args.strict,
        guesser=guesser,
    )
    print(f"Board: {args.size}x{args.size}, blocks={args.blocks}x{args.blocks}, "
          f"mines={sim.total_mines:,}, guesser={guesser.label}, strict={args.strict}")
    steps = 0
    while not sim.solved and not sim.game_over:
        if not sim.step_parallel_workers(moves_per_worker=120):
            break
        steps += 1
    pct = 100.0 * sim.safe_revealed_count / max(1, sim.total_safe)
    status = "SOLVED" if sim.solved else ("LOST" if sim.game_over else "STALLED")
    print(f"Result: {status} | Resolved: {pct:.2f}% ({sim.safe_revealed_count:,}/{sim.total_safe:,}) | "
          f"Flagged: {sim.mines_flagged_count:,}/{sim.total_mines:,} | "
          f"Det. moves: {sim.deterministic_moves:,} | Guesses: {sim.guesses_count:,} "
          f"(DQfD: {sim.dqfd_guesses_count:,}, hits: {sim.mine_hits:,}) | "
          f"Time: {sim.elapsed_seconds():.2f}s | Steps: {steps}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parallel Minesweeper Hybrid CSP + DQfD Demo")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--density", type=float, default=0.18)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=str, default=None, help="Path to DQfD/DQN .pt checkpoint")
    p.add_argument("--strict", action="store_true", help="Stop on first mine hit (1-life Minesweeper)")
    p.add_argument("--headless", action="store_true", help="Run solver to completion without GUI")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.headless:
        run_headless(args)
    else:
        demo = MinesweeperDemoGUI(
            size=args.size,
            blocks=args.blocks,
            mine_density=args.density,
            seed=args.seed,
            strict_mode=args.strict,
            checkpoint_path=args.checkpoint,
        )
        demo.show()
