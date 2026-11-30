"""Minesweeper RL comparison lab: several agents train side by side in one live window.

    python3 train.py                                  # train every method, watch them in the window
    python3 train.py --methods dqn,dqfd_logic,ppo_logic --total_steps 200000
    python3 train.py --no-viz                         # no window; prints a summary table at the end
    python3 train.py --replay checkpoints/dqfd_logic_best.pt checkpoints/ppo_best.pt solver
                                                      # just watch saved agents (and/or the solver)

Methods (--methods, comma separated)
  solver         exact constraint solver: reveal certainly-safe tiles, else guess the safest tile  (baseline)
  solver_random  same logic, but guesses at random when stuck                                       (baseline)
  dqn            the original double DQN, learns the whole game from reward
  dqfd           Deep Q-learning from Demonstrations: distils the solver into the conv net
  dqfd_logic     solver plays every forced move; DQfD only decides the guesses
  ppo            PPO with invalid-action masking, learns the whole game
  ppo_logic      solver plays every forced move; PPO only decides the guesses

The "_logic" agents are the experiment "use logic until forced to guess, then use RL".
With --use_probs (default) they also see the solver's mine-probability map as an extra input
channel; --no-use_probs makes them learn to judge risk from the board alone.

In the window
  * "Agent on board": pick whose games are replayed (same boards for everyone).
  * Graph: every method's evaluation curve at once (selected one is bold). Switch the metric
    (win rate / tiles cleared / EXCESS GUESS RISK / logic errors) and the x-axis (agent decisions or
    training games - hybrid agents make few decisions per game, so "games" is the fairer axis).
    Dashed horizontal lines are the solver baselines. Shaded band = 95% CI of the selected win rate.
  * "Excess guess risk" = how much riskier the agent's guesses are than the safest tile available
    (0 = always the safest guess; > 0 = it deliberately takes more risk). If it is > 0 *and* the win
    rate is higher than the solver's, RL has found guesses that are better than "safest".
  * Show values: Q-values (DQN/DQfD), policy probabilities (PPO) or P(safe) (solver) on each tile.

Any Config or Extra field can be overridden on the command line, e.g. --num_mines 15 --eval_episodes 1000.
Evaluation uses fixed boards (seeds 10000+), identical for every method; with 200 episodes the 95% CI on a
win rate is about +-5 points, so raise --eval_episodes (e.g. 1000) to compare methods that are close.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import threading
import time
import traceback
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, fields, replace
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CONFIG, Config
from minesweeper_env import MinesweeperEnv
from model import MinesweeperDQN, mask_q, masked_argmax


# ======================================================== extra hyper-parameters
@dataclass(frozen=True)
class Extra:
    """Settings for the added methods. Board size, network size, gamma, lr, batch size, target sync,
    total_steps (= agent decisions per method), eval_*, seed and checkpoint_dir come from Config."""
    methods: str = "solver,solver_random,dqn,dqfd,dqfd_logic,ppo,ppo_logic"
    use_probs: bool = True  # "_logic" agents also get the solver's mine-probability map as input

    # --- DQfD -------------------------------------------------------------------
    demo_games: int = 1_000
    demo_capacity: int = 60_000  # demonstration transitions are never overwritten
    pretrain_steps: int = 5_000  # gradient steps on demonstrations only, before self-play
    expert_relabel: bool = False  # DAgger-style: the solver also labels self-play states
    n_step: int = 5  # n-step returns, computed inside each game
    per_alpha: float = 0.4  # prioritised replay strength (0 = uniform)
    per_beta0: float = 0.6  # importance-sampling exponent, annealed to 1
    eps_a: float = 0.001  # priority bonus for self-play transitions
    eps_d: float = 1.0  # priority bonus for demonstrations
    augment: bool = True  # random board symmetry on every batch
    episode_updates: int = 1  # extra gradient steps on each game right after it ends
    lambda_n: float = 1.0
    lambda_expert: float = 1.0
    lambda_expert_final: float = 0.1  # lambda_E is annealed to this so RL may deviate from the expert
    expert_anneal_steps: int = 100_000
    margin: float = -1.0  # large-margin gap; <0 = auto (0.8, or 0.1 when rewards are win/lose)
    weight_decay: float = 1e-5
    explore_eps_start: float = 0.10  # DQfD starts from the expert, so it explores much less than DQN
    explore_eps_end: float = 0.01
    explore_eps_decay_steps: int = 50_000

    # --- PPO ----------------------------------------------------------------------
    ppo_envs: int = 16
    ppo_rollout: int = 128  # steps per env per update
    ppo_epochs: int = 4
    ppo_minibatches: int = 8
    ppo_lr: float = 3e-4
    ppo_gamma: float = 0.99
    ppo_gae: float = 0.95
    ppo_clip: float = 0.2
    ppo_ent: float = 0.01
    ppo_vf: float = 0.5
    ppo_max_grad: float = 0.5
    ppo_target_kl: float = 0.05
    ppo_anneal_lr: bool = True


@dataclass(frozen=True)
class Spec:
    key: str
    label: str
    color: str
    algo: str  # solver | solver_random | dqn | dqfd | ppo
    hybrid: bool = False  # solver plays forced moves, the net only guesses
    probs: bool = False  # net also sees the mine-probability channel

    @property
    def baseline(self) -> bool:
        return self.algo.startswith("solver")

    @property
    def in_channels(self) -> int:
        return 11 + int(self.probs)


def make_specs(ex: Extra) -> dict[str, Spec]:
    p = ex.use_probs
    sfx = " +probs" if p else ""
    specs = [
        Spec("solver", "Solver: logic + safest guess", "#111827", "solver"),
        Spec("solver_random", "Solver: logic + random guess", "#9ca3af", "solver_random"),
        Spec("dqn", "DQN", "#2563eb", "dqn"),
        Spec("dqfd", "DQfD (imitates solver)", "#7c3aed", "dqfd"),
        Spec("dqfd_logic", "Logic + DQfD guesser" + sfx, "#db2777", "dqfd", True, p),
        Spec("ppo", "PPO", "#ea580c", "ppo"),
        Spec("ppo_logic", "Logic + PPO guesser" + sfx, "#15803d", "ppo", True, p),
    ]
    return {s.key: s for s in specs}




# ============================================================================
# EXACT CONSTRAINT SOLVER (logic player + mine probabilities)
# ============================================================================
"""Exact mine probabilities from the observation alone: frontier components are enumerated with
constraint pruning, then combined using the global mine count. prob 0.0 = certainly safe,
1.0 = certainly a mine, nan = already revealed. SolverAgent: reveal a certain-safe tile, else guess."""
class _BudgetExceeded(Exception):
    pass


def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def _convolve(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


class MineSolver:
    def __init__(self, width: int, height: int, num_mines: int, max_nodes: int = 300_000):
        self.width, self.height, self.num_mines = width, height, num_mines
        self.max_nodes = max_nodes  # DFS node budget per component (safety valve for big boards)
        self.approx_components = 0  # how many components fell back to a local estimate
        self.nbrs = [
            [
                (r + dr) * width + (c + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < height and 0 <= c + dc < width
            ]
            for r in range(height)
            for c in range(width)
        ]

    # ------------------------------------------------------------------ public
    def analyze(self, obs: np.ndarray) -> np.ndarray:
        """obs: (>=11, H, W) env observation -> flat float64 array of mine probabilities."""
        n_tiles = self.width * self.height
        obs = np.asarray(obs)
        revealed = (obs[:9].sum(axis=0) > 0.5).ravel()
        number = obs[:9].argmax(axis=0).ravel()
        covered = (obs[9] > 0.5).ravel()  # flagged tiles are treated as unknown too

        prob = np.full(n_tiles, np.nan)
        cov_idx = np.flatnonzero(covered)
        if cov_idx.size == 0:
            return prob

        # --- constraints from revealed numbers --------------------------------
        cons: dict[tuple[tuple[int, ...], int], None] = {}
        for i in np.flatnonzero(revealed & (number > 0)):
            vs = tuple(j for j in self.nbrs[i] if covered[j])
            if vs:
                cons[(vs, int(number[i]))] = None
        cons_list = list(cons)

        var_cons: dict[int, list[int]] = defaultdict(list)
        for ci, (vs, _) in enumerate(cons_list):
            for v in vs:
                var_cons[v].append(ci)
        frontier = set(var_cons)
        interior = [int(i) for i in cov_idx if i not in frontier]
        U, M = len(interior), self.num_mines

        # --- connected components of the frontier ------------------------------
        seen: set[int] = set()
        components = []  # (vars in BFS order, constraint ids)
        for start in var_cons:
            if start in seen:
                continue
            order, comp_cons, queue = [], set(), [start]
            seen.add(start)
            while queue:
                v = queue.pop(0)
                order.append(v)
                for ci in var_cons[v]:
                    if ci not in comp_cons:
                        comp_cons.add(ci)
                        for w in cons_list[ci][0]:
                            if w not in seen:
                                seen.add(w)
                                queue.append(w)
            components.append((order, sorted(comp_cons)))

        # --- enumerate each component ------------------------------------------
        exact = []  # (vars, polynomial c[k], per-k per-var mine counts)
        for order, cids in components:
            local = {v: j for j, v in enumerate(order)}
            c_vars = [[local[v] for v in cons_list[ci][0]] for ci in cids]
            c_need = [cons_list[ci][1] for ci in cids]
            try:
                counts, cell = self._enumerate(len(order), c_vars, c_need, M)
            except _BudgetExceeded:
                self.approx_components += 1
                for v in order:  # crude local estimate; excluded from the global weighting
                    prob[v] = max(cons_list[ci][1] / len(cons_list[ci][0]) for ci in var_cons[v])
                continue
            if not counts:  # inconsistent observation (cannot happen in a real game)
                for v in order:
                    prob[v] = M / max(1, len(cov_idx))
                continue
            poly = [counts.get(k, 0) for k in range(len(order) + 1)]
            exact.append((order, poly, cell))

        # --- combine components with the global mine count ----------------------
        polys = [e[1] for e in exact]
        total = [1]
        for p in polys:
            total = _convolve(total, p)
        Z = sum(c * _comb(U, M - s) for s, c in enumerate(total))
        if Z == 0:  # fallback; should not happen
            prob[cov_idx] = M / len(cov_idx)
            return prob

        for i, (order, poly, cell) in enumerate(exact):
            others = [1]
            for j, p in enumerate(polys):
                if j != i:
                    others = _convolve(others, p)
            for j, v in enumerate(order):
                num = 0
                for k, per_var in cell.items():
                    if per_var[j]:
                        r_k = sum(c * _comb(U, M - k - s) for s, c in enumerate(others))
                        num += per_var[j] * r_k
                prob[v] = num / Z

        if U:
            num = sum(c * _comb(U, M - s) * (M - s) for s, c in enumerate(total))
            p_int = num / (U * Z)
            for v in interior:
                prob[v] = p_int
        return prob

    # ------------------------------------------------------------------ internals
    def _enumerate(self, nv, c_vars, c_need, max_mines):
        var_cons: list[list[int]] = [[] for _ in range(nv)]
        for ci, vs in enumerate(c_vars):
            for v in vs:
                var_cons[v].append(ci)
        need = list(c_need)
        unassigned = [len(vs) for vs in c_vars]
        counts: dict[int, int] = defaultdict(int)
        cell: dict[int, list[int]] = {}
        ones: list[int] = []
        nodes = 0

        def rec(i: int) -> None:
            nonlocal nodes
            nodes += 1
            if nodes > self.max_nodes:
                raise _BudgetExceeded
            if i == nv:
                k = len(ones)
                counts[k] += 1
                arr = cell.get(k)
                if arr is None:
                    arr = cell[k] = [0] * nv
                for j in ones:
                    arr[j] += 1
                return
            for val in (0, 1):
                if val and len(ones) >= max_mines:
                    continue
                for ci in var_cons[i]:
                    need[ci] -= val
                    unassigned[ci] -= 1
                if all(0 <= need[ci] <= unassigned[ci] for ci in var_cons[i]):
                    if val:
                        ones.append(i)
                    rec(i + 1)
                    if val:
                        ones.pop()
                for ci in var_cons[i]:
                    need[ci] += val
                    unassigned[ci] += 1

        rec(0)
        return counts, cell


class SolverAgent:
    """Logic first; when no tile is certainly safe, guess.

    guess = "safest": lowest mine probability (ties -> tile most likely to be a 0,
                      which opens a cascade; corners win the very first move)
    guess = "random": uniformly random tile that is not a certain mine
    """

    def __init__(self, width: int, height: int, num_mines: int, guess: str = "safest",
                 seed: int = 0, solver: MineSolver | None = None):
        assert guess in {"safest", "random"}
        self.solver = solver or MineSolver(width, height, num_mines)
        self.guess = guess
        self.name = f"solver ({guess} guess)"
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        return self.act_from_prob(self.solver.analyze(obs), mask)

    # -- helpers shared with the hybrid env / DQfD ---------------------------------
    def act_from_prob(self, prob: np.ndarray, mask: np.ndarray) -> int:
        safe = np.flatnonzero(mask & (prob == 0.0))
        if safe.size:
            return int(safe[0])
        cand = np.flatnonzero(mask & (prob < 1.0))
        if cand.size == 0:
            cand = np.flatnonzero(mask)
        if self.guess == "random":
            return int(self.rng.choice(cand))
        return self._safest(prob, cand)

    def _safest(self, prob: np.ndarray, cand: np.ndarray) -> int:
        p = np.nan_to_num(prob[cand], nan=1.0)
        lowest = cand[p <= p.min() + 1e-12]
        if lowest.size == 1:
            return int(lowest[0])
        zero_chance = [
            np.prod([1.0 - prob[n] for n in self.solver.nbrs[i] if not np.isnan(prob[n])])
            for i in lowest
        ]
        return int(lowest[int(np.argmax(zero_chance))])

    @staticmethod
    def expert_set(prob: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """All equally good expert moves: every certainly-safe tile, or if there is none,
        every tile tied for the lowest mine probability."""
        safe = mask & (prob == 0.0)
        if safe.any():
            return safe
        cand = mask & (prob < 1.0)
        if not cand.any():
            return mask.copy()
        low = np.nanmin(np.where(cand, prob, np.inf))
        return cand & (prob <= low + 1e-12)


# ============================================================================
# SOLVER-IN-THE-LOOP ENVIRONMENT (hybrid: logic plays forced moves, RL only guesses)
# ============================================================================
def add_prob_channel(obs: np.ndarray, prob: np.ndarray | None) -> np.ndarray:
    h, w = obs.shape[1:]
    ch = np.zeros((1, h, w), dtype=np.float32)
    if prob is not None:
        ch[0] = np.nan_to_num(prob, nan=0.0).reshape(h, w)
    return np.concatenate([obs, ch], axis=0)


class SolverEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, width=8, height=8, num_mines=10, auto_play=True, use_probs=False,
                 reward_mode="env", mask_certain_mines=None):
        super().__init__()
        assert reward_mode in {"env", "win"}
        self.env = MinesweeperEnv(width, height, num_mines)
        self.solver = MineSolver(width, height, num_mines)
        self.expert = SolverAgent(width, height, num_mines, solver=self.solver)
        self.auto_play, self.use_probs, self.reward_mode = auto_play, use_probs, reward_mode
        self.mask_certain = auto_play if mask_certain_mines is None else mask_certain_mines
        self.width, self.height, self.num_mines = width, height, num_mines
        self.total_safe = self.env.total_safe
        self.observation_space = gym.spaces.Box(
            0.0, 1.0, shape=(11 + int(use_probs), height, width), dtype=np.float32)
        self.action_space = self.env.action_space
        self._prob = np.full(width * height, np.nan)
        self._mask = np.zeros(width * height, dtype=bool)

    won = property(lambda self: self.env.won)
    lost = property(lambda self: self.env.lost)
    board = property(lambda self: self.env.board)

    # ------------------------------------------------------------------ internals
    def _settle(self, obs, info, acc, forced):
        """Auto-play forced moves (hybrid mode), then annotate the resulting state."""
        prob = None
        while not self.env.terminated:
            prob = self.solver.analyze(obs)
            raw_mask = info["action_mask"]
            if not self.auto_play:
                break
            if self.env.first_click:
                a = self.expert.act_from_prob(prob, raw_mask)  # canonical opening (a corner)
            else:
                safe = np.flatnonzero(raw_mask & (prob == 0.0))
                if safe.size == 0:
                    break
                a = int(safe[0])
            obs, r, _, _, info = self.env.step(a)
            acc += r
            forced += 1
        if self.env.terminated:
            prob = None  # nothing left to analyse
        mask = info["action_mask"]
        if prob is not None and self.mask_certain:
            m2 = mask & ~(prob == 1.0)
            mask = m2 if m2.any() else mask
        self._prob, self._mask = (prob if prob is not None else np.full_like(self._prob, np.nan)), mask
        info = {**info, "action_mask": mask, "forced_moves": forced}
        if prob is not None:
            info["prob"] = prob
            info["expert_mask"] = self.expert.expert_set(prob, mask)
        if self.use_probs:
            obs = add_prob_channel(obs, prob)
        return obs, info, acc

    def _reward(self, acc: float, terminated: bool) -> float:
        if self.reward_mode == "win":
            return float(self.env.won) if terminated else 0.0
        return float(acc)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.env.reset(seed=seed)
        obs, info, _ = self._settle(obs, info, 0.0, 0)
        while self.env.terminated:  # logic alone solved the board: nothing for the agent to decide
            obs, info = self.env.reset()  # redraw (continues the RNG stream)
            obs, info, _ = self._settle(obs, info, 0.0, 0)
        return obs, info

    def step(self, action):
        action = int(action)
        if not self._mask[action]:
            raise ValueError(f"action {action} is not legal in the current state")
        guess_prob = float(self._prob[action]) if not np.isnan(self._prob[action]) else float("nan")
        legal_p = self._prob[self._mask]
        min_prob = float(np.nanmin(legal_p)) if legal_p.size and not np.isnan(legal_p).all() else float("nan")
        obs, r, term, trunc, info = self.env.step(action)
        acc, forced = r, 0
        if not (term or trunc):
            obs, info, acc = self._settle(obs, info, acc, forced)
            forced = info["forced_moves"]
        else:
            self._mask = np.zeros_like(self._mask)
            if self.use_probs:
                obs = add_prob_channel(obs, None)
            info = {**info, "forced_moves": 0}
        term = self.env.terminated
        trunc = (not term) and not info["action_mask"].any()
        info.update(guess_prob=guess_prob, min_prob=min_prob, won=self.env.won, lost=self.env.lost)
        return obs, self._reward(acc, term), term, trunc, info


def make_env(cfg, hybrid=False, use_probs=False, reward_mode="env", annotate=False):
    """Plain env when nothing from the solver is needed (fastest), else a SolverEnv."""
    if hybrid or use_probs or annotate or reward_mode != "env":
        return SolverEnv(cfg.width, cfg.height, cfg.num_mines, auto_play=hybrid,
                         use_probs=use_probs, reward_mode=reward_mode)
    return MinesweeperEnv(cfg.width, cfg.height, cfg.num_mines)


# ============================================================================
# REPLAY: within-game EpisodeBuffer + between-games prioritised n-step buffer (DQfD)
# ============================================================================
class EpisodeBuffer:
    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.obs, self.mask, self.action, self.reward, self.expert = [], [], [], [], []

    def add(self, obs, mask, action, reward, expert_mask=None) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.mask.append(np.asarray(mask, dtype=bool))
        self.action.append(int(action))
        self.reward.append(float(reward))
        self.expert.append(None if expert_mask is None else np.asarray(expert_mask, dtype=bool))

    def __len__(self) -> int:
        return len(self.action)


@dataclass
class Batch:
    ix: np.ndarray
    obs: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    r1: torch.Tensor
    d1: torch.Tensor
    obs1: torch.Tensor
    mask1: torch.Tensor
    rn: torch.Tensor
    dn: torch.Tensor
    obsn: torch.Tensor
    maskn: torch.Tensor
    n_eff: torch.Tensor
    is_demo: torch.Tensor
    labeled: torch.Tensor
    expert: torch.Tensor
    weight: torch.Tensor


def _symmetries(h: int, w: int):
    """Board symmetries as (rot90 count, flip) pairs; non-square boards only allow k in {0, 2}."""
    ks = (0, 1, 2, 3) if h == w else (0, 2)
    return [(k, f) for k in ks for f in (False, True)]


def _apply(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x.flip(-1) if flip else x


class PrioritizedNStepReplay:
    def __init__(self, capacity, demo_capacity, obs_shape, n_actions, n_step, gamma,
                 alpha=0.4, eps_a=1e-3, eps_d=1.0, seed=0):
        self.cap, self.demo_cap = capacity, demo_capacity
        total = capacity + demo_capacity
        self.total, self.n_step, self.gamma = total, n_step, gamma
        self.alpha, self.eps_a, self.eps_d = alpha, eps_a, eps_d
        self.h, self.w = obs_shape[1:]
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((total, *obs_shape), dtype=np.uint8)  # obs * 255 (binary channels exact)
        self.mask = np.zeros((total, n_actions), dtype=bool)
        self.expert = np.zeros((total, n_actions), dtype=bool)
        self.action = np.zeros(total, dtype=np.int64)
        self.r1 = np.zeros(total, dtype=np.float32)
        self.rn = np.zeros(total, dtype=np.float32)
        self.d1 = np.zeros(total, dtype=np.float32)
        self.dn = np.zeros(total, dtype=np.float32)
        self.i1 = np.zeros(total, dtype=np.int64)
        self.in_ = np.zeros(total, dtype=np.int64)
        self.n_eff = np.ones(total, dtype=np.float32)
        self.is_demo = np.zeros(total, dtype=bool)
        self.labeled = np.zeros(total, dtype=bool)
        self.pa = np.zeros(total, dtype=np.float64)  # priority ** alpha; 0 = empty slot
        self.max_prio = 1.0
        self.demo_n, self.head, self.ring_n = 0, 0, 0

    def __len__(self) -> int:
        return self.demo_n + self.ring_n

    @property
    def demo_full(self) -> bool:
        return self.demo_n >= self.demo_cap

    # ------------------------------------------------------------------- writing
    def add_episode(self, ep: EpisodeBuffer, demo: bool = False) -> np.ndarray | None:
        """Store one finished game. Returns the buffer indices it occupies (None if it did not fit)."""
        L = len(ep)
        if L == 0:
            return None
        if demo:
            if self.demo_n + L > self.demo_cap:
                return None
            idx = self.demo_n + np.arange(L)
            self.demo_n += L
        else:
            if L > self.cap:
                raise ValueError("episode longer than the replay ring")
            idx = self.demo_cap + (self.head + np.arange(L)) % self.cap
            self.head = (self.head + L) % self.cap
            self.ring_n = min(self.ring_n + L, self.cap)

        r = np.asarray(ep.reward, dtype=np.float64)
        n = self.n_step
        self.obs[idx] = np.rint(np.stack(ep.obs) * 255).astype(np.uint8)
        self.mask[idx] = np.stack(ep.mask)
        self.action[idx] = ep.action
        self.is_demo[idx] = demo
        for t in range(L):
            i = idx[t]
            self.r1[i] = r[t]
            self.d1[i] = float(t == L - 1)  # a game always ends in a terminal / truncated state
            self.i1[i] = idx[min(t + 1, L - 1)]
            end = min(t + n, L)
            self.rn[i] = sum(self.gamma ** k * r[t + k] for k in range(end - t))
            self.n_eff[i] = end - t
            self.dn[i] = float(t + n >= L)
            self.in_[i] = idx[min(t + n, L - 1)]
            lab = ep.expert[t]
            self.labeled[i] = lab is not None
            self.expert[i] = lab if lab is not None else False
        self.pa[idx] = self.max_prio ** self.alpha
        return idx

    # ------------------------------------------------------------------- reading
    def sample(self, batch_size: int, beta: float, device, augment: bool = True) -> Batch:
        p = self.pa / self.pa.sum()
        ix = self.rng.choice(self.total, size=batch_size, p=p)
        w = (len(self) * p[ix]) ** (-beta)
        return self.gather(ix, w / w.max(), device, augment)

    def gather(self, ix: np.ndarray, weight: np.ndarray, device, augment: bool = True) -> Batch:
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device).div_(255.0)
        i1, in_ = self.i1[ix], self.in_[ix]
        b = Batch(
            ix=ix,
            obs=f(self.obs[ix]), mask=torch.as_tensor(self.mask[ix], device=device),
            action=torch.as_tensor(self.action[ix], device=device),
            r1=torch.as_tensor(self.r1[ix], device=device), d1=torch.as_tensor(self.d1[ix], device=device),
            obs1=f(self.obs[i1]), mask1=torch.as_tensor(self.mask[i1], device=device),
            rn=torch.as_tensor(self.rn[ix], device=device), dn=torch.as_tensor(self.dn[ix], device=device),
            obsn=f(self.obs[in_]), maskn=torch.as_tensor(self.mask[in_], device=device),
            n_eff=torch.as_tensor(self.n_eff[ix], device=device),
            is_demo=torch.as_tensor(self.is_demo[ix], device=device),
            labeled=torch.as_tensor(self.labeled[ix], device=device),
            expert=torch.as_tensor(self.expert[ix], device=device),
            weight=torch.as_tensor(weight, dtype=torch.float32, device=device),
        )
        return self._augment(b, device) if augment else b

    def _augment(self, b: Batch, device) -> Batch:
        """Apply one random board symmetry to the whole batch (the game is symmetric, so
        every transformed transition is as valid as the original)."""
        k, flip = _symmetries(self.h, self.w)[self.rng.integers(len(_symmetries(self.h, self.w)))]
        if k == 0 and not flip:
            return b
        H, W, A = self.h, self.w, self.n_actions
        grid = _apply(torch.arange(A, device=device).reshape(H, W), k, flip).flatten()
        inv = torch.empty_like(grid)
        inv[grid] = torch.arange(A, device=device)  # old flat index -> new flat index

        def sp(x):  # (B, A) per-tile tensors
            return _apply(x.reshape(-1, H, W), k, flip).reshape(-1, A)

        b.obs, b.obs1, b.obsn = (_apply(x, k, flip) for x in (b.obs, b.obs1, b.obsn))
        b.mask, b.mask1, b.maskn, b.expert = sp(b.mask), sp(b.mask1), sp(b.maskn), sp(b.expert)
        b.action = inv[b.action]
        return b

    def update_priorities(self, ix: np.ndarray, td_abs: np.ndarray) -> None:
        bonus = np.where(self.is_demo[ix], self.eps_d, self.eps_a)
        p = td_abs + bonus
        self.pa[ix] = p ** self.alpha
        self.max_prio = max(self.max_prio, float(p.max()))


# ============================================================================
# PPO NETWORK (same conv body as the DQN)
# ============================================================================

class MinesweeperActorCritic(nn.Module):
    """Same fully convolutional body as the DQN; returns (policy logits (B, H*W), value (B,)).
    Used by PPO. The value head pools (mean + max) over the board, then a small MLP."""

    def __init__(self, in_channels: int = 11, hidden_channels: int = 64, num_layers: int = 6):
        super().__init__()
        layers: list[nn.Module] = []
        c = in_channels
        for _ in range(num_layers):
            layers += [nn.Conv2d(c, hidden_channels, 3, padding=1), nn.ReLU(inplace=True)]
            c = hidden_channels
        self.body = nn.Sequential(*layers)
        self.policy = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.value = nn.Sequential(nn.Linear(2 * hidden_channels, 64), nn.ReLU(), nn.Linear(64, 1))
        for m in self.body:
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy.weight, 0.01)  # near-uniform initial policy
        nn.init.zeros_(self.policy.bias)

    def forward(self, x: torch.Tensor):
        h = self.body(x)
        logits = self.policy(h).flatten(1)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return logits, self.value(pooled).squeeze(1)


# ============================================================================
# ORIGINAL DQN PIECES
# ============================================================================

# =============================================================== replay buffer
class ReplayBuffer:
    """Stores D = (s, a, r, s', d, M') as preallocated arrays (obs are binary -> uint8)."""
 
    def __init__(self, capacity: int, obs_shape: tuple, n_actions: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.zeros((capacity, n_actions), dtype=bool)
        self.idx = 0
        self.size = 0
 
    def add(self, obs, action, reward, next_obs, done, next_mask) -> None:
        i = self.idx
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.next_masks[i] = next_mask
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
 
    def __len__(self) -> int:
        return self.size
 
    def sample(self, batch_size: int, device) -> tuple[torch.Tensor, ...]:
        ix = np.random.randint(0, self.size, size=batch_size)
        t = lambda a, dt: torch.as_tensor(a[ix], dtype=dt, device=device)
        return (
            t(self.obs, torch.float32),
            t(self.actions, torch.int64),
            t(self.rewards, torch.float32),
            t(self.next_obs, torch.float32),
            t(self.dones, torch.float32),
            t(self.next_masks, torch.bool),
        )
 
 
# ============================================================ DQN core pieces
def epsilon_at(step: int, cfg: Config) -> float:
    frac = min(1.0, step / cfg.eps_decay_steps)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
 
 
def select_action(net, obs, mask, eps, device) -> int:
    """Epsilon-greedy restricted to legal actions."""
    if random.random() < eps:
        return int(np.random.choice(np.flatnonzero(mask)))
    with torch.no_grad():
        x = torch.as_tensor(obs, device=device).unsqueeze(0)
        m = torch.as_tensor(mask, device=device).unsqueeze(0)
        return int(masked_argmax(net(x), m).item())
 
 
def dqn_loss(online, target, batch, gamma: float) -> torch.Tensor:
    s, a, r, s2, d, m2 = batch
    q = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        # Double DQN: online net picks the (masked) best action, target net scores it.
        a_star = mask_q(online(s2), m2).argmax(dim=1, keepdim=True)
        q_next = target(s2).gather(1, a_star).squeeze(1)
        y = r + gamma * (1.0 - d) * q_next  # terminal rows ignore q_next
    return F.smooth_l1_loss(q, y)  # Huber
 
 
def save_checkpoint(path: str, net, cfg: Config, **extra) -> None:
    torch.save({"model": net.state_dict(), "config": asdict(cfg), **extra}, path)
 



# ====================================================================== players
@dataclass
class Decision:
    action: int
    scores: list | None  # per-tile values for the "show values" overlay (None where not applicable)
    kind: str  # logic | guess | error | other   (error = a non-certain move although a certain-safe tile existed)
    p_move: float  # exact P(mine) of the chosen tile
    p_min: float  # lowest P(mine) among legal tiles
    prob: np.ndarray


class Player:
    """Anything that can play. decide(obs, mask) -> Decision.

    Every decision is annotated with the exact solver's probabilities (the "oracle"), so the same code
    measures how an agent plays (logic vs. guessing, risk taken) and feeds the window.

    kind  "solver" / "solver_random": the exact solver.   kind "net": a trained network.
    hybrid=True : certainly-safe tiles (and the opening click) are played by the solver and the net only
                  chooses at guess states, with certain mines masked out - exactly like SolverEnv.
    probs=True  : the solver's mine-probability map is appended as a 12th input channel.
    """

    def __init__(self, cfg, kind, net=None, algo="dqn", hybrid=False, probs=False, device="cpu", seed=0):
        self.kind, self.net, self.algo, self.hybrid, self.probs, self.device = kind, net, algo, hybrid, probs, device
        self.oracle = MineSolver(cfg.width, cfg.height, cfg.num_mines)
        guess = "random" if kind == "solver_random" else "safest"
        self.expert = SolverAgent(cfg.width, cfg.height, cfg.num_mines, guess=guess, seed=seed, solver=self.oracle)

    @torch.no_grad()
    def decide(self, obs, mask) -> Decision:
        prob = self.oracle.analyze(obs)
        safe_exists = bool((mask & (prob == 0.0)).any())
        scores = None
        if self.kind != "net":
            a = self.expert.act_from_prob(prob, mask)
            if self.kind == "solver":
                scores = [None if (not m or np.isnan(p)) else round(1.0 - float(p), 3) for p, m in zip(prob, mask)]
        elif self.hybrid and (safe_exists or bool(obs[9].all())):  # forced move, or the canonical opening
            a = self.expert.act_from_prob(prob, mask)
        else:
            m = mask
            if self.hybrid:
                m2 = mask & ~(prob == 1.0)
                m = m2 if m2.any() else mask
            x = add_prob_channel(obs, prob) if self.probs else obs
            out = self.net(torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0))
            mt = torch.as_tensor(m, device=self.device).unsqueeze(0)
            if self.algo == "ppo":
                out = torch.softmax(out[0].masked_fill(~mt, -1e9), dim=1)  # policy probabilities
            a = int(masked_argmax(out, mt).item())
            scores = [round(float(v), 3) if ok else None for v, ok in zip(out[0].tolist(), m)]
        pa = float(prob[a])
        legal = prob[mask]
        p_min = float(np.nanmin(legal)) if legal.size and not np.isnan(legal).all() else float("nan")
        if np.isnan(pa):
            kind = "other"
        elif safe_exists:
            kind = "logic" if pa == 0.0 else "error"
        else:
            kind = "guess"
        return Decision(int(a), scores, kind, pa, p_min, prob)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a win rate."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def run_games(player: Player, cfg: Config, n_episodes: int, seed: int = 10_000) -> dict:
    """Play boards seeded seed..seed+n-1 and measure *how* the player plays, using the exact solver as oracle:
      excess_risk   mean [P(mine) of each guess - lowest P(mine) available]; 0 = always the safest guess
      guess_risk    mean P(mine) of the guesses (the forced-safe opening click is excluded)
      logic_errors  moves per game that were not certainly safe although a certainly-safe tile existed"""
    env = MinesweeperEnv(cfg.width, cfg.height, cfg.num_mines)
    wins, cleared, n_guess, n_err, risks, excess = [], [], [], [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed + i)
        done, g, e = False, 0, 0
        while not done:
            d = player.decide(obs, info["action_mask"])
            if not env.first_click:  # the first click is always safe (mine relocation)
                if d.kind == "guess":
                    g += 1
                    risks.append(d.p_move)
                    excess.append(d.p_move - d.p_min)
                elif d.kind == "error":
                    e += 1
            obs, _, term, trunc, info = env.step(d.action)
            done = term or trunc
        wins.append(env.won)
        cleared.append(env.revealed_safe / env.total_safe)
        n_guess.append(g)
        n_err.append(e)
    return {
        "win_rate": float(np.mean(wins)),
        "wins": int(np.sum(wins)),
        "n": n_episodes,
        "mean_cleared_fraction": float(np.mean(cleared)),
        "guesses": float(np.mean(n_guess)),
        "guess_risk": float(np.mean(risks)) if risks else float("nan"),
        "excess_risk": float(np.mean(excess)) if excess else float("nan"),
        "logic_errors": float(np.mean(n_err)),
    }


# ============================================================ checkpoint helpers
def save_ckpt(path, net, cfg: Config, spec: Spec, **extra) -> None:
    torch.save({"model": net.state_dict(), "config": asdict(cfg), "algo": spec.algo, "hybrid": spec.hybrid,
                "use_probs": spec.probs, "in_channels": spec.in_channels, **extra}, path)


def load_player(path: str, device: str = "cpu"):
    """Checkpoint from this file (or from the original train.py) -> (Player, Config, label)."""
    ck = torch.load(path, map_location=device)
    cfg = Config(**ck["config"])
    algo = ck.get("algo", "dqn")
    in_ch = ck.get("in_channels", 11)
    net = (MinesweeperActorCritic if algo == "ppo" else MinesweeperDQN)(
        in_ch, cfg.hidden_channels, cfg.num_conv_layers).to(device)
    net.load_state_dict(ck["model"])
    return Player(cfg, "net", net, algo, ck.get("hybrid", False), in_ch > 11, device), cfg


# ==================================================================== shared state
class SharedState:
    """Thread-safe mailbox between the training threads and the window."""

    def __init__(self, keys):
        self.lock = threading.Lock()
        self.replays: dict[str, dict] = {}  # method -> latest replay (never mutated after being set)
        self.evals: dict[str, list] = {k: [] for k in keys}  # method -> [eval record, ...]
        self.status: dict[str, str] = {k: "Starting..." for k in keys}
        self.finished: dict[str, bool] = {k: False for k in keys}
        self.stop = threading.Event()

    def set_replay(self, key, data):
        with self.lock:
            self.replays[key] = data

    def add_eval(self, key, rec):
        with self.lock:
            self.evals[key].append(rec)

    def set_status(self, key, text):
        with self.lock:
            self.status[key] = text

    def mark_finished(self, key):
        with self.lock:
            self.finished[key] = True


# ============================================================ per-method bookkeeping
class Run:
    """Evaluation, checkpoints, replay snapshots and status for one training thread."""

    def __init__(self, spec, cfg, ex, viz, shared, net, device, total):
        self.spec, self.cfg, self.ex, self.viz, self.shared, self.net, self.total = spec, cfg, ex, viz, shared, net, total
        self.player = Player(cfg, "net", net, spec.algo, spec.hybrid, spec.probs, device)
        self.viz_env = MinesweeperEnv(cfg.width, cfg.height, cfg.num_mines) if viz.enabled else None
        self.next_eval, self.next_viz, self.next_log = cfg.eval_every, viz.every, cfg.log_every
        self.best, self.n_push, self.step, self.games = -1.0, 0, 0, 0
        self.t0 = time.time()
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(os.path.join(cfg.log_dir, spec.key))
        except ImportError:
            self.writer = None

    def status(self, text):
        self.shared.set_status(self.spec.key, text)

    def push_replay(self, step):
        if self.viz_env is None:
            return
        self.n_push += 1
        label = f"{self.spec.label} - " + (f"step {step:,}" if step else "start of training")
        self.shared.set_replay(self.spec.key, build_replay(self.viz_env, self.player, self.viz.episodes, 0, label,
                                                           self.n_push))

    def evaluate(self, step, games):
        s = run_games(self.player, self.cfg, self.cfg.eval_episodes)
        rec = {**s, "step": step, "games": games}
        self.shared.add_eval(self.spec.key, rec)
        print(f"[{self.spec.key:>13s}] step {step:>9,d} | games {games:>8,d} | eval win {s['win_rate']:.3f} | "
              f"cleared {s['mean_cleared_fraction']:.3f} | excess risk {s['excess_risk']:+.3f} | "
              f"logic errors/game {s['logic_errors']:.2f} | {time.time() - self.t0:.0f}s", flush=True)
        if self.writer:
            for k in ("win_rate", "mean_cleared_fraction", "excess_risk", "guess_risk", "logic_errors"):
                if not np.isnan(s[k]):
                    self.writer.add_scalar(f"eval/{k}", s[k], step)
        save_ckpt(os.path.join(self.cfg.checkpoint_dir, f"{self.spec.key}_latest.pt"), self.net, self.cfg, self.spec,
                  step=step)
        if s["win_rate"] > self.best:
            self.best = s["win_rate"]
            save_ckpt(os.path.join(self.cfg.checkpoint_dir, f"{self.spec.key}_best.pt"), self.net, self.cfg, self.spec,
                      step=step)

    def tick(self, step, games, recent_win=None):
        """Call once per env step (DQN/DQfD) or per update (PPO). Cheap unless something is due."""
        self.step, self.games = step, games
        if step >= self.next_log:
            self.next_log = step + self.cfg.log_every
            w = f"  |  train win rate (last 100) {np.mean(recent_win):.2f}" if recent_win else ""
            self.status(f"Training {self.spec.label}: step {step:,} / {self.total:,}{w}")
            if self.writer and recent_win:
                self.writer.add_scalar("train/win_rate_100", float(np.mean(recent_win)), step)
        if self.viz_env is not None and step >= self.next_viz:
            self.next_viz = step + self.viz.every
            self.push_replay(step)
        if step >= self.next_eval:
            self.next_eval = step + self.cfg.eval_every
            self.evaluate(step, games)

    def finish(self, step, stopped):
        if stopped:
            save_ckpt(os.path.join(self.cfg.checkpoint_dir, f"{self.spec.key}_latest.pt"), self.net, self.cfg,
                      self.spec, step=step)
        self.push_replay(step)
        self.status(f"{self.spec.label}: training {'stopped' if stopped else 'finished'} at step {step:,}. "
                    f"Checkpoints in '{self.cfg.checkpoint_dir}/'.")
        print(f"[{self.spec.key:>13s}] training {'stopped' if stopped else 'finished'} at step {step:,}", flush=True)
        if self.writer:
            self.writer.close()


def run_baseline(spec, cfg, ex, viz, shared):
    player = Player(cfg, spec.algo, seed=cfg.seed)
    n = max(1000, cfg.eval_episodes)
    shared.set_status(spec.key, f"Evaluating baseline on {n} games...")
    s = run_games(player, cfg, n)
    shared.add_eval(spec.key, {**s, "step": 0, "games": 0})
    print(f"[{spec.key:>13s}] baseline over {n} games | win {s['win_rate']:.3f} | excess risk "
          f"{s['excess_risk']:+.3f} | guesses/game {s['guesses']:.2f}", flush=True)
    if viz.enabled:
        env = MinesweeperEnv(cfg.width, cfg.height, cfg.num_mines)
        shared.set_replay(spec.key, build_replay(env, player, viz.episodes, 0, spec.label, 1))
    shared.set_status(spec.key, f"Baseline: no training. Win rate {s['win_rate']:.3f} over {n} games.")


# ========================================================================== DQN
def train_dqn(spec, cfg, ex, viz, shared):
    """The original double DQN (unchanged logic from the first version of this file)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(cfg.seed)
    env = MinesweeperEnv(cfg.width, cfg.height, cfg.num_mines)
    n_actions, obs_shape = env.action_space.n, env.observation_space.shape
    online = MinesweeperDQN(11, cfg.hidden_channels, cfg.num_conv_layers).to(device)
    target = MinesweeperDQN(11, cfg.hidden_channels, cfg.num_conv_layers).to(device)
    target.load_state_dict(online.state_dict())
    optim = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_capacity, obs_shape, n_actions)
    run = Run(spec, cfg, ex, viz, shared, online, device, cfg.total_steps)
    run.push_replay(0)

    recent_win = deque(maxlen=100)
    grad_steps, games, step = 0, 0, 0
    obs, info = env.reset(seed=cfg.seed)
    stopped = False
    for step in range(1, cfg.total_steps + 1):
        if shared.stop.is_set():
            stopped, step = True, step - 1
            break
        eps = epsilon_at(step, cfg)
        if rng.random() < eps:
            action = int(rng.choice(np.flatnonzero(info["action_mask"])))
        else:
            action = select_action(online, obs, info["action_mask"], 0.0, device)
        next_obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        buffer.add(obs, action, reward, next_obs, done, info["action_mask"])
        obs = next_obs
        if done:
            games += 1
            recent_win.append(float(env.won))
            obs, info = env.reset()
        if len(buffer) >= cfg.learning_starts and step % cfg.train_freq == 0:
            loss = dqn_loss(online, target, buffer.sample(cfg.batch_size, device), cfg.gamma)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), cfg.grad_clip)
            optim.step()
            grad_steps += 1
            if grad_steps % cfg.target_update_every == 0:
                target.load_state_dict(online.state_dict())
        run.tick(step, games, recent_win)
    run.finish(step, stopped)


# ========================================================================= DQfD
def dqfd_loss(online, target, b: Batch, gamma, lam_n, lam_e, margin):
    """J = J_1step + lam_n * J_nstep + lam_e * J_E, with prioritised-replay importance weights.
    J_E is a *set-valued* large-margin loss: the best acceptable expert move must beat every other
    legal move by `margin` (the paper's single-action margin would force an arbitrary tie-break among
    equally good solver moves)."""
    q = online(b.obs)
    q_a = q.gather(1, b.action.unsqueeze(1)).squeeze(1)
    with torch.no_grad():  # double-DQN targets for the 1-step and n-step returns
        nxt, nmask = torch.cat([b.obs1, b.obsn]), torch.cat([b.mask1, b.maskn])
        a_star = mask_q(online(nxt), nmask).argmax(1, keepdim=True)
        q_next = target(nxt).gather(1, a_star).squeeze(1)
        q1, qn = q_next[: len(b.obs)], q_next[len(b.obs):]
        y1 = b.r1 + gamma * (1 - b.d1) * q1
        yn = b.rn + gamma ** b.n_eff * (1 - b.dn) * qn
    j1 = (b.weight * F.smooth_l1_loss(q_a, y1, reduction="none")).mean()
    jn = (b.weight * F.smooth_l1_loss(q_a, yn, reduction="none")).mean()
    ok = torch.where(b.labeled.unsqueeze(1), b.expert, b.mask)  # acceptable expert moves
    qm = q.masked_fill(~b.mask, float("-inf"))
    lhs = (qm + margin * (~ok).float()).max(1).values
    rhs = qm.masked_fill(~ok, float("-inf")).max(1).values
    je = (b.weight * (lhs - rhs) * b.labeled.float()).sum() / b.labeled.float().sum().clamp(min=1.0)
    td = (q_a - y1).abs().detach().cpu().numpy()
    return j1 + lam_n * jn + lam_e * je, td


def collect_demos(cfg, ex, spec, buffer, reward_mode, shared):
    env = SolverEnv(cfg.width, cfg.height, cfg.num_mines, auto_play=spec.hybrid, use_probs=spec.probs,
                    reward_mode=reward_mode)
    wins, g = 0, -1
    for g in range(ex.demo_games):
        if shared.stop.is_set():
            break
        obs, info = env.reset(seed=1_000_000 + g)  # disjoint from the evaluation seeds
        ep, done = EpisodeBuffer(), False
        while not done:
            a = env.expert.act_from_prob(info["prob"], info["action_mask"])
            nxt, r, term, trunc, info2 = env.step(a)
            ep.add(obs, info["action_mask"], a, r, info["expert_mask"])
            obs, info, done = nxt, info2, term or trunc
        wins += env.won
        if buffer.add_episode(ep, demo=True) is None:
            break
    print(f"[{spec.key:>13s}] demonstrations: {buffer.demo_n:,} transitions from {g + 1} games "
          f"(solver win rate {wins / max(1, g + 1):.3f})", flush=True)


def train_dqfd(spec, cfg, ex, viz, shared):
    """Deep Q-learning from Demonstrations (Hester et al. 2018) with the solver as expert.
    1) demonstrations  2) pre-training on them  3) self-play with prioritised n-step replay.
    Each finished game is written to the buffer as a block (within-game n-step returns) and then
    replayed once on its own (`episode_updates`); batches are drawn between games with priorities."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(cfg.seed)
    reward_mode = "win" if spec.hybrid else "env"
    margin = ex.margin if ex.margin >= 0 else (0.1 if reward_mode == "win" else 0.8)
    env = make_env(cfg, spec.hybrid, spec.probs, reward_mode, annotate=ex.expert_relabel)
    obs_shape, n_actions = env.observation_space.shape, env.action_space.n
    online = MinesweeperDQN(obs_shape[0], cfg.hidden_channels, cfg.num_conv_layers).to(device)
    target = MinesweeperDQN(obs_shape[0], cfg.hidden_channels, cfg.num_conv_layers).to(device)
    target.load_state_dict(online.state_dict())
    optim = torch.optim.Adam(online.parameters(), lr=cfg.lr, weight_decay=ex.weight_decay)
    buffer = PrioritizedNStepReplay(cfg.buffer_capacity, ex.demo_capacity, obs_shape, n_actions, ex.n_step, cfg.gamma,
                                    ex.per_alpha, ex.eps_a, ex.eps_d, cfg.seed)
    run = Run(spec, cfg, ex, viz, shared, online, device, cfg.total_steps)
    grad = [0]

    def grad_step(lam_e, beta, ix=None):
        if ix is None:
            batch = buffer.sample(cfg.batch_size, beta, device, ex.augment)
        else:
            batch = buffer.gather(ix, np.ones(len(ix)), device, ex.augment)
        loss, td = dqfd_loss(online, target, batch, cfg.gamma, ex.lambda_n, lam_e, margin)
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), cfg.grad_clip)
        optim.step()
        buffer.update_priorities(batch.ix, td)
        grad[0] += 1
        if grad[0] % cfg.target_update_every == 0:
            target.load_state_dict(online.state_dict())

    run.status("Collecting solver demonstrations...")
    collect_demos(cfg, ex, spec, buffer, reward_mode, shared)
    for i in range(1, ex.pretrain_steps + 1):
        if shared.stop.is_set():
            break
        grad_step(ex.lambda_expert, ex.per_beta0)
        if i % 250 == 0:
            run.status(f"Pre-training on demonstrations: {i:,} / {ex.pretrain_steps:,} gradient steps")
    target.load_state_dict(online.state_dict())
    run.push_replay(0)
    run.evaluate(0, 0)

    ep = EpisodeBuffer()
    obs, info = env.reset(seed=cfg.seed)
    recent_win, games, step, stopped = deque(maxlen=100), 0, 0, False
    for step in range(1, cfg.total_steps + 1):
        if shared.stop.is_set():
            stopped, step = True, step - 1
            break
        eps = ex.explore_eps_start + min(1.0, step / ex.explore_eps_decay_steps) * (
            ex.explore_eps_end - ex.explore_eps_start)
        lam_e = ex.lambda_expert + min(1.0, step / ex.expert_anneal_steps) * (ex.lambda_expert_final - ex.lambda_expert)
        beta = ex.per_beta0 + min(1.0, step / cfg.total_steps) * (1.0 - ex.per_beta0)
        mask = info["action_mask"]
        if rng.random() < eps:
            a = int(rng.choice(np.flatnonzero(mask)))
        else:
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                a = int(mask_q(online(x), torch.as_tensor(mask, device=device).unsqueeze(0)).argmax(1))
        nxt, r, term, trunc, info2 = env.step(a)
        ep.add(obs, mask, a, r, info.get("expert_mask") if ex.expert_relabel else None)
        obs, info = nxt, info2
        if term or trunc:
            games += 1
            recent_win.append(float(info.get("won", False)))
            ix = buffer.add_episode(ep)
            ep.clear()
            if ix is not None and len(buffer) >= cfg.learning_starts:
                for _ in range(ex.episode_updates):  # replay *within* the game just played
                    grad_step(lam_e, beta, ix=rng.choice(ix, size=cfg.batch_size))
            obs, info = env.reset()
        if len(buffer) >= cfg.learning_starts and step % cfg.train_freq == 0:
            grad_step(lam_e, beta)
        run.tick(step, games, recent_win)
    run.finish(step, stopped)


# =========================================================================== PPO
def train_ppo(spec, cfg, ex, viz, shared):
    """PPO with invalid-action masking: illegal tiles get logit -1e9, so they have probability 0 and no gradient.
    `total_steps` counts agent decisions summed over all parallel envs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reward_mode = "win" if spec.hybrid else "env"
    N, T = ex.ppo_envs, ex.ppo_rollout
    envs = [make_env(cfg, spec.hybrid, spec.probs, reward_mode) for _ in range(N)]
    obs_shape, A = envs[0].observation_space.shape, envs[0].action_space.n
    net = MinesweeperActorCritic(obs_shape[0], cfg.hidden_channels, cfg.num_conv_layers).to(device)
    optim = torch.optim.Adam(net.parameters(), lr=ex.ppo_lr, eps=1e-5)
    run = Run(spec, cfg, ex, viz, shared, net, device, cfg.total_steps)
    run.push_replay(0)

    obs_b = torch.zeros((T, N, *obs_shape), device=device)
    mask_b = torch.zeros((T, N, A), dtype=torch.bool, device=device)
    act_b = torch.zeros((T, N), dtype=torch.long, device=device)
    logp_b, rew_b, done_b, val_b = (torch.zeros((T, N), device=device) for _ in range(4))
    cur_obs, cur_mask = [], []
    for i, e in enumerate(envs):
        o, info = e.reset(seed=cfg.seed + i)
        cur_obs.append(o)
        cur_mask.append(info["action_mask"])
    next_obs = torch.as_tensor(np.stack(cur_obs), dtype=torch.float32, device=device)
    next_mask = torch.as_tensor(np.stack(cur_mask), device=device)
    next_done = torch.zeros(N, device=device)

    def log_probs(logits, mask):
        return torch.log_softmax(logits.masked_fill(~mask, -1e9), dim=1)

    recent_win, games, global_step, stopped = deque(maxlen=100), 0, 0, False
    n_updates = max(1, cfg.total_steps // (T * N))
    for update in range(1, n_updates + 1):
        if shared.stop.is_set():
            stopped = True
            break
        if ex.ppo_anneal_lr:
            for g in optim.param_groups:
                g["lr"] = ex.ppo_lr * (1.0 - (update - 1) / n_updates)
        for t in range(T):  # ------------------------------------------- rollout
            global_step += N
            obs_b[t], mask_b[t], done_b[t] = next_obs, next_mask, next_done
            with torch.no_grad():
                logits, value = net(next_obs)
                lp_all = log_probs(logits, next_mask)
                action = torch.multinomial(lp_all.exp(), 1).squeeze(1)
            act_b[t], val_b[t] = action, value
            logp_b[t] = lp_all.gather(1, action[:, None]).squeeze(1)
            acts = action.cpu().numpy()
            new_obs, new_mask, new_done = [], [], np.zeros(N, dtype=np.float32)
            for i, e in enumerate(envs):
                o, r, term, trunc, info = e.step(int(acts[i]))
                rew_b[t, i] = r
                if term or trunc:
                    new_done[i] = 1.0
                    games += 1
                    recent_win.append(float(info.get("won", False)))
                    o, info = e.reset()
                new_obs.append(o)
                new_mask.append(info["action_mask"])
            next_obs = torch.as_tensor(np.stack(new_obs), dtype=torch.float32, device=device)
            next_mask = torch.as_tensor(np.stack(new_mask), device=device)
            next_done = torch.as_tensor(new_done, device=device)

        with torch.no_grad():  # ------------------------------------------- GAE
            next_value = net(next_obs)[1]
            adv, last = torch.zeros_like(rew_b), 0.0
            for t in reversed(range(T)):
                nonterm, nv = (1.0 - next_done, next_value) if t == T - 1 else (1.0 - done_b[t + 1], val_b[t + 1])
                delta = rew_b[t] + ex.ppo_gamma * nv * nonterm - val_b[t]
                last = delta + ex.ppo_gamma * ex.ppo_gae * nonterm * last
                adv[t] = last
            ret = adv + val_b

        B = T * N  # ----------------------------------------------------- update
        f_obs, f_mask = obs_b.reshape(B, *obs_shape), mask_b.reshape(B, A)
        f_act, f_logp, f_adv, f_ret = act_b.reshape(B), logp_b.reshape(B), adv.reshape(B), ret.reshape(B)
        mb = B // ex.ppo_minibatches
        for _ in range(ex.ppo_epochs):
            perm, kl_stop = torch.randperm(B, device=device), False
            for s in range(0, B - mb + 1, mb):
                ix = perm[s: s + mb]
                logits, value = net(f_obs[ix])
                lp_all = log_probs(logits, f_mask[ix])
                logp = lp_all.gather(1, f_act[ix][:, None]).squeeze(1)
                entropy = -(lp_all.exp() * lp_all).sum(1).mean()
                log_ratio = logp - f_logp[ix]
                ratio = log_ratio.exp()
                a = f_adv[ix]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - ex.ppo_clip, 1 + ex.ppo_clip)).mean()
                vf = 0.5 * (value - f_ret[ix]).pow(2).mean()
                loss = pg + ex.ppo_vf * vf - ex.ppo_ent * entropy
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), ex.ppo_max_grad)
                optim.step()
                if ((ratio - 1) - log_ratio).mean().item() > ex.ppo_target_kl:
                    kl_stop = True
                    break
            if kl_stop:
                break
        run.tick(global_step, games, recent_win)
    run.finish(global_step, stopped)


# ================================================== recording games for the UI
def _snapshot(env, last, reward, scores, note):
    return {
        "visible": env.visible.tolist(),
        "flags": env.flags.astype(int).tolist(),
        "last": last,  # [row, col, "reveal"/"chord"] of the move that produced this state
        "reward": float(reward),
        "revealed": int(env.revealed_safe),
        "q": scores,  # agent's per-tile values at this state (None for illegal tiles / final state)
        "note": note,  # (kind, P(mine) of the move, lowest P(mine) available) for the move that produced this state
    }


def play_recorded_episode(env, player, seed):
    obs, info = env.reset(seed=seed)
    d = player.decide(obs, info["action_mask"])
    frames = [_snapshot(env, None, 0.0, d.scores, None)]
    done = False
    while not done:
        note = (d.kind, d.p_move, d.p_min) if not env.first_click else ("open", 0.0, 0.0)
        obs, reward, terminated, truncated, info = env.step(d.action)
        done = terminated or truncated
        last = [d.action // env.width, d.action % env.width, info["action_type"]]
        d = None if done else player.decide(obs, info["action_mask"])
        frames.append(_snapshot(env, last, reward, d.scores if d else None, note))
    return {
        "seed": seed,
        "frames": frames,
        "mines": [tuple(m) for m in np.argwhere(env.board).tolist()],
        "detonated": [tuple(map(int, t)) for t in env.detonated],
        "won": bool(env.won),
        "lost": bool(env.lost),
    }


def build_replay(env, player, n_episodes, seed, label, version) -> dict:
    return {
        "label": label,
        "version": version,
        "total_safe": env.total_safe,
        "mines": env.num_mines,
        "episodes": [play_recorded_episode(env, player, seed + i) for i in range(n_episodes)],
    }


# ============================================================== matplotlib UI
class ReplayWindow:
    COV, REV, NEW, BOOM = "#c7cdd4", "#fafaf9", "#fde68a", "#ef4444"
    NUM = {1: "#2563eb", 2: "#15803d", 3: "#dc2626", 4: "#1e3a8a",
           5: "#92400e", 6: "#0f766e", 7: "#44403c", 8: "#78716c"}
    METRICS = [("Win rate", "win_rate"), ("Tiles cleared", "mean_cleared_fraction"),
               ("Excess guess risk", "excess_risk"), ("Logic errors / game", "logic_errors")]
    METRIC_TITLE = {"win_rate": "Greedy evaluation: win rate",
                    "mean_cleared_fraction": "Greedy evaluation: fraction of safe tiles cleared",
                    "excess_risk": "Excess guess risk (0 = always the safest guess)",
                    "logic_errors": "Logic errors per game (non-certain move while a certain one existed)"}
    XAXES = [("Agent decisions", "step"), ("Training games", "games")]

    def __init__(self, shared, specs, width, height, total_steps=None, live=True):
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.patches import Circle, Rectangle
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider

        self.plt, self.shared, self.specs, self.W, self.H, self.live = plt, shared, list(specs), width, height, live
        self.total_steps = total_steps
        self.by_key = {s.key: s for s in self.specs}
        self.sel = self.specs[0].key
        self.metric, self.xkey = "win_rate", "step"
        self.evals: dict = {}
        self.data = None
        self.pending = None
        self.ep, self.fi, self.held = 0, 0, 0
        self.playing = True
        self.show_q = False
        self.evals_seen = 0
        self.last_status = None
        self.cmap = plt.get_cmap("Blues")
        self.fs = max(5.0, min(15.0, 110.0 / max(width, height)))

        fig = self.fig = plt.figure(figsize=(14, 8.8))
        if getattr(fig.canvas, "manager", None) is not None:
            fig.canvas.manager.set_window_title("Minesweeper RL lab")

        # ---- board
        ax = self.ax = fig.add_axes([0.02, 0.20, 0.44, 0.75])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect("equal")
        ax.axis("off")
        self.cells = []
        for r in range(height):
            for c in range(width):
                x, y = c, height - 1 - r
                rect = Rectangle((x, y), 1, 1, facecolor=self.COV, edgecolor="#8a8f98", lw=1.2)
                ax.add_patch(rect)
                dot = Circle((x + 0.5, y + 0.5), 0.24, facecolor="#1f2937", edgecolor="none", zorder=3, visible=False)
                ax.add_patch(dot)
                ring = Rectangle((x, y), 1, 1, fill=False, lw=3, zorder=5, visible=False)
                ax.add_patch(ring)
                txt = ax.text(x + 0.5, y + 0.5, "", ha="center", va="center", zorder=4,
                              fontsize=self.fs, fontweight="bold")
                self.cells.append((rect, txt, dot, ring))

        # ---- text panel
        ax_t = fig.add_axes([0.49, 0.655, 0.49, 0.315])
        ax_t.axis("off")
        ax_t.text(0.0, 1.0, "Minesweeper RL lab", fontsize=16, fontweight="bold", va="top")
        self.sub_txt = ax_t.text(0.0, 0.915, "", fontsize=10, va="top", color="#555", style="italic")
        self.info_txt = ax_t.text(0.0, 0.83, "", fontsize=11, va="top", linespacing=1.5)
        self.status_txt = ax_t.text(0.0, 0.31, "", fontsize=13, va="top", fontweight="bold")
        self.train_txt = ax_t.text(0.0, 0.19, "", fontsize=9, va="top", color="#555")
        self.eval_txt = ax_t.text(0.0, 0.11, "", fontsize=9, va="top", color="#555")

        # ---- agent selector (radio): colours match the graph lines
        ax_m = fig.add_axes([0.49, 0.28, 0.19, 0.345], facecolor="#f8fafc")
        ax_m.set_title("Agent on board", fontsize=10, loc="left")
        self.rb = RadioButtons(ax_m, [s.label for s in self.specs], active=0)
        for lab, s in zip(self.rb.labels, self.specs):
            lab.set_color(s.color)
            lab.set_fontsize(9)
            lab.set_fontweight("bold")
        self.rb.on_clicked(self._on_method)

        # ---- comparison graph + its controls
        self.ax_prog = fig.add_axes([0.745, 0.375, 0.235, 0.235])
        if live:
            ax_k = fig.add_axes([0.70, 0.155, 0.16, 0.115], facecolor="#f8fafc")
            ax_k.set_title("Graph metric", fontsize=9, loc="left")
            self.rb_metric = RadioButtons(ax_k, [m[0] for m in self.METRICS], active=0)
            ax_x = fig.add_axes([0.87, 0.155, 0.11, 0.115], facecolor="#f8fafc")
            ax_x.set_title("x-axis", fontsize=9, loc="left")
            self.rb_x = RadioButtons(ax_x, [x[0] for x in self.XAXES], active=0)
            for rb in (self.rb_metric, self.rb_x):
                for lab in rb.labels:
                    lab.set_fontsize(8.5)
            self.rb_metric.on_clicked(self._on_metric)
            self.rb_x.on_clicked(self._on_x)
            self._redraw_graph()
        else:
            self.ax_prog.axis("off")

        # ---- controls
        def button(rect, label, cb, color="#e5e7eb"):
            b = Button(fig.add_axes(rect), label, color=color, hovercolor="#d1d5db")
            b.on_clicked(cb)
            return b

        self.b_back = button([0.02, 0.10, 0.06, 0.055], "< Back", lambda e: self._step(-1))
        self.b_play = button([0.085, 0.10, 0.08, 0.055], "Pause", lambda e: self._set_playing(not self.playing))
        self.b_next = button([0.17, 0.10, 0.06, 0.055], "Next >", lambda e: self._step(+1))
        self.b_game = button([0.235, 0.10, 0.09, 0.055], "Next game", lambda e: self._next_game())
        self.b_load = button([0.33, 0.10, 0.14, 0.055], "Agent is up to date", lambda e: self._load_pending())
        self.b_stop = None
        if live:
            self.b_stop = button([0.49, 0.10, 0.13, 0.055], "Stop training", self._on_stop, "#fecaca")
        self.s_speed = Slider(fig.add_axes([0.09, 0.045, 0.28, 0.022]), "Delay (ms)", 20, 1000, valinit=350, valstep=10)
        self.s_speed.on_changed(self._on_speed)
        self.chk = CheckButtons(fig.add_axes([0.49, 0.175, 0.19, 0.075], facecolor="#f8fafc"),
                                ["Show values on tiles"], [False])
        self.chk.on_clicked(self._on_q)
        fig.text(0.02, 0.012, "Blue ring = last move (orange = chord)  |  yellow = newly revealed  |  dashed ring = "
                 "agent's next pick (values on)  |  values: Q (DQN/DQfD), policy prob. (PPO), P(safe) (solver)  |  "
                 "arrow keys step, space plays/pauses", fontsize=8, color="#777", va="center")
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.anim = FuncAnimation(fig, self._tick, interval=int(self.s_speed.val), blit=False, cache_frame_data=False)

    # ------------------------------------------------------------ controls
    def show(self):
        self.plt.show()

    def _set_playing(self, on):
        self.playing = on
        self.b_play.label.set_text("Pause" if on else "Play")
        self.fig.canvas.draw_idle()

    def _on_speed(self, v):
        try:
            self.anim.event_source.interval = int(v)
        except Exception:
            pass

    def _on_q(self, _label):
        self.show_q = self.chk.get_status()[0]
        if self.data is not None:
            self._draw()
            self.fig.canvas.draw_idle()

    def _on_stop(self, _e):
        self.shared.stop.set()
        self.b_stop.label.set_text("Stopping...")
        self.fig.canvas.draw_idle()

    def _on_key(self, e):
        if e.key == "right":
            self._step(+1)
        elif e.key == "left":
            self._step(-1)
        elif e.key == " ":
            self._set_playing(not self.playing)

    def _on_method(self, label):
        self.sel = next(s.key for s in self.specs if s.label == label)
        self.pending, self.last_status = None, None
        with self.shared.lock:
            rep = self.shared.replays.get(self.sel)
        if rep is not None:
            self._apply(rep)
        else:
            self.data = None
            self.sub_txt.set_text(f"{self.by_key[self.sel].label}: no games yet...")
            self.info_txt.set_text("Waiting for the first games...")
            self.status_txt.set_text("")
            for rect, txt, dot, ring in self.cells:
                rect.set_facecolor(self.COV)
                txt.set_text("")
                dot.set_visible(False)
                ring.set_visible(False)
            self._set_load_button()
        self._update_eval_text()
        if self.live:
            self._redraw_graph()
        self.fig.canvas.draw_idle()

    def _on_metric(self, label):
        self.metric = dict(self.METRICS)[label]
        self._redraw_graph()
        self.fig.canvas.draw_idle()

    def _on_x(self, label):
        self.xkey = dict(self.XAXES)[label]
        self._redraw_graph()
        self.fig.canvas.draw_idle()

    def _forward(self):
        E = self.data["episodes"][self.ep]
        if self.fi < len(E["frames"]) - 1:
            self.fi += 1
            return True
        if self.ep < len(self.data["episodes"]) - 1:
            self.ep += 1
            self.fi = 0
            return True
        return False

    def _step(self, d):
        if self.data is None:
            return
        if d > 0:
            self._forward()
        elif self.fi > 0:
            self.fi -= 1
        elif self.ep > 0:
            self.ep -= 1
            self.fi = len(self.data["episodes"][self.ep]["frames"]) - 1
        self._draw()
        self.fig.canvas.draw_idle()

    def _next_game(self):
        if self.data is not None and self.ep < len(self.data["episodes"]) - 1:
            self.ep += 1
            self.fi = 0
            self.held = 0
            self._draw()
            self.fig.canvas.draw_idle()

    def _load_pending(self):
        if self.pending is not None:
            self._apply(self.pending)
            self.fig.canvas.draw_idle()

    def _set_load_button(self):
        if self.pending is not None:
            self.b_load.label.set_text("Load newer agent")
            self.b_load.ax.set_facecolor("#bfdbfe")
            self.b_load.color = "#bfdbfe"
        else:
            self.b_load.label.set_text("Agent is up to date")
            self.b_load.ax.set_facecolor("#e5e7eb")
            self.b_load.color = "#e5e7eb"

    # --------------------------------------------------------------- graph
    def _redraw_graph(self):
        ax, key, mkey = self.ax_prog, self.metric, self.xkey
        ax.clear()
        ax.set_autoscale_on(True)  # clear() keeps a previous set_xlim/set_ylim from turning autoscale off
        ax.set_title(self.METRIC_TITLE[key], fontsize=8.5)
        ax.set_xlabel(dict((v, k) for k, v in self.XAXES)[mkey].lower(), fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7.5)
        if key in ("win_rate", "mean_cleared_fraction"):
            ax.set_ylim(0, 1.02)
        if key == "excess_risk":
            ax.axhline(0, color="#9ca3af", lw=0.8)
        for s in self.specs:
            recs = self.evals.get(s.key, [])
            if not recs:
                continue
            sel = s.key == self.sel
            if s.baseline:
                ax.axhline(recs[-1][key], color=s.color, ls="--", lw=2.2 if sel else 1.2, alpha=1.0 if sel else 0.8)
                continue
            xs = [r[mkey] for r in recs]
            ys = [r[key] for r in recs]
            ax.plot(xs, ys, "o-", color=s.color, lw=2.8 if sel else 1.3, ms=4 if sel else 2.5,
                    alpha=1.0 if sel else 0.7, zorder=3 if sel else 2)
            if sel and key == "win_rate":
                lo = [wilson(r["wins"], r["n"])[0] for r in recs]
                hi = [wilson(r["wins"], r["n"])[1] for r in recs]
                ax.fill_between(xs, lo, hi, color=s.color, alpha=0.15, lw=0)
        ax.relim()  # clear() can leave stale data limits behind; rebuild them from what is plotted now
        ax.autoscale_view()
        if mkey == "step" and self.total_steps:
            ax.set_xlim(0, self.total_steps)
        if key in ("win_rate", "mean_cleared_fraction"):
            ax.set_ylim(0, 1.02)

    def _update_eval_text(self):
        recs = self.evals.get(self.sel, [])
        if not recs:
            self.eval_txt.set_text("")
            return
        r = recs[-1]
        lo, hi = wilson(r["wins"], r["n"])
        self.eval_txt.set_text(
            f"Latest evaluation ({r['n']} games): win {r['win_rate']:.1%} (95% CI {lo:.1%}-{hi:.1%})\n"
            f"excess guess risk {r['excess_risk']:+.3f} | guesses/game {r['guesses']:.2f} | "
            f"logic errors/game {r['logic_errors']:.2f}")

    # ------------------------------------------------------------ animation
    def _apply(self, rep):
        self.data = rep
        self.ep, self.fi, self.held = 0, 0, 0
        self.pending = None
        self._set_load_button()
        wins = sum(e["won"] for e in rep["episodes"])
        self.sub_txt.set_text(f"{rep['label']}   |   {wins}/{len(rep['episodes'])} games won, {rep['mines']} mines")
        self._draw()

    def _advance(self):
        E = self.data["episodes"][self.ep]
        if self.fi == len(E["frames"]) - 1:  # linger on the final board
            if self.held < 2:
                self.held += 1
                return False
            self.held = 0
        if not self._forward():
            if self.pending is not None:  # newer agent ready: switch to it
                self._apply(self.pending)
                return True
            if self.live:  # keep looping while training runs
                self.ep, self.fi = 0, 0
                self._draw()
                return True
            self._set_playing(False)
            return False
        self._draw()
        return True

    def _tick(self, _frame):
        changed = False
        with self.shared.lock:
            reps = dict(self.shared.replays)
            evals = {k: list(v) for k, v in self.shared.evals.items()}
            status = dict(self.shared.status)
            finished = dict(self.shared.finished)
        rep = reps.get(self.sel)
        if rep is not None:
            if self.data is None:
                self._apply(rep)
                changed = True
            elif rep["version"] != self.data["version"] and (
                    self.pending is None or self.pending["version"] != rep["version"]):
                self.pending = rep
                self._set_load_button()
                changed = True
        n_ev = sum(len(v) for v in evals.values())
        if self.live and n_ev != self.evals_seen:
            self.evals_seen, self.evals = n_ev, evals
            self._redraw_graph()
            self._update_eval_text()
            changed = True
        text = status.get(self.sel, "")
        if text != self.last_status:
            self.last_status = text
            self.train_txt.set_text(text)
            changed = True
        done = all(finished.get(s.key) for s in self.specs)
        if self.live and done and self.b_stop is not None and self.b_stop.label.get_text() != "Training done":
            self.b_stop.label.set_text("Training done")
            self.b_stop.ax.set_facecolor("#e5e7eb")
            self.b_stop.color = "#e5e7eb"
            changed = True
        if self.data is None:
            self.info_txt.set_text("Waiting for the first games...")
        elif self.playing and self._advance():
            changed = True
        if changed:
            self.fig.canvas.draw_idle()

    # -------------------------------------------------------------- drawing
    def _note_text(self, note):
        if note is None:
            return "Move type: -"
        kind, p, pmin = note
        if kind == "open":
            return "Move type: opening click (always safe)"
        if kind == "logic":
            return "Move type: LOGIC - certainly safe"
        if kind == "error":
            return f"Move type: LOGIC ERROR - {p:.0%} mine although a certainly-safe tile existed"
        if kind == "guess":
            extra = "the safest option" if p <= pmin + 1e-9 else f"safest available was {pmin:.0%}"
            return f"Move type: GUESS - {p:.0%} chance of a mine ({extra})"
        return "Move type: chord"

    def _draw(self):
        W, H = self.W, self.H
        E = self.data["episodes"][self.ep]
        Fr = E["frames"][self.fi]
        P = E["frames"][self.fi - 1] if self.fi > 0 else None
        end = self.fi == len(E["frames"]) - 1
        mines = set(E["mines"]) if end else set()
        booms = set(E["detonated"]) if end else set()
        use_q = self.show_q and Fr["q"] is not None
        lo = hi = 0.0
        nxt = -1
        if use_q:
            vals = [v for v in Fr["q"] if v is not None]
            if vals:
                lo, hi = min(vals), max(vals)
                nxt = next(i for i, v in enumerate(Fr["q"]) if v == hi)

        for r in range(H):
            for c in range(W):
                i = r * W + c
                v = Fr["visible"][r][c]
                rect, txt, dot, ring = self.cells[i]
                rect.set_facecolor(self.COV)
                dot.set_visible(False)
                ring.set_visible(False)
                txt.set_text("")
                txt.set_fontsize(self.fs)
                txt.set_fontweight("bold")
                if v >= 0:
                    rect.set_facecolor(self.NEW if (P is not None and P["visible"][r][c] < 0) else self.REV)
                    if v > 0:
                        txt.set_text(str(v))
                        txt.set_color(self.NUM[v])
                elif (r, c) in booms:
                    rect.set_facecolor(self.BOOM)
                    dot.set_visible(True)
                elif Fr["flags"][r][c]:
                    txt.set_text("F")
                    txt.set_color("#dc2626")
                elif (r, c) in mines:
                    rect.set_facecolor(self.REV)
                    dot.set_visible(True)
                if use_q and Fr["q"][i] is not None:
                    t = (Fr["q"][i] - lo) / (hi - lo) if hi > lo else 0.5
                    rect.set_facecolor(self.cmap(0.12 + 0.55 * t))
                    txt.set_text(f"{Fr['q'][i]:.2f}")
                    txt.set_color("#0f172a")
                    txt.set_fontsize(self.fs * 0.5)
                    txt.set_fontweight("normal")
                    if i == nxt:
                        ring.set_edgecolor("#2563eb")
                        ring.set_linestyle("--")
                        ring.set_visible(True)
                if Fr["last"] and Fr["last"][0] == r and Fr["last"][1] == c:
                    ring.set_edgecolor("#ea580c" if Fr["last"][2] == "chord" else "#2563eb")
                    ring.set_linestyle("-")
                    ring.set_visible(True)

        total = sum(f["reward"] for f in E["frames"][: self.fi + 1])
        act = ("start" if not Fr["last"] else
               f"{'Chord' if Fr['last'][2] == 'chord' else 'Reveal'} at row {Fr['last'][0]}, col {Fr['last'][1]}")
        self.info_txt.set_text(
            f"Game {self.ep + 1}/{len(self.data['episodes'])}   Move {self.fi}/{len(E['frames']) - 1}\n"
            f"Last action: {act}\n"
            f"{self._note_text(Fr['note'])}\n"
            f"Reward: {Fr['reward']:+.2f}   (total {total:+.2f})\n"
            f"Safe tiles revealed: {Fr['revealed']} / {self.data['total_safe']}")
        if end:
            if E["won"]:
                self.status_txt.set_text("WON")
                self.status_txt.set_color("#15803d")
            else:
                self.status_txt.set_text("LOST - hit a mine" if E["lost"] else "Stopped (no legal moves)")
                self.status_txt.set_color("#b91c1c")
        else:
            self.status_txt.set_text("Playing")
            self.status_txt.set_color("#555555")


# ============================================================ entry points
def gui_available() -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed (python3 -m pip install matplotlib) - training without the window.")
        return False
    backend = plt.get_backend().lower()
    if backend in {"agg", "pdf", "ps", "svg", "cairo", "template", "pgf"} or "inline" in backend:
        print(f"matplotlib backend '{backend}' cannot open windows - training without the window.")
        return False
    return True


_COLORS = ["#2563eb", "#db2777", "#ea580c", "#15803d", "#7c3aed", "#0891b2", "#a16207"]


def run_replay(paths, viz) -> None:
    """Watch saved agents (checkpoints from this file or the original train.py) and/or the solver."""
    if not gui_available():
        return
    players, specs, cfg = {}, [], None
    for i, p in enumerate(paths):
        if p in ("solver", "solver_random"):
            c = cfg or CONFIG
            players[p] = Player(c, p)
            spec = Spec(p, "Solver: logic + " + ("safest" if p == "solver" else "random") + " guess",
                        "#111827" if p == "solver" else "#9ca3af", p)
        else:
            player, c = load_player(p, "cpu")
            if cfg is not None and (c.width, c.height, c.num_mines) != (cfg.width, cfg.height, cfg.num_mines):
                raise SystemExit(f"{p}: board {c.width}x{c.height}/{c.num_mines} differs from the first checkpoint")
            key = os.path.basename(p)
            players[key] = player
            spec = Spec(key, key, _COLORS[i % len(_COLORS)], "net")
        cfg = cfg or c
        specs.append(spec)
    shared = SharedState([s.key for s in specs])
    env = MinesweeperEnv(cfg.width, cfg.height, cfg.num_mines)
    for s in specs:
        shared.set_replay(s.key, build_replay(env, players[s.key], viz.episodes, 0, s.label, 1))
        shared.set_status(s.key, "Replay of a saved agent")
        shared.mark_finished(s.key)
    ReplayWindow(shared, specs, cfg.width, cfg.height, live=False).show()


def _method_thread(spec, cfg, ex, viz, shared) -> None:
    try:
        {"solver": run_baseline, "solver_random": run_baseline, "dqn": train_dqn,
         "dqfd": train_dqfd, "ppo": train_ppo}[spec.algo](spec, cfg, ex, viz, shared)
    except Exception:
        traceback.print_exc()
        shared.set_status(spec.key, f"{spec.label}: training crashed - see the terminal for the error")
    finally:
        shared.mark_finished(spec.key)


def print_summary(shared, specs) -> None:
    rows = []
    for s in specs:
        recs = shared.evals.get(s.key, [])
        if recs:
            rows.append((s, recs[-1]))
    if not rows:
        return
    print("\n" + "=" * 112)
    print(f"{'method':34s} {'win rate':>8s} {'95% CI':>15s} {'excess risk':>12s} {'guesses/g':>10s} "
          f"{'logic err/g':>12s} {'games':>8s} {'steps':>10s}")
    for s, r in rows:
        lo, hi = wilson(r["wins"], r["n"])
        print(f"{s.label[:34]:34s} {r['win_rate']:8.3f} [{lo:.3f},{hi:.3f}] {r['excess_risk']:+12.3f} "
              f"{r['guesses']:10.2f} {r['logic_errors']:12.2f} {r['games']:8,d} {r['step']:10,d}")
    print("(last evaluation of each method; baselines use >=1000 games, learners cfg.eval_episodes games)")


def run_training(cfg: Config, ex: Extra, viz: SimpleNamespace) -> None:
    all_specs = make_specs(ex)
    keys = [k.strip() for k in ex.methods.split(",") if k.strip()]
    bad = [k for k in keys if k not in all_specs]
    if bad:
        raise SystemExit(f"unknown method(s) {bad}; choose from {list(all_specs)}")
    specs = [all_specs[k] for k in keys]
    learners = sum(not s.baseline for s in specs)
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // max(1, learners)))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    shared = SharedState(keys)
    use_window = viz.enabled and gui_available()
    viz.enabled = use_window  # replay snapshots are only built when there is a window to show them
    threads = [threading.Thread(target=_method_thread, args=(s, cfg, ex, viz, shared), daemon=True) for s in specs]
    for t in threads:
        t.start()
    try:
        if use_window:
            ReplayWindow(shared, specs, cfg.width, cfg.height, total_steps=cfg.total_steps, live=True).show()
        if any(t.is_alive() for t in threads):
            if use_window:
                print("Window closed - training continues in the background (Ctrl+C to stop).")
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(0.5)
    except KeyboardInterrupt:
        shared.stop.set()
        for t in threads:
            t.join()
    print_summary(shared, specs)


def parse_args():
    """Any Config / Extra field can be overridden, e.g. --total_steps 100000 --num_mines 15 --methods dqn,ppo.
    Window options: --no-viz, --viz_episodes, --viz_every, --replay CHECKPOINT [CHECKPOINT ...]."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for cls, base in ((Config, CONFIG), (Extra, Extra())):
        for f in fields(cls):
            d = getattr(base, f.name)
            if isinstance(d, bool):
                p.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=None)
            else:
                p.add_argument(f"--{f.name}", type=type(d), default=None)
    p.add_argument("--no-viz", action="store_true", help="train without the live window")
    p.add_argument("--viz_episodes", type=int, default=5, help="games shown per window update")
    p.add_argument("--viz_every", type=int, default=2000, help="decisions between window updates (per method)")
    p.add_argument("--replay", nargs="+", default=None, metavar="CHECKPOINT",
                   help="don't train; watch saved agents (paths, or the words solver / solver_random)")
    args = vars(p.parse_args())
    viz = SimpleNamespace(enabled=not args.pop("no_viz"), episodes=args.pop("viz_episodes"),
                          every=args.pop("viz_every"))
    replay_paths = args.pop("replay")
    cfg_names, ex_names = {f.name for f in fields(Config)}, {f.name for f in fields(Extra)}
    cfg = replace(CONFIG, **{k: v for k, v in args.items() if k in cfg_names and v is not None})
    ex = replace(Extra(), **{k: v for k, v in args.items() if k in ex_names and v is not None})
    return cfg, ex, viz, replay_paths


if __name__ == "__main__":
    cfg, ex, viz, replay_paths = parse_args()
    if replay_paths:
        run_replay(replay_paths, viz)
    else:
        run_training(cfg, ex, viz)
