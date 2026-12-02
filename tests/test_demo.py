"""Unit tests for the parallel hybrid CSP + DQfD demo engine in demo.py."""
import os
import tempfile
import unittest
from dataclasses import asdict

import numpy as np
import torch

from config import Config
from demo import HybridDQfDGuesser, ParallelBoardSimulator
from model import MinesweeperDQN


class TestParallelDemo(unittest.TestCase):
    def test_seed_safety_on_reset(self):
        """Reset must never detonate a mine on initial block seeds."""
        for seed in range(10):
            sim = ParallelBoardSimulator(
                size=32, blocks=4, mine_density=0.25, seed=seed,
                strict_mode=True, guesser=HybridDQfDGuesser(checkpoint_path="__none__"),
            )
            self.assertFalse(sim.game_over)
            self.assertEqual(sim.mine_hits, 0)
            self.assertGreater(sim.safe_revealed_count, 0)

    def test_subset_overlap_deduction_pass2(self):
        """Pass 2 must deduce coupled 1-2-1 overlap constraints without guessing."""
        sim = ParallelBoardSimulator(
            size=8, blocks=2, mine_density=0.1, seed=1,
            guesser=HybridDQfDGuesser(checkpoint_path="__none__"),
        )
        # Construct deterministic 1-2-1 board row:
        # Row 0: mines at (0, 0) and (0, 2); (0, 1) is safe.
        # Row 1: revealed numbers 1, 2, 1 at (1, 0), (1, 1), (1, 2) -> all neighbors below already revealed.
        sim.mines[:] = False
        sim.mines[0, 0] = True
        sim.mines[0, 2] = True
        sim.adjacent[:] = 0
        sim.adjacent[0, 1] = 2
        sim.total_mines = 2
        sim.total_safe = 62
        sim.visible[:] = 0
        sim.visible[0, :3] = -1
        sim.visible[1, 0] = 1
        sim.visible[1, 1] = 2
        sim.visible[1, 2] = 1
        sim.flags[:] = False
        sim.detonated[:] = False
        for f in sim.active_frontiers:
            f.clear()
        sim.active_frontiers[0].update({(1, 0), (1, 1), (1, 2)})

        progressed = sim._pass2_subset_reduction()
        self.assertTrue(progressed)
        self.assertTrue(sim.flags[0, 0])
        self.assertTrue(sim.flags[0, 2])
        # Next single-point pass reveals (0, 1) now that (0, 0) and (0, 2) are flagged
        sim._pass1_single_point(moves_per_worker=10)
        self.assertEqual(sim.visible[0, 1], 2)

    def test_full_solve_completes_board(self):
        """Full-solve mode with guessing must reach 100% resolved and flag all mines."""
        sim = ParallelBoardSimulator(
            size=48, blocks=4, mine_density=0.18, seed=7,
            strict_mode=False, guesser=HybridDQfDGuesser(checkpoint_path="__none__"),
        )
        for _ in range(500):
            if sim.solved:
                break
            sim.step_parallel_workers(moves_per_worker=40)

        self.assertTrue(sim.solved)
        self.assertEqual(sim.safe_revealed_count, sim.total_safe)
        self.assertEqual(sim.mines_flagged_count, sim.total_mines)

    def test_dqfd_guesser_loads_12ch_checkpoint(self):
        """HybridDQfDGuesser loads a 12-channel dqfd_logic checkpoint and picks a valid candidate."""
        cfg = Config(width=8, height=8, num_mines=10, hidden_channels=16, num_conv_layers=2)
        net = MinesweeperDQN(12, cfg.hidden_channels, cfg.num_conv_layers)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "dqfd_logic_best.pt")
            torch.save(
                {
                    "model": net.state_dict(),
                    "config": asdict(cfg),
                    "algo": "dqfd",
                    "hybrid": True,
                    "use_probs": True,
                    "in_channels": 12,
                },
                ckpt_path,
            )
            guesser = HybridDQfDGuesser(checkpoint_path=ckpt_path, device="cpu")
            self.assertIsNotNone(guesser.net)
            self.assertEqual(guesser.in_channels, 12)

            visible = np.full((32, 32), -1, dtype=np.int8)
            visible[10, 10] = 1
            flags = np.zeros((32, 32), dtype=bool)
            candidates = [(10, 11), (11, 10), (11, 11)]
            local_probs = {(10, 11): 0.33, (11, 10): 0.33, (11, 11): 0.34}
            pick = guesser.choose_guess(visible, flags, candidates, local_probs, default_prob=0.18)
            self.assertIn(pick, candidates)


if __name__ == "__main__":
    unittest.main()
