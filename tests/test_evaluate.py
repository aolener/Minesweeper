"""Unit tests for evaluation loop and checkpoint persistence."""
import os
import tempfile
import unittest
import torch

from config import Config
from evaluate import evaluate_policy, load_checkpoint
from model import MinesweeperDQN
from train import save_checkpoint


class TestEvaluate(unittest.TestCase):
    def test_evaluate_policy_determinism_across_runs(self):
        """Verifies evaluation rollouts are deterministic when using identical seeds."""
        cfg = Config(width=4, height=4, num_mines=2, hidden_channels=16, num_conv_layers=2)
        net = MinesweeperDQN(11, cfg.hidden_channels, cfg.num_conv_layers)
        net.eval()

        # Run 5 episodes with seed 100
        stats1 = evaluate_policy(net, cfg, n_episodes=5, seed=100, device="cpu")
        stats2 = evaluate_policy(net, cfg, n_episodes=5, seed=100, device="cpu")

        self.assertEqual(stats1["win_rate"], stats2["win_rate"])
        self.assertEqual(stats1["mean_steps"], stats2["mean_steps"])
        self.assertAlmostEqual(stats1["mean_reward"], stats2["mean_reward"])
        self.assertAlmostEqual(stats1["mean_cleared_fraction"], stats2["mean_cleared_fraction"])

    def test_checkpoint_save_and_load_roundtrip(self):
        """Verifies checkpoint saving and loading restores weights and configuration identically."""
        cfg = Config(width=4, height=4, num_mines=2, hidden_channels=16, num_conv_layers=2, lr=5e-4)
        net = MinesweeperDQN(11, cfg.hidden_channels, cfg.num_conv_layers)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "test_model.pt")
            save_checkpoint(ckpt_path, net, cfg, step=1234)

            self.assertTrue(os.path.exists(ckpt_path))

            restored_net, restored_cfg = load_checkpoint(ckpt_path, device="cpu")

            # Check config matches
            self.assertEqual(restored_cfg.width, cfg.width)
            self.assertEqual(restored_cfg.height, cfg.height)
            self.assertEqual(restored_cfg.num_mines, cfg.num_mines)
            self.assertEqual(restored_cfg.lr, cfg.lr)

            # Check parameters match identically
            for p1, p2 in zip(net.parameters(), restored_net.parameters()):
                self.assertTrue(torch.equal(p1, p2))


if __name__ == "__main__":
    unittest.main()
