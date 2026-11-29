"""Unit tests for MinesweeperDQN and masking functions."""
import unittest
import torch

from model import MinesweeperDQN, mask_q, masked_argmax


class TestMinesweeperModel(unittest.TestCase):
    def test_forward_tensor_shapes(self):
        """Verifies forward pass maps (B, 11, H, W) -> (B, H*W)."""
        net = MinesweeperDQN(in_channels=11, hidden_channels=32, num_layers=4)
        
        # Test 8x8 board
        x8 = torch.randn(4, 11, 8, 8)
        out8 = net(x8)
        self.assertEqual(out8.shape, (4, 64))

        # Test arbitrary spatial size 5x6
        x_custom = torch.randn(2, 11, 5, 6)
        out_custom = net(x_custom)
        self.assertEqual(out_custom.shape, (2, 30))

    def test_mask_q_penalization(self):
        """Verifies mask_q leaves valid Qs unchanged and sets invalid Qs to -inf."""
        q = torch.tensor([[2.5, 4.0, -1.0, 3.2]])
        mask = torch.tensor([[True, False, True, False]])

        q_hat = mask_q(q, mask)
        self.assertEqual(q_hat[0, 0].item(), 2.5)
        self.assertEqual(q_hat[0, 1].item(), float("-inf"))
        self.assertEqual(q_hat[0, 2].item(), -1.0)
        self.assertEqual(q_hat[0, 3].item(), float("-inf"))

    def test_masked_argmax_action_selection(self):
        """Verifies masked_argmax ignores higher Q-values if they are masked out."""
        # Index 1 has highest Q (10.0), but is masked out (False).
        # Index 3 has highest legal Q (3.0), and is valid (True).
        q = torch.tensor([
            [1.0, 10.0, 0.5, 3.0],
            [9.0, 2.0, 1.0, 0.0]
        ])
        mask = torch.tensor([
            [True, False, True, True],
            [False, True, True, False]
        ])

        best_actions = masked_argmax(q, mask)
        self.assertEqual(best_actions[0].item(), 3)  # selected 3.0 over 10.0 because 10.0 was masked
        self.assertEqual(best_actions[1].item(), 1)  # selected 2.0 over 9.0 because 9.0 was masked


if __name__ == "__main__":
    unittest.main()
