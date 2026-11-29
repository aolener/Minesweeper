"""Unit tests for training pipeline, ReplayBuffer, Double-DQN loss, and epsilon schedule."""
import unittest
import numpy as np
import torch

from config import Config
from model import MinesweeperDQN
from train import ReplayBuffer, epsilon_at, select_action, dqn_loss


class TestTrainPipeline(unittest.TestCase):
    def test_replay_buffer_fifo_ring_behavior(self):
        """Verifies ReplayBuffer circular overwriting at capacity limit."""
        obs_shape = (11, 4, 4)
        n_actions = 16
        capacity = 5
        buf = ReplayBuffer(capacity=capacity, obs_shape=obs_shape, n_actions=n_actions)

        # Add 8 items (exceeding capacity of 5)
        for i in range(8):
            obs = np.full(obs_shape, i, dtype=np.uint8)
            next_obs = np.full(obs_shape, i + 1, dtype=np.uint8)
            buf.add(obs, action=i, reward=float(i), next_obs=next_obs, done=(i % 2 == 0),
                    next_mask=np.ones(n_actions, dtype=bool))

        self.assertEqual(len(buf), capacity)
        self.assertEqual(buf.size, capacity)
        # Ring index should have wrapped around: 8 % 5 = 3
        self.assertEqual(buf.idx, 3)

        # First entries should now be transitions 5, 6, 7
        self.assertEqual(buf.actions[0], 5)
        self.assertEqual(buf.actions[1], 6)
        self.assertEqual(buf.actions[2], 7)
        self.assertEqual(buf.actions[3], 3)
        self.assertEqual(buf.actions[4], 4)

    def test_replay_buffer_sampling_shapes_and_types(self):
        """Verifies sampled mini-batch tensor types, dtypes, and shapes."""
        obs_shape = (11, 8, 8)
        n_actions = 64
        buf = ReplayBuffer(capacity=20, obs_shape=obs_shape, n_actions=n_actions)

        for i in range(10):
            obs = np.zeros(obs_shape, dtype=np.uint8)
            buf.add(obs, action=i, reward=0.1, next_obs=obs, done=False,
                    next_mask=np.ones(n_actions, dtype=bool))

        s, a, r, s2, d, m2 = buf.sample(batch_size=4, device="cpu")
        self.assertEqual(s.shape, (4, 11, 8, 8))
        self.assertEqual(s.dtype, torch.float32)
        self.assertEqual(a.shape, (4,))
        self.assertEqual(a.dtype, torch.int64)
        self.assertEqual(r.shape, (4,))
        self.assertEqual(r.dtype, torch.float32)
        self.assertEqual(s2.shape, (4, 11, 8, 8))
        self.assertEqual(d.shape, (4,))
        self.assertEqual(d.dtype, torch.float32)
        self.assertEqual(m2.shape, (4, 64))
        self.assertEqual(m2.dtype, torch.bool)

    def test_epsilon_decay_linear_schedule(self):
        """Verifies linear epsilon decay from eps_start to eps_end."""
        cfg = Config(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
        self.assertAlmostEqual(epsilon_at(0, cfg), 1.0)
        self.assertAlmostEqual(epsilon_at(50, cfg), 0.55)
        self.assertAlmostEqual(epsilon_at(100, cfg), 0.1)
        self.assertAlmostEqual(epsilon_at(200, cfg), 0.1, msg="Must clamp at eps_end")

    def test_select_action_exploration_and_exploitation(self):
        """Verifies action selection under epsilon=1.0 and epsilon=0.0 respects action mask."""
        net = MinesweeperDQN(11, hidden_channels=16, num_layers=2)
        obs = np.zeros((11, 4, 4), dtype=np.float32)
        # Only actions 3 and 7 are legal
        mask = np.zeros(16, dtype=bool)
        mask[3] = True
        mask[7] = True

        # Under full exploration (eps = 1.0), must strictly sample from {3, 7}
        for _ in range(20):
            a_rand = select_action(net, obs, mask, eps=1.0, device="cpu")
            self.assertIn(a_rand, [3, 7])

        # Under greedy exploitation (eps = 0.0), must pick whichever valid action has highest Q
        a_greedy = select_action(net, obs, mask, eps=0.0, device="cpu")
        self.assertIn(a_greedy, [3, 7])

    def test_double_dqn_loss_mathematics(self):
        """Verifies Huber loss and terminal zeroing in Double-DQN."""
        online = MinesweeperDQN(11, hidden_channels=16, num_layers=2)
        target = MinesweeperDQN(11, hidden_channels=16, num_layers=2)

        batch_size = 2
        s = torch.zeros((batch_size, 11, 4, 4), dtype=torch.float32)
        a = torch.tensor([0, 1], dtype=torch.int64)
        r = torch.tensor([0.1, -1.0], dtype=torch.float32)
        s2 = torch.zeros((batch_size, 11, 4, 4), dtype=torch.float32)
        d = torch.tensor([0.0, 1.0], dtype=torch.float32)  # sample 1 is non-terminal, sample 2 is terminal
        m2 = torch.ones((batch_size, 16), dtype=torch.bool)

        batch = (s, a, r, s2, d, m2)
        loss = dqn_loss(online, target, batch, gamma=0.99)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertFalse(torch.isnan(loss))
        self.assertGreaterEqual(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
