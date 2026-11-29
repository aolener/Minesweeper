"""Unit tests for MinesweeperEnv (Gymnasium environment)."""
import unittest
import numpy as np

from minesweeper_env import MinesweeperEnv, COVERED


class TestMinesweeperEnv(unittest.TestCase):
    def setUp(self):
        self.env = MinesweeperEnv(width=8, height=8, num_mines=10)

    def test_init_validation(self):
        """Verifies boundary checks on width, height, and num_mines."""
        with self.assertRaises(ValueError):
            MinesweeperEnv(width=0, height=8, num_mines=5)
        with self.assertRaises(ValueError):
            MinesweeperEnv(width=8, height=-1, num_mines=5)
        with self.assertRaises(ValueError):
            MinesweeperEnv(width=4, height=4, num_mines=0)
        with self.assertRaises(ValueError):
            MinesweeperEnv(width=4, height=4, num_mines=16)

    def test_spatial_neighbors_and_convolutions(self):
        """Verifies neighbor coordinate generation and surrounding sum convolution."""
        # Corner tile has 3 neighbors
        corner_nbrs = self.env._compute_neighbors(0, 0)
        self.assertEqual(len(corner_nbrs), 3)
        self.assertCountEqual(corner_nbrs, [(0, 1), (1, 0), (1, 1)])

        # Edge tile has 5 neighbors
        edge_nbrs = self.env._compute_neighbors(0, 4)
        self.assertEqual(len(edge_nbrs), 5)

        # Center tile has 8 neighbors
        center_nbrs = self.env._compute_neighbors(4, 4)
        self.assertEqual(len(center_nbrs), 8)

        # Neighbor sum convolution
        grid = np.zeros((3, 3), dtype=bool)
        grid[1, 1] = True  # single center mine
        env3 = MinesweeperEnv(width=3, height=3, num_mines=1)
        sums = env3._neighbor_sum(grid)
        self.assertEqual(sums[1, 1], 0)  # center cell excludes itself
        for r in range(3):
            for c in range(3):
                if (r, c) != (1, 1):
                    self.assertEqual(sums[r, c], 1)

    def test_observation_tensor_geometry_and_one_hot_encoding(self):
        """Verifies observation tensor shape, dtype, and one-hot orthogonality."""
        obs, info = self.env.reset(seed=42)
        self.assertEqual(obs.shape, (11, 8, 8))
        self.assertEqual(obs.dtype, np.float32)

        # Channel 9 (covered) should be all 1s initially
        np.testing.assert_array_equal(obs[9], 1.0)

        # Channels 0-8 (revealed numbers) should be all 0s initially
        for k in range(9):
            np.testing.assert_array_equal(obs[k], 0.0)

        # Channel 10 (flags) should be all 0s initially
        np.testing.assert_array_equal(obs[10], 0.0)

        # One-hot check across channels 0-9: exactly one channel active per cell
        one_hot_sum = np.sum(obs[0:10], axis=0)
        np.testing.assert_array_equal(one_hot_sum, 1.0)

    def test_first_click_safety_mine_relocation(self):
        """Verifies that hitting a mine on first click relocates it without detonation."""
        self.env.reset(seed=123)
        # Force a mine under (0, 0)
        self.env.board[0, 0] = True
        self.env._update_adjacent()
        mine_count_before = int(np.sum(self.env.board))

        obs, reward, terminated, truncated, info = self.env.step(0)  # action 0 is (0, 0)

        self.assertFalse(self.env.board[0, 0], "Mine at (0, 0) should be relocated on first click")
        self.assertEqual(int(np.sum(self.env.board)), mine_count_before, "Total mines must remain constant")
        self.assertFalse(terminated, "First click must not terminate episode")
        self.assertFalse(self.env.lost, "First click must not result in a loss")
        self.assertGreater(reward, 0.0, "Safe reveal should grant positive reward")

    def test_zero_cascade_bfs_flood_reveal(self):
        """Verifies BFS flood fill on 0-tiles reveals safe connected regions."""
        env = MinesweeperEnv(width=5, height=5, num_mines=5)
        env.reset(seed=99)
        # Place a horizontal wall of mines across row 2 to isolate rows 3-4
        env.board.fill(False)
        for c in range(5):
            env.board[2, c] = True
        env._update_adjacent()

        # (0, 0) is well away from row 2, so adjacent count is 0
        self.assertEqual(env.adjacent[0, 0], 0)

        # Action 0 -> (0, 0)
        obs, reward, terminated, truncated, info = env.step(0)

        # Rows 0 and 1 should be revealed, while row 3 remains covered
        self.assertNotEqual(env.visible[0, 0], COVERED)
        self.assertNotEqual(env.visible[0, 1], COVERED)
        self.assertNotEqual(env.visible[1, 0], COVERED)
        self.assertEqual(env.visible[3, 0], COVERED)
        self.assertEqual(env.revealed_safe, 10)  # 5 in row 0 + 5 in row 1
        self.assertFalse(terminated, "Episode should not terminate as safe tiles remain in rows 3-4")
        self.assertAlmostEqual(reward, 0.1 * 10)

    def test_action_mask_validity_and_illegal_rejection(self):
        """Verifies action mask updates after reveals and rejects repeated clicks."""
        self.env.reset(seed=1)
        initial_mask = self.env.action_masks()
        self.assertTrue(np.all(initial_mask), "All tiles must be legal initially")

        # Reveal action 0 -> (0, 0)
        self.env.step(0)
        updated_mask = self.env.action_masks()
        self.assertFalse(updated_mask[0], "Revealed tile (0, 0) must be masked out as illegal")

        # Clicking (0, 0) again must raise ValueError
        with self.assertRaises(ValueError):
            self.env.step(0)

    def test_mine_detonation_terminal_state(self):
        """Verifies mine detonation terminates the game with -1.0 reward."""
        self.env.reset(seed=55)
        # Ensure first click safe by clicking a known safe tile or triggering first-click safety
        self.env.step(0)

        if not self.env.terminated:
            # Find a mine coordinate and click it
            mine_indices = np.flatnonzero(self.env.board)
            mine_action = int(mine_indices[0])

            obs, reward, terminated, truncated, info = self.env.step(mine_action)
            self.assertEqual(reward, -1.0)
            self.assertTrue(terminated)
            self.assertTrue(self.env.lost)
            self.assertFalse(self.env.won)
            self.assertIn(divmod(mine_action, self.env.width), self.env.detonated)

    def test_win_terminal_state_and_reward(self):
        """Verifies victory condition triggers bonus reward when all safe tiles are cleared."""
        # 2x2 board with 1 mine = 3 safe tiles
        env = MinesweeperEnv(width=2, height=2, num_mines=1)
        env.reset(seed=10)
        # Deterministically set mine at (1, 1)
        env.board.fill(False)
        env.board[1, 1] = True
        env._update_adjacent()

        # Step 1: click (0, 0)
        env.step(0)
        self.assertFalse(env.terminated)

        # Step 2: click (0, 1)
        env.step(1)
        self.assertFalse(env.terminated)

        # Step 3: click (1, 0) -> last safe tile
        obs, reward, terminated, truncated, info = env.step(2)
        self.assertTrue(terminated)
        self.assertTrue(env.won)
        self.assertFalse(env.lost)
        # Reward should include win bonus (1.0) + 0.1 * m
        self.assertGreaterEqual(reward, 1.0)

    def test_toggle_flag(self):
        """Verifies manual flag toggling protects tiles and updates flags array."""
        self.env.reset(seed=42)
        # Flag tile (1, 2)
        changed = self.env.toggle_flag(1, 2)
        self.assertTrue(changed)
        self.assertTrue(self.env.flags[1, 2])

        # Flagged tile should not be legal to reveal
        mask = self.env.action_masks()
        action_idx = 1 * self.env.width + 2
        self.assertFalse(mask[action_idx], "Flagged tile must be masked from reveal")

        # Unflag tile
        changed = self.env.toggle_flag(1, 2)
        self.assertTrue(changed)
        self.assertFalse(self.env.flags[1, 2])

    def test_render_ansi(self):
        """Verifies ANSI string rendering outputs a non-empty string."""
        env = MinesweeperEnv(width=4, height=4, num_mines=2, render_mode="ansi")
        env.reset(seed=7)
        rendered = env.render()
        self.assertIsInstance(rendered, str)
        self.assertGreater(len(rendered), 0)


if __name__ == "__main__":
    unittest.main()
