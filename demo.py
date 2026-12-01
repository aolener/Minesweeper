"""Interactive Parallel Minesweeper Live Visualizer Demo.
Replicates the visual interface shown in MinesweeperDemoImage.jpg:
  * 512 x 512 board divided into 4x4 worker blocks (128x128 each).
  * Color-coded worker block clusters with cross-boundary frontier cascades.
  * Coral dots for detected mines.
  * Real-time metrics card: Resolved %, Clues, Safe revealed, Mines flagged, Elapsed time.
  * 4x4 worker block palette chips.
"""
import time
import random
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.widgets import Button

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
MINE_CORAL = "#f87171"       # Coral red for flagged mines
ACTIVE_CLUE = "#5eead4"      # Teal outline for active clues

# 16 distinct block colors (4x4 grid in image)
BLOCK_COLORS = [
    "#254e70", "#f472b6", "#fde047", "#6ee7b7",
    "#fb923c", "#93c5fd", "#c084fc", "#2dd4bf",
    "#fef08a", "#86efac", "#334155", "#1e293b",
    "#e879f9", "#3b4252", "#fed7aa", "#bae6fd",
]

def hex_to_rgb(hex_str):
    hex_str = hex_str.lstrip("#")
    return [int(hex_str[i:i+2], 16) / 255.0 for i in (0, 2, 4)]

BLOCK_RGB = np.array([hex_to_rgb(c) for c in BLOCK_COLORS], dtype=np.float32)
CORAL_RGB = np.array(hex_to_rgb(MINE_CORAL), dtype=np.float32)
BG_RGB = np.array([11/255.0, 16/255.0, 26/255.0], dtype=np.float32) # Dark unrevealed cell


# -----------------------------------------------------------------------------
# Multi-Block Parallel Solver Engine (Python Simulation of Phase 2 Architecture)
# -----------------------------------------------------------------------------
class ParallelBoardSimulator:
    def __init__(self, size=512, blocks=4, mine_density=0.18, seed=42):
        self.size = size
        self.blocks = blocks
        self.block_size = size // blocks
        self.total_cells = size * size
        self.mine_density = mine_density
        self.seed = seed
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        np.random.seed(self.seed)
        random.seed(self.seed)

        # Ground truth mines
        num_mines = int(self.total_cells * self.mine_density)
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

        # Visible state: -1 = covered, 0..8 = revealed number
        self.visible = np.full((self.size, self.size), -1, dtype=np.int8)
        self.flags = np.zeros((self.size, self.size), dtype=bool)
        # Tracks which worker block revealed which cell (for multi-colored cluster display)
        self.owner_block = np.full((self.size, self.size), -1, dtype=np.int8)

        # Worker frontier queues: one active FIFO queue per block
        self.active_frontiers = [set() for _ in range(self.blocks * self.blocks)]
        self.safe_revealed_count = 0
        self.mines_flagged_count = 0
        self.clues_count = 0
        self.start_time = time.time()
        self.game_over = False

        # Kick off initial exploration by planting seed reveals in multiple blocks
        for br in range(self.blocks):
            for bc in range(self.blocks):
                bid = br * self.blocks + bc
                # Pick a safe cell near the center of each block
                center_r = br * self.block_size + self.block_size // 2
                center_c = bc * self.block_size + self.block_size // 2
                found = False
                for dr in range(-15, 16):
                    for dc in range(-15, 16):
                        r, c = center_r + dr, center_c + dc
                        if 0 <= r < self.size and 0 <= c < self.size:
                            if not self.mines[r, c] and self.adjacent[r, c] == 0:
                                self._reveal_cell(r, c, bid)
                                found = True
                                break
                    if found:
                        break
                if not found:
                    self._reveal_cell(center_r, center_c, bid)

    def _get_block_id(self, r, c):
        br = min(self.blocks - 1, max(0, r // self.block_size))
        bc = min(self.blocks - 1, max(0, c // self.block_size))
        return br * self.blocks + bc

    def _reveal_cell(self, r, c, worker_bid):
        if self.visible[r, c] != -1 or self.flags[r, c]:
            return
        if self.mines[r, c]:
            self.game_over = True
            return

        val = self.adjacent[r, c]
        self.visible[r, c] = val
        self.owner_block[r, c] = worker_bid
        self.safe_revealed_count += 1
        if val > 0:
            self.clues_count += 1
            self.active_frontiers[worker_bid].add((r, c))

        # BFS cascade for 0-tiles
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
                                nval = self.adjacent[nr, nc]
                                self.visible[nr, nc] = nval
                                n_bid = self._get_block_id(nr, nc)
                                self.owner_block[nr, nc] = n_bid
                                self.safe_revealed_count += 1
                                if nval > 0:
                                    self.clues_count += 1
                                    self.active_frontiers[n_bid].add((nr, nc))
                                elif nval == 0:
                                    queue.append((nr, nc))

    def step_parallel_workers(self, moves_per_worker=25):
        """Simulates parallel execution of all active worker blocks."""
        if self.game_over:
            return False

        made_progress = False

        for bid in range(self.blocks * self.blocks):
            if not self.active_frontiers[bid]:
                continue

            processed_clues = []
            clues_to_examine = list(self.active_frontiers[bid])
            random.shuffle(clues_to_examine)

            moves_done = 0
            for r, c in clues_to_examine:
                if moves_done >= moves_per_worker:
                    break

                val = self.visible[r, c]
                if val <= 0:
                    processed_clues.append((r, c))
                    continue

                # Count neighbors
                covered_nbrs = []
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

                remaining = val - flag_count

                # Rule 1A: All remaining covered neighbors are safe
                if remaining == 0 and covered_nbrs:
                    for nr, nc in covered_nbrs:
                        target_bid = self._get_block_id(nr, nc)
                        self._reveal_cell(nr, nc, target_bid)
                        made_progress = True
                        moves_done += 1
                    processed_clues.append((r, c))

                # Rule 1B: All remaining covered neighbors are mines
                elif remaining == len(covered_nbrs) and covered_nbrs:
                    for nr, nc in covered_nbrs:
                        self.flags[nr, nc] = True
                        self.mines_flagged_count += 1
                        made_progress = True
                        moves_done += 1
                    processed_clues.append((r, c))

                elif len(covered_nbrs) == 0:
                    processed_clues.append((r, c))

            for item in processed_clues:
                self.active_frontiers[bid].discard(item)

        return made_progress


# -----------------------------------------------------------------------------
# Matplotlib Live Demo Interface matching MinesweeperDemoImage.jpg
# -----------------------------------------------------------------------------
class MinesweeperDemoGUI:
    def __init__(self, size=512, blocks=4):
        self.engine = ParallelBoardSimulator(size=size, blocks=blocks)
        self.is_running = True
        self.size = size
        self.blocks = blocks

        # Setup high-resolution figure with dark canvas
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(15.5, 8.8), facecolor=BG_COLOR)
        if getattr(self.fig.canvas, "manager", None) is not None:
            self.fig.canvas.manager.set_window_title("Parallel Minesweeper - Live Multi-Worker Solver")

        # ---- Header Titles
        self.fig.text(0.50, 0.955, "Parallel Minesweeper", fontsize=24, fontweight="bold",
                      color=TEXT_WHITE, ha="center", va="top")
        self.fig.text(0.50, 0.915, "A live rule-based solver running across worker-owned board blocks",
                      fontsize=12, color=TEXT_LIGHT, ha="center", va="top")
        self.fig.text(0.295, 0.865, f"{size} × {size}  ·  {blocks}×{blocks} worker blocks",
                      fontsize=13, color=TEXT_LIGHT, ha="center", va="top")

        # ---- Left: Board Grid Axis
        # [left, bottom, width, height]
        self.ax_board = self.fig.add_axes([0.07, 0.08, 0.45, 0.77], facecolor=BG_COLOR)
        self.ax_board.set_xlim(0, size)
        self.ax_board.set_ylim(0, size)
        self.ax_board.set_aspect("equal")

        # Grid ticks matching the image (e.g. 0, 128, 256, 384, 512)
        step = size // blocks
        ticks = [i * step for i in range(blocks + 1)]
        self.ax_board.set_xticks(ticks)
        self.ax_board.set_yticks(ticks)
        self.ax_board.tick_params(colors=TEXT_MUTED, labelsize=9)
        self.ax_board.spines["top"].set_color(GRID_LINE)
        self.ax_board.spines["bottom"].set_color(GRID_LINE)
        self.ax_board.spines["left"].set_color(GRID_LINE)
        self.ax_board.spines["right"].set_color(GRID_LINE)

        # Worker block boundary grid lines
        for t in ticks[1:-1]:
            self.ax_board.axhline(t, color=GRID_LINE, lw=1.2, alpha=0.85)
            self.ax_board.axvline(t, color=GRID_LINE, lw=1.2, alpha=0.85)

        # Preallocate RGB buffer for ultra-fast rendering
        self.img_buffer = np.zeros((size, size, 3), dtype=np.float32)
        self.img_buffer[:, :] = BG_RGB
        self.im = self.ax_board.imshow(self.img_buffer, origin="lower", extent=[0, size, 0, size],
                                       interpolation="nearest")

        # ---- Right: Status & Worker Blocks Card Panel
        self.ax_card = self.fig.add_axes([0.62, 0.12, 0.32, 0.73], facecolor=BG_COLOR)
        self.ax_card.set_xlim(0, 1)
        self.ax_card.set_ylim(0, 1)
        self.ax_card.axis("off")

        # Card container with rounded rectangle
        card_box = FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.03,rounding_size=0.04",
                                  facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.6,
                                  transform=self.ax_card.transAxes, zorder=1)
        self.ax_card.add_patch(card_box)

        # --- Section 1: STATUS
        self.ax_card.text(0.08, 0.92, "STATUS", fontsize=15, fontweight="bold",
                          color=ACCENT_CYAN, va="top", zorder=2)

        # Resolved label & %
        self.ax_card.text(0.08, 0.835, "Resolved", fontsize=12, color=TEXT_LIGHT, va="center", zorder=2)
        self.txt_resolved_pct = self.ax_card.text(0.92, 0.835, "0.0%", fontsize=13, fontweight="bold",
                                                  color=TEXT_WHITE, ha="right", va="center", zorder=2)

        # Progress bar
        # Background bar
        pbar_bg = FancyBboxPatch((0.08, 0.77), 0.84, 0.032, boxstyle="round,pad=0.005,rounding_size=0.015",
                                 facecolor="#161f33", edgecolor="none", zorder=2)
        self.ax_card.add_patch(pbar_bg)
        # Filled bar
        self.pbar_fill = FancyBboxPatch((0.08, 0.77), 0.01, 0.032, boxstyle="round,pad=0.005,rounding_size=0.015",
                                        facecolor=ACCENT_CYAN, edgecolor="none", zorder=3)
        self.ax_card.add_patch(self.pbar_fill)

        # Metrics rows
        y_labels = [0.69, 0.62, 0.55, 0.48]
        labels = ["Clues", "Safe revealed", "Mines flagged", "Elapsed"]
        for y, l in zip(y_labels, labels):
            self.ax_card.text(0.08, y, l, fontsize=12, color=TEXT_LIGHT, va="center", zorder=2)

        self.txt_clues = self.ax_card.text(0.92, 0.69, "0", fontsize=12, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_safe = self.ax_card.text(0.92, 0.62, "0", fontsize=12, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_mines = self.ax_card.text(0.92, 0.55, "0", fontsize=12, color=TEXT_WHITE, ha="right", va="center", zorder=2)
        self.txt_elapsed = self.ax_card.text(0.92, 0.48, "0.0s", fontsize=12, color=TEXT_WHITE, ha="right", va="center", zorder=2)

        # Divider line
        self.ax_card.plot([0.08, 0.92], [0.42, 0.42], color=CARD_BORDER, lw=1.2, zorder=2)

        # --- Section 2: WORKER BLOCKS
        self.ax_card.text(0.08, 0.38, "WORKER BLOCKS", fontsize=14, fontweight="bold",
                          color=ACCENT_CYAN, va="top", zorder=2)

        # 4x4 color palette grid of rounded chips
        chip_w, chip_h = 0.17, 0.052
        gap_x, gap_y = 0.045, 0.018
        start_x, start_y = 0.14, 0.29

        for r in range(4):
            for c in range(4):
                bid = r * 4 + c
                cx = start_x + c * (chip_w + gap_x)
                cy = start_y - r * (chip_h + gap_y)
                chip_color = BLOCK_COLORS[bid]
                chip = FancyBboxPatch((cx, cy), chip_w, chip_h, boxstyle="round,pad=0.005,rounding_size=0.016",
                                      facecolor=chip_color, edgecolor="none", zorder=2)
                self.ax_card.add_patch(chip)

                # Chip text number
                # Choose black or white text depending on luminance
                rgb = BLOCK_RGB[bid]
                luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                txt_col = "#000000" if luminance > 0.55 else "#ffffff"
                self.ax_card.text(cx + chip_w / 2, cy + chip_h / 2, str(bid),
                                  fontsize=9, fontweight="bold", color=txt_col,
                                  ha="center", va="center", zorder=3)

        # Footer Legend
        self.ax_card.text(0.50, 0.04, "colored = reveal  ·  coral = mine  ·  outline = active clue",
                          fontsize=10, color=TEXT_LIGHT, ha="center", va="center", zorder=2)

        # ---- Controls
        self.btn_ax_play = self.fig.add_axes([0.62, 0.045, 0.14, 0.045])
        self.btn_play = Button(self.btn_ax_play, "Pause", color="#1e293b", hovercolor="#334155")
        self.btn_play.label.set_color(TEXT_WHITE)
        self.btn_play.label.set_fontweight("bold")
        self.btn_play.on_clicked(self._toggle_play)

        self.btn_ax_reset = self.fig.add_axes([0.80, 0.045, 0.14, 0.045])
        self.btn_reset = Button(self.btn_ax_reset, "New Board", color="#1e293b", hovercolor="#334155")
        self.btn_reset.label.set_color(TEXT_WHITE)
        self.btn_reset.label.set_fontweight("bold")
        self.btn_reset.on_clicked(self._reset_board)

        # Live Animation loop (35ms per frame)
        self.anim = FuncAnimation(self.fig, self._update_frame, interval=35, cache_frame_data=False)

    def _toggle_play(self, event):
        self.is_running = not self.is_running
        self.btn_play.label.set_text("Resume" if not self.is_running else "Pause")
        self.fig.canvas.draw_idle()

    def _reset_board(self, event):
        self.engine.reset(seed=random.randint(1, 999999))
        self.img_buffer[:, :] = BG_RGB
        self.im.set_data(self.img_buffer)
        self.fig.canvas.draw_idle()

    def _update_frame(self, frame):
        if self.is_running:
            # Advance parallel solver by a batch of moves
            self.engine.step_parallel_workers(moves_per_worker=35)

        # Update board raster image
        # 1. Revealed cells colored by worker owner
        rev_mask = self.engine.visible >= 0
        owners = self.engine.owner_block
        for bid in range(16):
            b_mask = rev_mask & (owners == bid)
            if np.any(b_mask):
                self.img_buffer[b_mask] = BLOCK_RGB[bid]

        # 2. Flagged mines in coral
        flag_mask = self.engine.flags
        if np.any(flag_mask):
            self.img_buffer[flag_mask] = CORAL_RGB

        self.im.set_data(self.img_buffer)

        # Update metrics
        cleared = self.engine.safe_revealed_count
        total_safe = self.engine.total_safe
        pct = (cleared / max(1, total_safe)) * 100.0

        self.txt_resolved_pct.set_text(f"{pct:.1f}%")
        self.pbar_fill.set_width(max(0.01, 0.84 * (pct / 100.0)))

        self.txt_clues.set_text(f"{self.engine.clues_count:,}")
        self.txt_safe.set_text(f"{cleared:,}")
        self.txt_mines.set_text(f"{self.engine.mines_flagged_count:,}")

        elapsed = time.time() - self.engine.start_time
        self.txt_elapsed.set_text(f"{elapsed:.1f}s")

        return [self.im, self.pbar_fill, self.txt_resolved_pct,
                self.txt_clues, self.txt_safe, self.txt_mines, self.txt_elapsed]

    def show(self):
        plt.show()


if __name__ == "__main__":
    demo = MinesweeperDemoGUI(size=512, blocks=4)
    demo.show()
