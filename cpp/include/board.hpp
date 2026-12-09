#pragma once
#include "chunk.hpp"
#include <atomic>
#include <vector>
#include <memory>
#include <random>

namespace minesweeper {

class Board {
public:
    int width;
    int height;
    int chunks_x;
    int chunks_y;
    int total_chunks;
    int total_mines;
    int total_safe;

    // Ground truth boards
    std::vector<uint8_t> ground_truth_mines;     // 1 if mine, 0 otherwise
    std::vector<int8_t> ground_truth_adjacent;   // number of adjacent mines

    // 1600 chunks (40x40)
    std::vector<Chunk> chunks;

    std::atomic<bool> game_over{false};
    bool won{false};

    Board(int w = DEFAULT_BOARD_WIDTH, int h = DEFAULT_BOARD_HEIGHT, int mines = 200000);

    // Initialize board with random mines and calculate adjacent mine sums
    void reset(unsigned int seed = 42);

    // Coordinate helpers
    inline int global_index(int r, int c) const {
        return r * width + c;
    }

    inline bool in_bounds(int r, int c) const {
        return r >= 0 && r < height && c >= 0 && c < width;
    }

    inline int chunk_index(int cr, int cc) const {
        return cr * chunks_x + cc;
    }

    inline int get_chunk_for_global(int gr, int gc) const {
        if (!in_bounds(gr, gc)) return -1;
        int cr = gr / CHUNK_CORE_SIZE;
        int cc = gc / CHUNK_CORE_SIZE;
        return chunk_index(cr, cc);
    }

    // First click safe reveal at (gr, gc)
    void first_click(int gr, int gc, std::vector<int>& affected_chunks);

    // Apply reveal on global (gr, gc). Returns true if safe, false if mine detonated.
    bool apply_reveal(int gr, int gc, std::vector<int>& affected_chunks);

    // Apply flag on global (gr, gc)
    void apply_flag(int gr, int gc, std::vector<int>& affected_chunks);

    // Synchronize halo cells between adjacent chunks
    void sync_halo_for_chunk(int chunk_id);

private:
    void compute_adjacent_sums();
    void sync_cell_to_halos(int gr, int gc, int8_t vis, uint8_t flg);
    void push_unique_affected(std::vector<int>& affected_chunks, int cid) const;
};

} // namespace minesweeper
