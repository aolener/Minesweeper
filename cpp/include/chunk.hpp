#pragma once
#include "constants.hpp"
#include <mutex>
#include <array>
#include <vector>

namespace minesweeper {

// alignas(64) ensures each chunk struct begins on its own cache-line boundary,
// preventing false sharing between worker threads modifying separate chunks.
struct alignas(CACHE_LINE_SIZE) Chunk {
    mutable std::mutex mtx;

    int chunk_id{0};
    int chunk_r{0};
    int chunk_c{0};
    int global_r{0}; // Top-left global coordinate of core
    int global_c{0};

    bool is_active{false};
    bool in_queue{false};
    bool is_completed{false};

    int covered_count{CHUNK_CORE_SIZE * CHUNK_CORE_SIZE};
    int flagged_count{0};

    // 27x27 local view:
    // [1..25][1..25] represents the 25x25 core.
    // [0, :], [26, :], [:, 0], [:, 26] are the 1-cell halo border.
    int8_t visible[CHUNK_VIEW_SIZE][CHUNK_VIEW_SIZE];
    uint8_t flags[CHUNK_VIEW_SIZE][CHUNK_VIEW_SIZE];
    int8_t adjacent[CHUNK_VIEW_SIZE][CHUNK_VIEW_SIZE];
    uint8_t mines[CHUNK_VIEW_SIZE][CHUNK_VIEW_SIZE];

    Chunk() {
        for (int r = 0; r < CHUNK_VIEW_SIZE; ++r) {
            for (int c = 0; c < CHUNK_VIEW_SIZE; ++c) {
                visible[r][c] = TILE_COVERED;
                flags[r][c] = 0;
                adjacent[r][c] = 0;
                mines[r][c] = 0;
            }
        }
    }

    // Coordinate conversion
    inline Coordinate local_to_global(int lr, int lc) const {
        return Coordinate{global_r + lr - HALO_SIZE, global_c + lc - HALO_SIZE};
    }

    inline Coordinate global_to_local(int gr, int gc) const {
        return Coordinate{gr - global_r + HALO_SIZE, gc - global_c + HALO_SIZE};
    }

    inline bool is_core(int lr, int lc) const {
        return lr >= HALO_SIZE && lr <= CHUNK_CORE_SIZE &&
               lc >= HALO_SIZE && lc <= CHUNK_CORE_SIZE;
    }

    // Boundary tile of the core (adjacent to halo)
    inline bool is_core_boundary(int lr, int lc) const {
        if (!is_core(lr, lc)) return false;
        return lr == HALO_SIZE || lr == CHUNK_CORE_SIZE ||
               lc == HALO_SIZE || lc == CHUNK_CORE_SIZE;
    }
};

} // namespace minesweeper
