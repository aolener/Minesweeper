#pragma once
#include <cstdint>
#include <cstddef>

namespace minesweeper {

// Board geometry
constexpr int DEFAULT_BOARD_WIDTH = 1000;
constexpr int DEFAULT_BOARD_HEIGHT = 1000;
constexpr int CHUNK_CORE_SIZE = 25;       // Core chunk is 25x25
constexpr int HALO_SIZE = 1;              // 1-cell halo on each side
constexpr int CHUNK_VIEW_SIZE = 27;       // 25 + 2*1 = 27x27 local view

constexpr int DEFAULT_CHUNKS_X = DEFAULT_BOARD_WIDTH / CHUNK_CORE_SIZE;   // 40
constexpr int DEFAULT_CHUNKS_Y = DEFAULT_BOARD_HEIGHT / CHUNK_CORE_SIZE;  // 40
constexpr int DEFAULT_TOTAL_CHUNKS = DEFAULT_CHUNKS_X * DEFAULT_CHUNKS_Y; // 1600

// Tile representations
constexpr int8_t TILE_COVERED = -1;
constexpr int8_t TILE_OUT_OF_BOUNDS = -2;

// Cache line size for modern x86/ARM architectures
constexpr size_t CACHE_LINE_SIZE = 64;

// Action types
enum class ActionType : uint8_t {
    REVEAL = 0,
    FLAG = 1,
    CHORD = 2
};

struct Coordinate {
    int r;
    int c;

    bool operator==(const Coordinate& other) const {
        return r == other.r && c == other.c;
    }

    bool operator<(const Coordinate& other) const {
        if (r != other.r) return r < other.r;
        return c < other.c;
    }
};

} // namespace minesweeper
