#pragma once
#include "chunk.hpp"
#include <vector>
#include <random>
#include <future>
#include <memory>

namespace minesweeper {

// Request struct for batched GPU inference
struct InferenceRequest {
    int chunk_id;
    // 11 channels of 27x27 (8019 floats)
    std::vector<float> tensor;
    std::vector<bool> action_mask;
    std::promise<Coordinate> promise;
};

// Abstract interface for inference engines
class IInferenceEngine {
public:
    virtual ~IInferenceEngine() = default;

    // Given a chunk and candidate frontier moves, select an action coordinate (in local coords)
    virtual Coordinate predict(const Chunk& chunk, const std::vector<Coordinate>& legal_candidates) = 0;
};

// Baseline heuristic/probabilistic guesser (active before DQN is linked)
class HeuristicInferenceEngine : public IInferenceEngine {
private:
    std::mt19937 rng_{42};

public:
    HeuristicInferenceEngine() = default;
    explicit HeuristicInferenceEngine(unsigned int seed) : rng_(seed) {}

    Coordinate predict(const Chunk& chunk, const std::vector<Coordinate>& legal_candidates) override {
        if (legal_candidates.empty()) {
            return Coordinate{-1, -1};
        }

        // Heuristic: estimate mine probability by averaging remaining_mines / unrevealed_neighbors
        // across all adjacent number cells.
        double min_prob = 1e9;
        Coordinate best_coord = legal_candidates[0];

        for (const auto& coord : legal_candidates) {
            double total_prob = 0.0;
            int touching_numbers = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = coord.r + dr;
                    int nc = coord.c + dc;
                    int8_t val = chunk.visible[nr][nc];
                    if (val >= 0) { // revealed number
                        int flags = 0;
                        int covered = 0;
                        for (int ddr = -1; ddr <= 1; ++ddr) {
                            for (int ddc = -1; ddc <= 1; ++ddc) {
                                if (ddr == 0 && ddc == 0) continue;
                                int nnr = nr + ddr;
                                int nnc = nc + ddc;
                                if (chunk.flags[nnr][nnc]) flags++;
                                else if (chunk.visible[nnr][nnc] == TILE_COVERED) covered++;
                            }
                        }
                        if (covered > 0) {
                            int rem = std::max(0, val - flags);
                            total_prob += static_cast<double>(rem) / covered;
                            touching_numbers++;
                        }
                    }
                }
            }

            double avg_prob = (touching_numbers > 0) ? (total_prob / touching_numbers) : 0.2; // default 20%
            if (avg_prob < min_prob) {
                min_prob = avg_prob;
                best_coord = coord;
            }
        }

        return best_coord;
    }
};

// Helper: extracts the 11x27x27 observation tensor matching Python model.py
inline std::vector<float> extract_tensor(const Chunk& chunk) {
    // 11 channels x 27 x 27 = 8019 floats
    std::vector<float> tensor(11 * CHUNK_VIEW_SIZE * CHUNK_VIEW_SIZE, 0.0f);
    auto idx = [](int ch, int r, int c) {
        return ch * (CHUNK_VIEW_SIZE * CHUNK_VIEW_SIZE) + r * CHUNK_VIEW_SIZE + c;
    };

    for (int r = 0; r < CHUNK_VIEW_SIZE; ++r) {
        for (int c = 0; c < CHUNK_VIEW_SIZE; ++c) {
            int8_t v = chunk.visible[r][c];
            if (v >= 0 && v <= 8) {
                tensor[idx(v, r, c)] = 1.0f; // channels 0..8
            } else if (v == TILE_COVERED) {
                tensor[idx(9, r, c)] = 1.0f; // channel 9: covered
            }
            if (chunk.flags[r][c]) {
                tensor[idx(10, r, c)] = 1.0f; // channel 10: flags
            }
        }
    }
    return tensor;
}

} // namespace minesweeper
