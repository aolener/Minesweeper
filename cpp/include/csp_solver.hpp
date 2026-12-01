#pragma once
#include "chunk.hpp"
#include <vector>
#include <algorithm>

namespace minesweeper {

struct CSPMove {
    Coordinate coord; // Local coordinate
    ActionType action;
};

struct CSPResult {
    std::vector<Coordinate> safe_reveals;
    std::vector<Coordinate> flags_to_set;
    bool has_active_frontier{false};
};

class CSPSolver {
public:
    // Solves local deterministic moves on a chunk's 27x27 view.
    // Operates on the chunk without requiring locks on neighbor chunks.
    static CSPResult solve(const Chunk& chunk) {
        CSPResult result;

        // Track already marked tiles in this pass to avoid duplicates
        bool marked_safe[CHUNK_VIEW_SIZE][CHUNK_VIEW_SIZE] = {false};
        bool marked_flag[CHUNK_VIEW_SIZE][CHUNK_VIEW_SIZE] = {false};

        // Cache for subset reduction: stores for each revealed cell its list of covered neighbors
        struct NumberCell {
            int r, c;
            int remaining_mines;
            std::vector<Coordinate> covered_nbrs;
        };
        std::vector<NumberCell> number_cells;

        // -------------------------------------------------------------
        // Pass 1: Single-Point Deductions
        // -------------------------------------------------------------
        for (int r = 1; r <= CHUNK_CORE_SIZE; ++r) {
            for (int c = 1; c <= CHUNK_CORE_SIZE; ++c) {
                int8_t val = chunk.visible[r][c];
                if (val < 0) continue; // Covered or out of bounds

                std::vector<Coordinate> covered;
                int flag_count = 0;

                // Inspect 3x3 Moore neighborhood in 27x27 view
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int nr = r + dr;
                        int nc = c + dc;
                        if (chunk.visible[nr][nc] == TILE_OUT_OF_BOUNDS) continue;

                        if (chunk.flags[nr][nc] || marked_flag[nr][nc]) {
                            flag_count++;
                        } else if (chunk.visible[nr][nc] == TILE_COVERED && !marked_safe[nr][nc]) {
                            covered.push_back(Coordinate{nr, nc});
                        }
                    }
                }

                if (!covered.empty()) {
                    result.has_active_frontier = true;
                }

                int remaining = val - flag_count;

                // Rule 1A: All remaining covered are safe
                if (remaining == 0 && !covered.empty()) {
                    for (const auto& coord : covered) {
                        if (!marked_safe[coord.r][coord.c]) {
                            marked_safe[coord.r][coord.c] = true;
                            result.safe_reveals.push_back(coord);
                        }
                    }
                }
                // Rule 1B: All remaining covered are mines
                else if (remaining == static_cast<int>(covered.size()) && !covered.empty()) {
                    for (const auto& coord : covered) {
                        if (!marked_flag[coord.r][coord.c]) {
                            marked_flag[coord.r][coord.c] = true;
                            result.flags_to_set.push_back(coord);
                        }
                    }
                }
                // Save for Pass 2 (subset reduction) if still unresolved
                else if (remaining > 0 && !covered.empty()) {
                    number_cells.push_back(NumberCell{r, c, remaining, covered});
                }
            }
        }

        // If Single-Point deductions found moves, return immediately for fast loop
        if (!result.safe_reveals.empty() || !result.flags_to_set.empty()) {
            return result;
        }

        // -------------------------------------------------------------
        // Pass 2: Subset Overlap Reductions
        // -------------------------------------------------------------
        for (size_t i = 0; i < number_cells.size(); ++i) {
            for (size_t j = i + 1; j < number_cells.size(); ++j) {
                const auto& cell_A = number_cells[i];
                const auto& cell_B = number_cells[j];

                // Check distance: only adjacent/near numbers can share covered neighbors
                if (std::abs(cell_A.r - cell_B.r) > 2 || std::abs(cell_A.c - cell_B.c) > 2) {
                    continue;
                }

                // Check if A.covered is a subset of B.covered (or vice versa)
                const NumberCell* sub = nullptr;
                const NumberCell* sup = nullptr;

                if (is_subset(cell_A.covered_nbrs, cell_B.covered_nbrs)) {
                    sub = &cell_A;
                    sup = &cell_B;
                } else if (is_subset(cell_B.covered_nbrs, cell_A.covered_nbrs)) {
                    sub = &cell_B;
                    sup = &cell_A;
                }

                if (sub != nullptr && sup != nullptr) {
                    int diff_mines = sup->remaining_mines - sub->remaining_mines;
                    auto diff_cells = set_difference(sup->covered_nbrs, sub->covered_nbrs);

                    // If remaining mine delta is 0, all tiles in difference are safe
                    if (diff_mines == 0 && !diff_cells.empty()) {
                        for (const auto& coord : diff_cells) {
                            if (!marked_safe[coord.r][coord.c]) {
                                marked_safe[coord.r][coord.c] = true;
                                result.safe_reveals.push_back(coord);
                            }
                        }
                    }
                    // If mine delta matches size of difference, all are mines
                    else if (diff_mines == static_cast<int>(diff_cells.size()) && !diff_cells.empty()) {
                        for (const auto& coord : diff_cells) {
                            if (!marked_flag[coord.r][coord.c]) {
                                marked_flag[coord.r][coord.c] = true;
                                result.flags_to_set.push_back(coord);
                            }
                        }
                    }
                }
            }
        }

        return result;
    }

private:
    static bool is_subset(const std::vector<Coordinate>& sub, const std::vector<Coordinate>& sup) {
        if (sub.size() > sup.size()) return false;
        for (const auto& s : sub) {
            if (std::find(sup.begin(), sup.end(), s) == sup.end()) {
                return false;
            }
        }
        return true;
    }

    static std::vector<Coordinate> set_difference(const std::vector<Coordinate>& sup, const std::vector<Coordinate>& sub) {
        std::vector<Coordinate> diff;
        for (const auto& s : sup) {
            if (std::find(sub.begin(), sub.end(), s) == sub.end()) {
                diff.push_back(s);
            }
        }
        return diff;
    }
};

} // namespace minesweeper
