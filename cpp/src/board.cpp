#include "board.hpp"
#include <algorithm>
#include <queue>
#include <iostream>

namespace minesweeper {

Board::Board(int w, int h, int mines)
    : width(w), height(h),
      chunks_x(w / CHUNK_CORE_SIZE),
      chunks_y(h / CHUNK_CORE_SIZE),
      total_chunks(chunks_x * chunks_y),
      total_mines(mines),
      total_safe(w * h - mines),
      ground_truth_mines(w * h, 0),
      ground_truth_adjacent(w * h, 0),
      chunks(total_chunks) {
    // Initialize chunk metadata
    for (int cr = 0; cr < chunks_y; ++cr) {
        for (int cc = 0; cc < chunks_x; ++cc) {
            int cid = chunk_index(cr, cc);
            chunks[cid].chunk_id = cid;
            chunks[cid].chunk_r = cr;
            chunks[cid].chunk_c = cc;
            chunks[cid].global_r = cr * CHUNK_CORE_SIZE;
            chunks[cid].global_c = cc * CHUNK_CORE_SIZE;

            // Mark out-of-bounds boundary halo cells
            for (int lr = 0; lr < CHUNK_VIEW_SIZE; ++lr) {
                for (int lc = 0; lc < CHUNK_VIEW_SIZE; ++lc) {
                    Coordinate g = chunks[cid].local_to_global(lr, lc);
                    if (!in_bounds(g.r, g.c)) {
                        chunks[cid].visible[lr][lc] = TILE_OUT_OF_BOUNDS;
                    }
                }
            }
        }
    }
}

void Board::reset(unsigned int seed) {
    game_over = false;
    won = false;
    std::fill(ground_truth_mines.begin(), ground_truth_mines.end(), 0);
    std::fill(ground_truth_adjacent.begin(), ground_truth_adjacent.end(), 0);

    // Place mines randomly
    std::vector<int> all_indices(width * height);
    for (int i = 0; i < width * height; ++i) all_indices[i] = i;

    std::mt19937 g(seed);
    std::shuffle(all_indices.begin(), all_indices.end(), g);

    for (int i = 0; i < total_mines; ++i) {
        ground_truth_mines[all_indices[i]] = 1;
    }

    compute_adjacent_sums();

    // Reset all chunk states
    for (int cid = 0; cid < total_chunks; ++cid) {
        std::lock_guard<std::mutex> lock(chunks[cid].mtx);
        chunks[cid].is_active = false;
        chunks[cid].in_queue = false;
        chunks[cid].is_completed = false;
        chunks[cid].covered_count = CHUNK_CORE_SIZE * CHUNK_CORE_SIZE;
        chunks[cid].flagged_count = 0;

        for (int lr = 0; lr < CHUNK_VIEW_SIZE; ++lr) {
            for (int lc = 0; lc < CHUNK_VIEW_SIZE; ++lc) {
                Coordinate g = chunks[cid].local_to_global(lr, lc);
                if (!in_bounds(g.r, g.c)) {
                    chunks[cid].visible[lr][lc] = TILE_OUT_OF_BOUNDS;
                } else {
                    chunks[cid].visible[lr][lc] = TILE_COVERED;
                    chunks[cid].flags[lr][lc] = 0;
                    chunks[cid].adjacent[lr][lc] = ground_truth_adjacent[global_index(g.r, g.c)];
                    chunks[cid].mines[lr][lc] = ground_truth_mines[global_index(g.r, g.c)];
                }
            }
        }
    }
}

void Board::compute_adjacent_sums() {
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            if (ground_truth_mines[global_index(r, c)]) {
                ground_truth_adjacent[global_index(r, c)] = -1;
                continue;
            }
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = r + dr;
                    int nc = c + dc;
                    if (in_bounds(nr, nc) && ground_truth_mines[global_index(nr, nc)]) {
                        sum++;
                    }
                }
            }
            ground_truth_adjacent[global_index(r, c)] = static_cast<int8_t>(sum);
        }
    }
}

void Board::first_click(int gr, int gc, std::vector<int>& affected_chunks) {
    if (!in_bounds(gr, gc)) return;
    int idx = global_index(gr, gc);

    // Relocate mine if initial click lands on one
    if (ground_truth_mines[idx]) {
        ground_truth_mines[idx] = 0;
        // Find empty cell
        for (int i = 0; i < width * height; ++i) {
            if (!ground_truth_mines[i] && i != idx) {
                ground_truth_mines[i] = 1;
                break;
            }
        }
        compute_adjacent_sums();

        // Update mine/adj arrays across all chunks
        for (int cid = 0; cid < total_chunks; ++cid) {
            std::lock_guard<std::mutex> lock(chunks[cid].mtx);
            for (int lr = 0; lr < CHUNK_VIEW_SIZE; ++lr) {
                for (int lc = 0; lc < CHUNK_VIEW_SIZE; ++lc) {
                    Coordinate g = chunks[cid].local_to_global(lr, lc);
                    if (in_bounds(g.r, g.c)) {
                        chunks[cid].adjacent[lr][lc] = ground_truth_adjacent[global_index(g.r, g.c)];
                        chunks[cid].mines[lr][lc] = ground_truth_mines[global_index(g.r, g.c)];
                    }
                }
            }
        }
    }

    apply_reveal(gr, gc, affected_chunks);
}

void Board::sync_cell_to_halos(int gr, int gc) {
    int owner_cid = get_chunk_for_global(gr, gc);
    if (owner_cid < 0) return;

    const Chunk& owner = chunks[owner_cid];
    Coordinate local = owner.global_to_local(gr, gc);
    int8_t vis = owner.visible[local.r][local.c];
    uint8_t flg = owner.flags[local.r][local.c];

    int cr = owner.chunk_r;
    int cc = owner.chunk_c;

    // Check all 8 neighboring chunks to see if (gr, gc) falls in their halo
    for (int dcr = -1; dcr <= 1; ++dcr) {
        for (int dcc = -1; dcc <= 1; ++dcc) {
            if (dcr == 0 && dcc == 0) continue;
            int ncr = cr + dcr;
            int ncc = cc + dcc;
            if (ncr >= 0 && ncr < chunks_y && ncc >= 0 && ncc < chunks_x) {
                int neighbor_cid = chunk_index(ncr, ncc);
                Chunk& nchunk = chunks[neighbor_cid];
                Coordinate nlocal = nchunk.global_to_local(gr, gc);
                // If it falls within neighbor's 27x27 view
                if (nlocal.r >= 0 && nlocal.r < CHUNK_VIEW_SIZE &&
                    nlocal.c >= 0 && nlocal.c < CHUNK_VIEW_SIZE) {
                    std::lock_guard<std::mutex> lock(nchunk.mtx);
                    nchunk.visible[nlocal.r][nlocal.c] = vis;
                    nchunk.flags[nlocal.r][nlocal.c] = flg;
                }
            }
        }
    }
}

bool Board::apply_reveal(int gr, int gc, std::vector<int>& affected_chunks) {
    if (!in_bounds(gr, gc)) return true;
    int idx = global_index(gr, gc);

    if (ground_truth_mines[idx]) {
        game_over = true;
        won = false;
        return false;
    }

    // BFS zero-cascade
    std::queue<Coordinate> q;
    q.push(Coordinate{gr, gc});

    std::vector<bool> visited(width * height, false);
    visited[idx] = true;

    while (!q.empty()) {
        Coordinate curr = q.front();
        q.pop();

        int cid = get_chunk_for_global(curr.r, curr.c);
        if (cid < 0) continue;

        Chunk& chunk = chunks[cid];
        Coordinate local = chunk.global_to_local(curr.r, curr.c);

        {
            std::lock_guard<std::mutex> lock(chunk.mtx);
            if (chunk.visible[local.r][local.c] == TILE_COVERED) {
                int8_t val = ground_truth_adjacent[global_index(curr.r, curr.c)];
                chunk.visible[local.r][local.c] = val;
                chunk.covered_count--;
            }
        }

        // Synchronize to halos of adjacent chunks
        sync_cell_to_halos(curr.r, curr.c);

        // Track affected chunk
        if (std::find(affected_chunks.begin(), affected_chunks.end(), cid) == affected_chunks.end()) {
            affected_chunks.push_back(cid);
        }

        // If zero-tile, cascade to neighbors
        if (ground_truth_adjacent[global_index(curr.r, curr.c)] == 0) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = curr.r + dr;
                    int nc = curr.c + dc;
                    if (in_bounds(nr, nc)) {
                        int nidx = global_index(nr, nc);
                        int ncid = get_chunk_for_global(nr, nc);
                        if (!visited[nidx] && !ground_truth_mines[nidx]) {
                            const Chunk& nchunk = chunks[ncid];
                            Coordinate nloc = nchunk.global_to_local(nr, nc);
                            if (nchunk.visible[nloc.r][nloc.c] == TILE_COVERED && !nchunk.flags[nloc.r][nloc.c]) {
                                visited[nidx] = true;
                                q.push(Coordinate{nr, nc});
                            }
                        }
                    }
                }
            }
        }
    }

    return true;
}

void Board::apply_flag(int gr, int gc, std::vector<int>& affected_chunks) {
    if (!in_bounds(gr, gc)) return;
    int cid = get_chunk_for_global(gr, gc);
    if (cid < 0) return;

    Chunk& chunk = chunks[cid];
    Coordinate local = chunk.global_to_local(gr, gc);

    {
        std::lock_guard<std::mutex> lock(chunk.mtx);
        if (chunk.visible[local.r][local.c] == TILE_COVERED && !chunk.flags[local.r][local.c]) {
            chunk.flags[local.r][local.c] = 1;
            chunk.flagged_count++;
        }
    }

    sync_cell_to_halos(gr, gc);

    if (std::find(affected_chunks.begin(), affected_chunks.end(), cid) == affected_chunks.end()) {
        affected_chunks.push_back(cid);
    }
}

} // namespace minesweeper
