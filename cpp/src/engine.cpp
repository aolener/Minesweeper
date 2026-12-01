#include "engine.hpp"
#include <iostream>

namespace minesweeper {

ParallelEngine::ParallelEngine(int width, int height, int mines, int workers)
    : board(width, height, mines),
      inference(std::make_unique<HeuristicInferenceEngine>()),
      num_workers(workers > 0 ? workers : std::max(1u, std::thread::hardware_concurrency())) {
}

EngineStats ParallelEngine::run(int start_r, int start_c, unsigned int seed) {
    board.reset(seed);
    deterministic_moves_count = 0;
    guessed_moves_count = 0;

    auto start_time = std::chrono::high_resolution_clock::now();

    // First click (guaranteed safe)
    std::vector<int> initial_affected;
    board.first_click(start_r, start_c, initial_affected);

    // Push initial active chunks to work queue
    for (int cid : initial_affected) {
        queue.push(cid);
    }

    // Spawn worker threads
    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    for (int i = 0; i < num_workers; ++i) {
        workers.emplace_back(&ParallelEngine::worker_loop, this);
    }

    // Wait for all workers to complete
    for (auto& w : workers) {
        if (w.joinable()) {
            w.join();
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    // Aggregate statistics
    int cleared = 0;
    int flagged = 0;
    for (int cid = 0; cid < board.total_chunks; ++cid) {
        std::lock_guard<std::mutex> lock(board.chunks[cid].mtx);
        cleared += (CHUNK_CORE_SIZE * CHUNK_CORE_SIZE - board.chunks[cid].covered_count);
        flagged += board.chunks[cid].flagged_count;
    }

    EngineStats stats;
    stats.elapsed_ms = ms;
    stats.total_cleared = cleared;
    stats.total_flagged = flagged;
    stats.deterministic_moves = deterministic_moves_count.load();
    stats.guessed_moves = guessed_moves_count.load();
    stats.game_over = board.game_over;
    stats.won = !board.game_over && (cleared >= board.total_safe);

    return stats;
}

void ParallelEngine::worker_loop() {
    int cid = -1;

    while (!board.game_over && queue.pop(cid)) {
        Chunk& chunk = board.chunks[cid];

        // 1. Deterministic Fast Path: Run CSP on chunk's 27x27 view
        CSPResult csp_res;
        {
            std::lock_guard<std::mutex> lock(chunk.mtx);
            csp_res = CSPSolver::solve(chunk);
        }

        if (!csp_res.safe_reveals.empty() || !csp_res.flags_to_set.empty()) {
            std::vector<int> affected;

            // Apply deterministic flags
            for (const auto& local : csp_res.flags_to_set) {
                Coordinate g = chunk.local_to_global(local.r, local.c);
                board.apply_flag(g.r, g.c, affected);
                deterministic_moves_count++;
            }

            // Apply deterministic safe reveals
            for (const auto& local : csp_res.safe_reveals) {
                Coordinate g = chunk.local_to_global(local.r, local.c);
                if (!board.apply_reveal(g.r, g.c, affected)) {
                    // Detonation occurred
                    queue.stop();
                    return;
                }
                deterministic_moves_count++;
            }

            // Wake up and re-enqueue all affected chunks (including cross-boundary neighbors)
            for (int aff_id : affected) {
                queue.push(aff_id);
            }
        }
        else if (csp_res.has_active_frontier && !board.game_over) {
            // 2. Ambiguous Frontier: Fallback to Inference Guesser
            std::vector<Coordinate> frontier_candidates;
            {
                std::lock_guard<std::mutex> lock(chunk.mtx);
                for (int r = 1; r <= CHUNK_CORE_SIZE; ++r) {
                    for (int c = 1; c <= CHUNK_CORE_SIZE; ++c) {
                        if (chunk.visible[r][c] == TILE_COVERED && !chunk.flags[r][c]) {
                            // Only consider covered tiles touching at least one revealed number
                            for (int dr = -1; dr <= 1; ++dr) {
                                for (int dc = -1; dc <= 1; ++dc) {
                                    if (dr == 0 && dc == 0) continue;
                                    int nr = r + dr;
                                    int nc = c + dc;
                                    if (chunk.visible[nr][nc] >= 0) {
                                        frontier_candidates.push_back(Coordinate{r, c});
                                        goto next_tile;
                                    }
                                }
                            }
                        }
                        next_tile:;
                    }
                }
            }

            if (!frontier_candidates.empty()) {
                Coordinate pick = inference->predict(chunk, frontier_candidates);
                if (pick.r >= 0 && pick.c >= 0) {
                    Coordinate g = chunk.local_to_global(pick.r, pick.c);
                    std::vector<int> affected;
                    guessed_moves_count++;

                    if (!board.apply_reveal(g.r, g.c, affected)) {
                        // Mine detonated on guess
                        queue.stop();
                        return;
                    }

                    for (int aff_id : affected) {
                        queue.push(aff_id);
                    }
                }
            }
        }
    }
}

} // namespace minesweeper
