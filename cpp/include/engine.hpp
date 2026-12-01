#pragma once
#include "board.hpp"
#include "work_queue.hpp"
#include "csp_solver.hpp"
#include "inference_stub.hpp"
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>

namespace minesweeper {

struct EngineStats {
    double elapsed_ms{0.0};
    int total_cleared{0};
    int total_flagged{0};
    int deterministic_moves{0};
    int guessed_moves{0};
    bool won{false};
    bool game_over{false};
};

class ParallelEngine {
public:
    Board board;
    ActiveChunkQueue queue;
    std::unique_ptr<IInferenceEngine> inference;
    int num_workers;

    std::atomic<int> deterministic_moves_count{0};
    std::atomic<int> guessed_moves_count{0};

    ParallelEngine(int width = DEFAULT_BOARD_WIDTH,
                   int height = DEFAULT_BOARD_HEIGHT,
                   int mines = 200000,
                   int workers = 0);

    // Run parallel execution engine starting from first click at (start_r, start_c)
    EngineStats run(int start_r = 0, int start_c = 0, unsigned int seed = 42);

private:
    void worker_loop();
};

} // namespace minesweeper
