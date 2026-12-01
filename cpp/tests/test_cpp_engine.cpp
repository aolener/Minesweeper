#include "chunk.hpp"
#include "board.hpp"
#include "csp_solver.hpp"
#include "work_queue.hpp"
#include "engine.hpp"
#include <cassert>
#include <iostream>

void test_chunk_cache_line_alignment() {
    std::cout << "[Test] Chunk cache-line alignment (alignas 64)... ";
    minesweeper::Chunk chunk;
    uintptr_t addr = reinterpret_cast<uintptr_t>(&chunk);
    assert(addr % minesweeper::CACHE_LINE_SIZE == 0 && "Chunk must be aligned to 64 bytes!");
    assert(alignof(minesweeper::Chunk) >= 64 && "Chunk alignment must be >= 64!");
    std::cout << "PASSED (alignof = " << alignof(minesweeper::Chunk) << ")\n";
}

void test_coordinate_mapping() {
    std::cout << "[Test] Coordinate local <-> global mapping... ";
    minesweeper::Chunk chunk;
    chunk.global_r = 100;
    chunk.global_c = 200;

    // Local (1, 1) is top-left of core (100, 200)
    auto g1 = chunk.local_to_global(1, 1);
    assert(g1.r == 100 && g1.c == 200);

    // Local (0, 0) is top-left of halo (99, 199)
    auto g0 = chunk.local_to_global(0, 0);
    assert(g0.r == 99 && g0.c == 199);

    // Global (100, 200) -> Local (1, 1)
    auto l1 = chunk.global_to_local(100, 200);
    assert(l1.r == 1 && l1.c == 1);
    std::cout << "PASSED\n";
}

void test_csp_single_point_deductions() {
    std::cout << "[Test] CSP single-point deduction rules... ";
    minesweeper::Chunk chunk;

    // Clear visible to safe 0 so only our test cells are covered
    for (int r = 0; r < minesweeper::CHUNK_VIEW_SIZE; ++r) {
        for (int c = 0; c < minesweeper::CHUNK_VIEW_SIZE; ++c) {
            chunk.visible[r][c] = 0;
        }
    }

    // Set center (1, 1) to revealed number 1
    chunk.visible[1][1] = 1;

    // Suppose neighbor (1, 2) is flagged
    chunk.flags[1][2] = 1;

    // Suppose neighbor (2, 1) is covered
    chunk.visible[2][1] = minesweeper::TILE_COVERED;

    // Since number is 1 and flag count is 1, remaining covered (2, 1) MUST be safe
    auto res = minesweeper::CSPSolver::solve(chunk);
    assert(!res.safe_reveals.empty() && "Should deduce safe reveal!");
    assert(res.safe_reveals[0].r == 2 && res.safe_reveals[0].c == 1);
    std::cout << "PASSED\n";
}

void test_csp_subset_reduction() {
    std::cout << "[Test] CSP subset overlap reduction (1-1 pattern)... ";
    minesweeper::Chunk chunk;

    // Create classic 1-1 pattern along a wall
    // Cell (2, 2) is a 1, covered neighbors are (1, 2) and (1, 3)
    chunk.visible[2][2] = 1;

    // Cell (2, 3) is a 1, covered neighbors are (1, 2), (1, 3), and (1, 4)
    chunk.visible[2][3] = 1;

    // Set other surrounding cells to not covered (out of bounds or safe 0)
    for (int r = 0; r < minesweeper::CHUNK_VIEW_SIZE; ++r) {
        for (int c = 0; c < minesweeper::CHUNK_VIEW_SIZE; ++c) {
            chunk.visible[r][c] = 0;
        }
    }
    chunk.visible[2][2] = 1;
    chunk.visible[2][3] = 1;
    chunk.visible[1][2] = minesweeper::TILE_COVERED;
    chunk.visible[1][3] = minesweeper::TILE_COVERED;
    chunk.visible[1][4] = minesweeper::TILE_COVERED;

    // Subet reduction: neighbors of (2,2) {(1,2),(1,3)} is a subset of neighbors of (2,3) {(1,2),(1,3),(1,4)}
    // Both need 1 mine. Thus the difference cell (1, 4) MUST BE SAFE!
    auto res = minesweeper::CSPSolver::solve(chunk);
    bool found_safe_1_4 = false;
    for (const auto& s : res.safe_reveals) {
        if (s.r == 1 && s.c == 4) found_safe_1_4 = true;
    }
    assert(found_safe_1_4 && "Subset reduction should prove (1, 4) safe!");
    std::cout << "PASSED\n";
}

void test_work_queue_multithreading() {
    std::cout << "[Test] Thread-safe ActiveChunkQueue push/pop... ";
    minesweeper::ActiveChunkQueue q;
    q.push(10);
    q.push(20);

    int id = -1;
    assert(q.pop(id) && id == 10);
    assert(q.pop(id) && id == 20);
    assert(q.empty());
    std::cout << "PASSED\n";
}

void test_parallel_engine_end_to_end() {
    std::cout << "[Test] ParallelEngine end-to-end (100x100 grid, 16 chunks)... ";
    // Test on 100x100 board (4x4 chunks = 16 chunks) with 1500 mines
    minesweeper::ParallelEngine engine(100, 100, 1500, 4);
    auto stats = engine.run(0, 0, 123);

    assert(stats.elapsed_ms > 0);
    assert(stats.total_cleared > 0);
    std::cout << "PASSED (Cleared " << stats.total_cleared << " safe cells in "
              << stats.elapsed_ms << " ms with " << stats.deterministic_moves
              << " CSP moves)\n";
}

int main() {
    std::cout << "========================================\n";
    std::cout << "  Running C++ Parallel Engine Unit Tests\n";
    std::cout << "========================================\n";

    test_chunk_cache_line_alignment();
    test_coordinate_mapping();
    test_csp_single_point_deductions();
    test_csp_subset_reduction();
    test_work_queue_multithreading();
    test_parallel_engine_end_to_end();

    std::cout << "\nALL C++ TESTS PASSED SUCCESSFULLY!\n";
    return 0;
}
