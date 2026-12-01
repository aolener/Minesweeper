#include "engine.hpp"
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    int width = minesweeper::DEFAULT_BOARD_WIDTH;   // 1000
    int height = minesweeper::DEFAULT_BOARD_HEIGHT; // 1000
    int mines = 200000;                            // 20% density (200,000 mines)
    int workers = 0;                               // auto (hardware concurrency)

    if (argc >= 3) {
        width = std::stoi(argv[1]);
        height = std::stoi(argv[2]);
    }
    if (argc >= 4) {
        mines = std::stoi(argv[3]);
    }
    if (argc >= 5) {
        workers = std::stoi(argv[4]);
    }

    std::cout << "=========================================================\n";
    std::cout << "  Parallel Large-Board Minesweeper Engine (C++20)\n";
    std::cout << "=========================================================\n";
    std::cout << "Board Dimensions    : " << width << " x " << height << " ("
              << (width * height) << " total cells)\n";
    std::cout << "Total Mines         : " << mines << " ("
              << (100.0 * mines / (width * height)) << "% density)\n";
    std::cout << "Chunks              : " << (width / minesweeper::CHUNK_CORE_SIZE)
              << " x " << (height / minesweeper::CHUNK_CORE_SIZE) << " ("
              << ((width / minesweeper::CHUNK_CORE_SIZE) * (height / minesweeper::CHUNK_CORE_SIZE))
              << " chunks of 25x25 core, 27x27 halo)\n";

    minesweeper::ParallelEngine engine(width, height, mines, workers);
    std::cout << "Worker Threads      : " << engine.num_workers << "\n";
    std::cout << "Running solver...\n";

    auto stats = engine.run(0, 0, 42);

    std::cout << "---------------------------------------------------------\n";
    std::cout << "Execution Result    : " << (stats.won ? "WON" : (stats.game_over ? "LOST (hit mine on guess)" : "STALLED")) << "\n";
    std::cout << "Elapsed Time        : " << stats.elapsed_ms << " ms\n";
    std::cout << "Safe Tiles Cleared  : " << stats.total_cleared << " / " << (width * height - mines)
              << " (" << (100.0 * stats.total_cleared / (width * height - mines)) << "%)\n";
    std::cout << "Deterministic Moves : " << stats.deterministic_moves << "\n";
    std::cout << "Guessed Moves       : " << stats.guessed_moves << "\n";
    std::cout << "=========================================================\n";

    return 0;
}
