cmake_minimum_required(VERSION 3.20)
project(MinesweeperParallel CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags and multithreading
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=native -Wall -Wextra -pthread -fopenmp)
    add_link_options(-pthread -fopenmp)
elseif (MSVC)
    add_compile_options(/O2 /openmp /W4)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

set(ENGINE_SOURCES
    src/board.cpp
    src/engine.cpp
)

# Main solver application
add_executable(minesweeper_solver
    src/main.cpp
    ${ENGINE_SOURCES}
)

# Test executable
add_executable(test_cpp_engine
    tests/test_cpp_engine.cpp
    ${ENGINE_SOURCES}
)

enable_testing()
add_test(NAME CppEngineTests COMMAND test_cpp_engine)
