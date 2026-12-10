# eval_tok_CMakeLists.txt — WP21's tokenizer tool. Same pattern as wp18_refllama: builds the
# pinned llama.cpp (third_party, read-only, out-of-source) as a subproject and links one tool
# against it. Nothing here writes into the source tree; the build directory is passed with -B
# (WP21's own %TEMP% area, via scripts/win/eval_build_tok.ps1).
cmake_minimum_required(VERSION 3.20)
project(eval_tok CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp's own build switches: the core library only, CPU only (the tokenizer never touches
# the GPU — GGML_CUDA off keeps the build small and the tool GPU-free by construction).
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)

add_subdirectory(C:/git/ai/Scream-1070/third_party/llama.cpp llama-core)

add_executable(eval_tok eval_tok.cpp)
target_link_libraries(eval_tok PRIVATE llama)