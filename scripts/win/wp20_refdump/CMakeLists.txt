# wp20_refdump_CMakeLists.txt - WP20's llama.cpp reference dump tool. The same recipe as wp18's:
# the pinned third_party/llama.cpp stays read-only (built out-of-source as a subproject), one tool
# links against it. The build directory is passed with -B (WP20's own %TEMP% area).
cmake_minimum_required(VERSION 3.20)
project(wp20_refdump CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)

add_subdirectory(C:/git/ai/Scream-1070/third_party/llama.cpp llama-core)

add_executable(wp20_refdump wp20_refdump.cpp)
# the tool calls ggml's API directly (ggml_n_dims/ggml_nelements/ggml_get_data), so ggml is linked too
target_link_libraries(wp20_refdump PRIVATE llama ggml)