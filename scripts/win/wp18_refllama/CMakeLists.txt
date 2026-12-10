# wp18_refllama_CMakeLists.txt — WP18's llama.cpp CPU reference tool. Builds the pinned llama.cpp
# (third_party, read-only, out-of-source) as a subproject and links one tool against it. Nothing here
# writes into the source tree; the build directory is passed with -B (WP18's own %TEMP% area).
cmake_minimum_required(VERSION 3.20)
project(wp18_refllama CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp's own build switches: the core library only (no tests, examples, server, tools, app, common).
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)

add_subdirectory(C:/git/ai/Scream-1070/third_party/llama.cpp llama-core)

add_executable(wp18_refllama wp18_refllama.cpp)
target_link_libraries(wp18_refllama PRIVATE llama)