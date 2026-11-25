cmake_minimum_required(VERSION 3.14)
project(yolo-cpp-public CXX C)

# llama.cpp only defaults these to ON when it is the top-level project.
# CACHE without FORCE, so -DLLAMA_BUILD_TOOLS=OFF etc. on the command line still wins.
# Backend options (-DGGML_CUDA=ON, -DGGML_VULKAN=ON, ...) pass through untouched.
set(LLAMA_BUILD_COMMON ON  CACHE BOOL "llama: build common utils library")
set(LLAMA_BUILD_TOOLS  OFF CACHE BOOL "llama: build tools")
set(LLAMA_BUILD_TESTS  OFF CACHE BOOL "llama: build tests")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "llama: build examples")
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "llama: build server example")
set(LLAMA_TOOLS_INSTALL ON CACHE BOOL "llama: install tools")

# llama.cpp (provides llama, ggml, llama-common, vendor::stb)
add_subdirectory(third_party/llama.cpp)

# yolo tool (yolo-cli), lives at the root instead of llama.cpp/tools/
add_subdirectory(yolo)
