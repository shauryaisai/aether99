cmake_minimum_required(VERSION 3.22)
project(aether99 VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(AETHER_GPU "Build the Vulkan renderer (needs the Vulkan SDK and dxc)" ON)
option(AETHER_VIEWER "Build the interactive window (needs GLFW 3)" ON)
option(AETHER_WERROR "Treat warnings as errors" OFF)

if(MSVC)
  add_compile_options(/W4 /permissive-)
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra -Wshadow -Wno-missing-field-initializers)
  if(AETHER_WERROR)
    add_compile_options(-Werror)
  endif()
endif()

find_package(Threads REQUIRED)

# CPU core: world generation, streaming, simulation, reflection gating. No Vulkan dependency.
add_library(aether_core STATIC
  src/core/math.cpp src/core/cvars.cpp
  src/world/archetypes.cpp src/world/chunk_gen.cpp src/world/streaming.cpp src/world/damage.cpp
  src/sim/weather.cpp src/sim/heat.cpp
  src/render/planar_select.cpp src/render/meshes.cpp)
target_include_directories(aether_core PUBLIC src shaders)
target_link_libraries(aether_core PUBLIC Threads::Threads)
if(NOT MSVC)
  # World generation must produce the same bits everywhere, so no fused multiply-add.
  target_compile_options(aether_core PRIVATE -ffp-contract=off)
endif()

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE aether_core)
target_compile_definitions(test_core PRIVATE AETHER_SOURCE_DIR="${CMAKE_SOURCE_DIR}" AE_GOLDEN_WORLD_HASH=0xe72b3a64180d6ec4ull)
add_test(NAME core COMMAND test_core)

if(AETHER_GPU)
  include(cmake/gpu.cmake)
endif()
