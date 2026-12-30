# AETHER-99 vertical slice

A rain-soaked city of 2099 in a custom Vulkan 1.3 renderer (C++20, HLSL): GPU-driven instancing, planar reflections,
volumetric fog, HDR bloom and a dynamic wetness layer.

![Boulevard](docs/images/boulevard.jpg)

It has only run on a software Vulkan driver so far. GPU times in the documents are planned budgets, not measurements.

## Browser version

`web/index.html` is a separate, much simpler WebGL 2 street for phones and weak graphics cards. Open the file in a
current browser; there is nothing to build. The renderer itself needs a graphics card with Vulkan 1.3.

## Build on Windows

1. Install Visual Studio 2022 with "Desktop development with C++", and the Vulkan SDK (it contains the `dxc` shader
   compiler). This build has not been tried with Visual Studio yet; the tested Windows build was cross-compiled with MinGW.
2. For the window, install GLFW 3, for example `vcpkg install glfw3:x64-windows`.
3. In the project folder:

```text
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
build\Release\aether_viewer.exe
```

## Build on Linux

Needs a C++20 compiler, CMake 3.22, the Vulkan SDK (with `dxc`) and GLFW 3 (`libglfw3-dev`).

```text
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/aether_viewer
```

If `dxc` is not on the path, add `-DAETHER_DXC=/path/to/dxc`.

## Run

- `aether_viewer` opens the interactive window and prints its controls. `--tier low|medium|high|ultra` sets the quality.
- `aether_slice --shot all --size 2560x1440` writes one PNG per scene to `out/`.
- `ctest --test-dir build -C Release` runs the checks. Add `-L gpu` for the rendered ones only.

## Documents

1. [Architecture and frame budget](docs/01_architecture_and_frame_budget.md)
2. [Procedural instancing](docs/02_procedural_instancing.md)
3. [Materials and wetness](docs/03_pbr_and_wetness.md)

Documents 4 (reflections, bloom, volumetrics) and 5 (implementation plan) are still being written.
