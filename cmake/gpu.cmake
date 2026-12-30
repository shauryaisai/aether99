# Vulkan renderer. Needs Vulkan 1.3 headers and loader plus dxc with SPIR-V support (both ship with the
# Vulkan SDK). Point AETHER_DXC at a standalone dxc if it is not on the path.
find_package(Vulkan REQUIRED)
find_program(AETHER_DXC NAMES dxc HINTS "$ENV{AETHER_DXC_DIR}/bin" "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
find_program(AETHER_SPIRV_VAL NAMES spirv-val HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
if(NOT AETHER_DXC)
  message(FATAL_ERROR "dxc not found. Install the Vulkan SDK, pass -DAETHER_DXC=/path/to/dxc, or configure with -DAETHER_GPU=OFF.")
endif()

set(SHADER_SRC "${CMAKE_SOURCE_DIR}/shaders")
set(SHADER_BIN "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_BIN}")
file(GLOB SHADER_HEADERS CONFIGURE_DEPENDS "${SHADER_SRC}/*.hlsli" "${SHADER_SRC}/shared/*.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SHADER_SRC}/manifest.txt")

# The Linux dxc tarball does not carry an rpath to its own libraries.
get_filename_component(DXC_BIN "${AETHER_DXC}" DIRECTORY)
set(DXC_RUN "${AETHER_DXC}")
if(UNIX AND EXISTS "${DXC_BIN}/../lib")
  set(DXC_RUN ${CMAKE_COMMAND} -E env "LD_LIBRARY_PATH=${DXC_BIN}/../lib:$ENV{LD_LIBRARY_PATH}" "${AETHER_DXC}")
endif()

set(SPIRV_OUT)
set(DXIL_OUT)
file(STRINGS "${SHADER_SRC}/manifest.txt" MANIFEST REGEX "^[a-z]")
foreach(line IN LISTS MANIFEST)
  separate_arguments(f UNIX_COMMAND "${line}")
  list(POP_FRONT f out src profile entry)
  set(defs)
  foreach(d IN LISTS f)
    list(APPEND defs -D ${d})
  endforeach()
  set(spv "${SHADER_BIN}/${out}.spv")
  set(validate)
  if(AETHER_SPIRV_VAL)
    set(validate COMMAND ${AETHER_SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout ${spv})
  endif()
  add_custom_command(OUTPUT ${spv}
    COMMAND ${DXC_RUN} -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -fvk-use-dx-position-w -HV 2021
            -T ${profile}_6_6 -E ${entry} -fspv-entrypoint-name=main ${defs} -I ${SHADER_SRC} -Fo ${spv} ${SHADER_SRC}/${src}
    ${validate}
    DEPENDS ${SHADER_SRC}/${src} ${SHADER_HEADERS} VERBATIM COMMENT "SPIR-V ${out}")
  list(APPEND SPIRV_OUT ${spv})
  # The same source must stay portable to D3D12 (SM 6.8). `cmake --build . --target dxil_check` proves it.
  set(dxil "${SHADER_BIN}/${out}.dxil")
  add_custom_command(OUTPUT ${dxil}
    COMMAND ${DXC_RUN} -HV 2021 -T ${profile}_6_8 -E ${entry} ${defs} -I ${SHADER_SRC} -Fo ${dxil} ${SHADER_SRC}/${src}
    DEPENDS ${SHADER_SRC}/${src} ${SHADER_HEADERS} VERBATIM COMMENT "DXIL ${out}")
  list(APPEND DXIL_OUT ${dxil})
endforeach()
add_custom_target(shaders DEPENDS ${SPIRV_OUT})
add_custom_target(dxil_check DEPENDS ${DXIL_OUT})

add_library(aether_render STATIC
  src/rhi/device.cpp src/rhi/frame_graph.cpp
  src/render/materials.cpp src/render/material_bake.cpp src/render/gpu_scene.cpp src/render/lights.cpp src/render/renderer.cpp)
target_link_libraries(aether_render PUBLIC aether_core Vulkan::Vulkan)
target_include_directories(aether_render SYSTEM PUBLIC third_party)
target_compile_definitions(aether_render PRIVATE AETHER_DEFAULT_SHADER_DIR="${SHADER_BIN}")
add_dependencies(aether_render shaders)

add_library(aether_app STATIC src/app/director.cpp src/app/png.cpp)
target_link_libraries(aether_app PUBLIC aether_render)
target_compile_definitions(aether_app PRIVATE AETHER_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(NOT MSVC)
  set_source_files_properties(src/app/png.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()
add_executable(aether_slice src/app/main.cpp)
target_link_libraries(aether_slice PRIVATE aether_app)

if(AETHER_VIEWER)
  find_package(glfw3 3.3 QUIET)
  if(glfw3_FOUND)
    add_executable(aether_viewer src/app/viewer.cpp)
    target_link_libraries(aether_viewer PRIVATE aether_app glfw)
  else()
    message(STATUS "GLFW 3.3 not found: aether_viewer is skipped, everything else builds")
  endif()
endif()

# Rendered regression checks. Each group is its own CTest entry so they can be run, and reported, separately.
add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE aether_app)
target_include_directories(test_gpu PRIVATE tests)
foreach(group shader culling temporal reflection bloom fog scan validation)
  add_test(NAME gpu_${group} COMMAND test_gpu "${group}:")
  set_tests_properties(gpu_${group} PROPERTIES LABELS gpu RUN_SERIAL TRUE TIMEOUT 600)
endforeach()
