cmake_minimum_required(VERSION 3.21)
project(renigma_workbench_native LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(vendor_dir "${CMAKE_CURRENT_SOURCE_DIR}/../vendor")
set(renigma_dir "${vendor_dir}/renigma")
set(spatial_dir "${vendor_dir}/spatial")

add_library(renigma SHARED
    "${renigma_dir}/src/renigma_adaptive_v4.c"
    "${renigma_dir}/src/orbitlock_cislunar_v6.c"
    "${renigma_dir}/src/veriseam_gate_v3.c"
)
target_include_directories(renigma PRIVATE "${renigma_dir}/include")
if(WIN32)
    target_sources(renigma PRIVATE renigma.def)
else()
    set_target_properties(renigma PROPERTIES OUTPUT_NAME renigma_v4)
    target_link_libraries(renigma PRIVATE m)
endif()

add_executable(spatial-fixtures "${spatial_dir}/src_c/nodal_symplectic_3body.c")
add_executable(spatial-runner spatial/runner.c)
add_executable(spatial-regression spatial/regression.c)
foreach(target IN ITEMS spatial-fixtures spatial-runner spatial-regression)
    target_include_directories(${target} PRIVATE "${spatial_dir}/include" "${spatial_dir}/src_c")
    if(NOT WIN32)
        target_link_libraries(${target} PRIVATE m)
    endif()
endforeach()

if(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(renigma PRIVATE /O2 /arch:AVX2 /W4)
    foreach(target IN ITEMS spatial-fixtures spatial-runner spatial-regression)
        target_compile_options(${target} PRIVATE /O2 /W4 /fp:precise)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endforeach()
    set_property(TARGET renigma spatial-fixtures spatial-runner spatial-regression
        PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(renigma PRIVATE -O3 -mavx2 -mfma -Wall -Wextra)
    foreach(target IN ITEMS spatial-fixtures spatial-runner spatial-regression)
        target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Werror -pedantic)
    endforeach()
    target_compile_options(spatial-runner PRIVATE -Wno-unused-function)
    target_compile_options(spatial-regression PRIVATE -Wno-unused-function)
endif()

enable_testing()
add_test(NAME spatial_fixtures COMMAND spatial-fixtures)
add_test(NAME spatial_regression COMMAND spatial-regression)
