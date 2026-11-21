cmake_minimum_required(VERSION 3.21)
project(workbench_renigma_receipt LANGUAGES C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(renigma SHARED
    src/renigma_adaptive_v4.c
    src/orbitlock_cislunar_v6.c
    src/veriseam_gate_v3.c
)
target_include_directories(renigma PUBLIC include)
target_compile_options(renigma PRIVATE -O3 -mavx2 -mfma -Wall -Wextra)
target_link_libraries(renigma PRIVATE m)

add_executable(renigma_sanity tests/test_asan_ubsan.c)
set_property(TARGET renigma_sanity PROPERTY BUILD_RPATH_USE_ORIGIN TRUE)
target_compile_options(renigma_sanity PRIVATE -UNDEBUG)
target_link_libraries(renigma_sanity PRIVATE renigma m)
