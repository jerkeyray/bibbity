cmake_minimum_required(VERSION 3.25)
project(bibbity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
# Apple clang 21 resolves -mcpu=native to apple-m4 on the M5, so name the chip explicitly.
# Override with -DBIBBITY_MCPU=...
set(BIBBITY_MCPU "apple-m5" CACHE STRING "Value passed to -mcpu for optimized builds")
set(BIBBITY_SANITIZE "" CACHE STRING "Sanitizers: '', 'address,undefined', or 'thread'")
option(BIBBITY_VEC_REPORT "Emit loop-vectorizer remarks" OFF)
option(BIBBITY_BUILD_TESTS "Build tests" ON)
option(BIBBITY_BUILD_BENCH "Build benchmarks" ON)

# ---------------------------------------------------------------------------
# Common flags (applied through an interface target, not globally, so that
# FetchContent dependencies are not affected by -Werror etc.)
# ---------------------------------------------------------------------------
add_library(bibbity_flags INTERFACE)
target_compile_options(bibbity_flags INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion
  $<$<NOT:$<CONFIG:Debug>>:-mcpu=${BIBBITY_MCPU}>
  # Apple clang's machine outliner pulls repeated instruction runs out into OUTLINED_FUNCTION_*
  # helpers even at -O3; inside a hot loop that adds a call/return per pass (18% in the FMA
  # bench). Off for engine, tests and benches in optimized builds.
  $<$<NOT:$<CONFIG:Debug>>:-mno-outline>
)
if(BIBBITY_VEC_REPORT)
  target_compile_options(bibbity_flags INTERFACE
    -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize)
endif()

# Sanitizers apply to everything (including gtest) so instrumentation is consistent.
if(BIBBITY_SANITIZE)
  add_compile_options(-fsanitize=${BIBBITY_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${BIBBITY_SANITIZE})
endif()

# ---------------------------------------------------------------------------
# Dependencies (pinned)
# ---------------------------------------------------------------------------
include(FetchContent)
set(FETCHCONTENT_QUIET ON)

if(BIBBITY_BUILD_TESTS)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP ON
    SYSTEM)  # headers included as system headers: their warnings don't show in our builds
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

if(BIBBITY_BUILD_BENCH)
  FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    URL_HASH SHA256=32131c08ee31eeff2c8968d7e874f3cb648034377dfc32a4c377fa8796d84981
    DOWNLOAD_EXTRACT_TIMESTAMP ON
    SYSTEM)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
endif()

# ---------------------------------------------------------------------------
# Engine: every .cpp under src/ except main.cpp, counting/ and research/ goes into bibbity_core.
# ---------------------------------------------------------------------------
file(GLOB_RECURSE BIBBITY_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/*.cpp)
list(FILTER BIBBITY_SOURCES EXCLUDE REGEX ".*/src/main\\.cpp$")
# src/counting/ replaces the global operator new to count heap allocations. It must only be
# linked into binaries that want that (the CLI's --trace, the allocation tests), never into
# the library: in the main test binary it would take over from ASan's operator new.
list(FILTER BIBBITY_SOURCES EXCLUDE REGEX ".*/src/counting/.*")
# Research experiments (prefix-cache, lossy-checkpoint and speculation studies) build as
# their own library on top of the engine, so the core never depends on them.
list(FILTER BIBBITY_SOURCES EXCLUDE REGEX ".*/src/research/.*")
file(GLOB_RECURSE BIBBITY_RESEARCH_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/research/*.cpp)
set(BIBBITY_COUNTING_SOURCES ${PROJECT_SOURCE_DIR}/src/counting/alloc_counter.cpp)

add_library(bibbity_core STATIC ${BIBBITY_SOURCES})
target_include_directories(bibbity_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(bibbity_core PUBLIC bibbity_flags "-framework Accelerate")
add_library(bibbity_research STATIC ${BIBBITY_RESEARCH_SOURCES})
target_link_libraries(bibbity_research PUBLIC bibbity_core)

add_executable(bibbity ${PROJECT_SOURCE_DIR}/src/main.cpp ${BIBBITY_COUNTING_SOURCES})
target_link_libraries(bibbity PRIVATE bibbity_research)

# ---------------------------------------------------------------------------
# Tests: every tests/**/*_test.cpp into one gtest binary.
# ---------------------------------------------------------------------------
if(BIBBITY_BUILD_TESTS)
  enable_testing()
  include(GoogleTest)
  # Repository checks the compiler can't do (C++ line length, commit subjects, golden dumps).
  add_test(NAME lint COMMAND ${PROJECT_SOURCE_DIR}/scripts/lint.sh)
  file(GLOB_RECURSE BIBBITY_TEST_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/tests/*_test.cpp)
  list(FILTER BIBBITY_TEST_SOURCES EXCLUDE REGEX ".*/tests/allocation/.*")
  add_executable(bibbity_tests ${BIBBITY_TEST_SOURCES})
  target_link_libraries(bibbity_tests PRIVATE bibbity_research GTest::gtest_main)
  target_include_directories(bibbity_tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)  # test_paths.h
  target_compile_definitions(bibbity_tests PRIVATE
    BIBBITY_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  gtest_discover_tests(bibbity_tests
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    DISCOVERY_MODE PRE_TEST)

  # Keep the fixed-size comparison path covered alongside the guided default.
  add_test(NAME baseline_gemv COMMAND bibbity_tests
    --gtest_filter=OpsBf16.ParallelMatvecMatchesSerialAcrossSplitBoundary)
  set_tests_properties(baseline_gemv PROPERTIES
    ENVIRONMENT "BIBBITY_GEMV_SCHEDULE=baseline;BIBBITY_TASKS_PER_THREAD=4")

  # Allocation tests get their own binary: they replace the global operator new to count
  # allocations, and a replaced operator new would take over from ASan's own (losing its
  # new/delete mismatch checks) if it were linked into the main test binary.
  file(GLOB_RECURSE BIBBITY_ALLOC_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/tests/allocation/*.cpp)
  if(BIBBITY_ALLOC_SOURCES)
    add_executable(bibbity_alloc_tests ${BIBBITY_ALLOC_SOURCES} ${BIBBITY_COUNTING_SOURCES})
    target_link_libraries(bibbity_alloc_tests PRIVATE bibbity_core GTest::gtest_main)
    target_include_directories(bibbity_alloc_tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
    target_compile_definitions(bibbity_alloc_tests PRIVATE BIBBITY_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    gtest_discover_tests(bibbity_alloc_tests
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
      DISCOVERY_MODE PRE_TEST)
  endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks: every bench/**/*_bench.cpp into one Google Benchmark binary.
# ---------------------------------------------------------------------------
if(BIBBITY_BUILD_BENCH)
  file(GLOB_RECURSE BIBBITY_BENCH_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/bench/*_bench.cpp)
  add_executable(int4_quality bench/micro/int4_quality.cpp)
  target_link_libraries(int4_quality PRIVATE bibbity_core)
  set_target_properties(int4_quality PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
  add_executable(int4_prefill bench/micro/int4_prefill.cpp)
  target_link_libraries(int4_prefill PRIVATE bibbity_core)
  set_target_properties(int4_prefill PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
  add_executable(int4_sweep bench/micro/int4_sweep.cpp)
  target_link_libraries(int4_sweep PRIVATE bibbity_core)
  set_target_properties(int4_sweep PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
  add_executable(inverse_rollback bench/micro/inverse_rollback.cpp)
  target_link_libraries(inverse_rollback PRIVATE bibbity_core)
  set_target_properties(inverse_rollback PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
  add_executable(bibbity_bench ${BIBBITY_BENCH_SOURCES})
  target_link_libraries(bibbity_bench PRIVATE bibbity_core benchmark::benchmark_main)
  set_target_properties(bibbity_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
endif()
