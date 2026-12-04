include(FetchContent)
# Uses the system GoogleTest when present; otherwise fetches the pinned release.
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES GTest)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_library(cookillm_test_support STATIC support/temp_dir.cpp)
target_include_directories(cookillm_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cookillm_test_support PUBLIC GTest::gtest PRIVATE cookillm_warnings)

add_executable(cookillm_core_tests
  core/status_test.cpp
  core/device_test.cpp
  core/dtype_test.cpp
  core/tensor_view_test.cpp
  core/device_buffer_test.cpp
  core/device_arena_test.cpp
  core/backend_test.cpp)
target_link_libraries(cookillm_core_tests PRIVATE cookillm_core GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_core_tests)

add_executable(cookillm_io_tests
  io/safetensors_writer.cpp
  io/safetensors_test.cpp
  io/checkpoint_test.cpp
  io/model_config_test.cpp)
target_link_libraries(cookillm_io_tests
  PRIVATE cookillm_io cookillm_test_support GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_io_tests)

# The C++ loader against the stdlib-only Python reader, byte for byte, on the real checkpoint.
# Skipped (exit 77) when host.env does not name a model directory.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME inspect_listing_matches_python
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/integration/compare_listing.sh
          $<TARGET_FILE:cookillm-inspect>
          ${Python3_EXECUTABLE}
          ${PROJECT_SOURCE_DIR}/tools/ref/list_tensors.py
          ${PROJECT_SOURCE_DIR}/host.env)
set_tests_properties(inspect_listing_matches_python PROPERTIES SKIP_RETURN_CODE 77)
