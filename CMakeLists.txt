cmake_minimum_required(VERSION 3.21)
project(myvo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MYVO_BUILD_TESTS "Build unit tests" ON)
option(MYVO_BUILD_TOOLS "Build command line tools (needs OpenCV)" ON)
# Off by default so binaries stay portable and cross-compilation (ARM) is not affected.
option(MYVO_NATIVE_ARCH "Optimize for the build machine's CPU" OFF)

if(MSVC)
  add_compile_options(/utf-8 /W4 /permissive- /Zc:__cplusplus)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
  if(MYVO_NATIVE_ARCH)
    add_compile_options(/arch:AVX2)
  endif()
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  if(MYVO_NATIVE_ARCH)
    add_compile_options(-march=native)
  endif()
endif()

find_package(Eigen3 CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# myvo_core: camera models and calibration handling. Eigen + yaml-cpp only,
# so it stays usable on targets without OpenCV.
# ---------------------------------------------------------------------------
add_library(myvo_core
  src/camera/camera_model.cpp
  src/camera/pinhole_distortion.cpp
  src/camera/kannala_brandt.cpp
  src/calibration/rig.cpp
  src/calibration/rig_io.cpp
  src/calibration/importers.cpp
  src/calibration/mode.cpp
  src/calibration/sanity.cpp
  src/geometry/two_view.cpp
  src/geometry/rotation.cpp
  src/common/time.cpp
  src/common/thread_priority.cpp
  src/evaluation/trajectory.cpp
)
target_include_directories(myvo_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(myvo_core PUBLIC Eigen3::Eigen yaml-cpp::yaml-cpp)

# ---------------------------------------------------------------------------
# myvo_vision: everything that needs OpenCV (sensor IO, calibration boards).
# ---------------------------------------------------------------------------
if(MYVO_BUILD_TOOLS)
  find_package(OpenCV 4.7 REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui calib3d features2d objdetect video)
  # Built without SuiteSparse / CXSparse / LAPACK (see vcpkg.json); DENSE_SCHUR only.
  find_package(Ceres CONFIG REQUIRED)
  # License guard: refuse a Ceres build that links SuiteSparse (LGPL/GPL components).
  get_target_property(_ceres_includes Ceres::ceres INTERFACE_INCLUDE_DIRECTORIES)
  set(_ceres_checked FALSE)
  foreach(_dir IN LISTS _ceres_includes)
    if(EXISTS "${_dir}/ceres/internal/config.h")
      file(READ "${_dir}/ceres/internal/config.h" _ceres_config)
      if(NOT _ceres_config MATCHES "\n#define CERES_NO_SUITESPARSE")
        message(FATAL_ERROR "Ceres was built with SuiteSparse; MyVO requires a build without it (see vcpkg.json)")
      endif()
      set(_ceres_checked TRUE)
    endif()
  endforeach()
  if(NOT _ceres_checked)
    message(WARNING "Could not find ceres/internal/config.h to verify the build has no SuiteSparse")
  endif()

  add_library(myvo_vision
    src/io/webcam_source.cpp
    src/io/euroc_source.cpp
    src/io/recorder.cpp
    src/io/tum_source.cpp
    src/calibration/board.cpp
    src/calibration/calibrator.cpp
    src/calibration/validator.cpp
    src/calibration/opencv_import.cpp
    src/calibration/rgbd_check.cpp
    src/frontend/frontend_config.cpp
    src/frontend/grid_detector.cpp
    src/frontend/outlier_rejection.cpp
    src/frontend/feature_tracker.cpp
    src/frontend/orb_features.cpp
    src/initialization/monocular_initializer.cpp
    src/odometry/monocular_odometry.cpp
    src/optimization/window_optimizer.cpp
    src/depth/depth_image.cpp
  )
  target_link_libraries(myvo_vision PUBLIC myvo_core ${OpenCV_LIBS} Ceres::ceres)
  target_include_directories(myvo_vision PUBLIC ${OpenCV_INCLUDE_DIRS})

  add_executable(myvo_calib apps/myvo_calib.cpp)
  target_link_libraries(myvo_calib PRIVATE myvo_vision)

  add_executable(myvo_record apps/myvo_record.cpp)
  target_link_libraries(myvo_record PRIVATE myvo_vision)

  add_executable(myvo_track apps/myvo_track.cpp)
  target_link_libraries(myvo_track PRIVATE myvo_vision)

  add_executable(myvo_run apps/myvo_run.cpp)
  target_link_libraries(myvo_run PRIVATE myvo_vision)

  add_executable(myvo_eval apps/myvo_eval.cpp)
  target_link_libraries(myvo_eval PRIVATE myvo_vision)

  # Feature repeatability study (docs/validation/2026-10-28_feature_repeatability.md).
  add_executable(myvo_features apps/myvo_features.cpp)
  target_link_libraries(myvo_features PRIVATE myvo_vision)
endif()

if(MYVO_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)
  include(GoogleTest)

  add_executable(myvo_core_tests
    tests/test_camera.cpp
    tests/test_rig_io.cpp
    tests/test_mode.cpp
    tests/test_sanity.cpp
    tests/test_two_view.cpp
    tests/test_trajectory.cpp
    tests/test_rotation.cpp
  )
  target_link_libraries(myvo_core_tests PRIVATE myvo_core GTest::gtest_main)
  gtest_discover_tests(myvo_core_tests)

  if(MYVO_BUILD_TOOLS)
    add_executable(myvo_vision_tests tests/test_calibrator.cpp tests/test_frontend.cpp tests/test_initializer.cpp
                                     tests/test_io.cpp tests/test_odometry.cpp tests/test_window_optimizer.cpp
                                     tests/test_rgbd.cpp)
    target_link_libraries(myvo_vision_tests PRIVATE myvo_vision GTest::gtest_main)
    gtest_discover_tests(myvo_vision_tests)
  endif()
endif()
