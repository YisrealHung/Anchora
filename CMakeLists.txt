cmake_minimum_required(VERSION 3.21)
project(anchora VERSION 0.9.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ANCHORA_BUILD_TESTS "Build unit tests" ON)
option(ANCHORA_BUILD_TOOLS "Build command line tools (needs OpenCV)" ON)
# Off by default so binaries stay portable and cross-compilation (ARM) is not affected.
option(ANCHORA_NATIVE_ARCH "Optimize for the build machine's CPU" OFF)
option(ANCHORA_WITH_ORBBEC "Build Orbbec RGB-D camera source (requires OrbbecSDK)" OFF)
set(ORBBEC_SDK_DIR "" CACHE PATH "Path to OrbbecSDK root containing SDK/include and SDK/lib")

if(MSVC)
  add_compile_options(/utf-8 /W4 /permissive- /Zc:__cplusplus)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
  if(ANCHORA_NATIVE_ARCH)
    add_compile_options(/arch:AVX2)
  endif()
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  if(ANCHORA_NATIVE_ARCH)
    add_compile_options(-march=native)
  endif()
endif()

find_package(Eigen3 CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# anchora_core: camera models and calibration handling. Eigen + yaml-cpp only,
# so it stays usable on targets without OpenCV.
# ---------------------------------------------------------------------------
add_library(anchora_core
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
target_include_directories(anchora_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(anchora_core PUBLIC Eigen3::Eigen yaml-cpp::yaml-cpp)

# ---------------------------------------------------------------------------
# anchora_vision: everything that needs OpenCV (sensor IO, calibration boards).
# ---------------------------------------------------------------------------
if(ANCHORA_BUILD_TOOLS)
  find_package(OpenCV 4.7 REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui calib3d features2d objdetect video dnn)
  # Built without SuiteSparse / CXSparse / LAPACK (see vcpkg.json); DENSE_SCHUR only.
  find_package(Ceres CONFIG REQUIRED)
  # License guard: refuse a Ceres build that links SuiteSparse (LGPL/GPL components).
  get_target_property(_ceres_includes Ceres::ceres INTERFACE_INCLUDE_DIRECTORIES)
  set(_ceres_checked FALSE)
  foreach(_dir IN LISTS _ceres_includes)
    if(EXISTS "${_dir}/ceres/internal/config.h")
      file(READ "${_dir}/ceres/internal/config.h" _ceres_config)
      if(NOT _ceres_config MATCHES "\n#define CERES_NO_SUITESPARSE")
        message(FATAL_ERROR "Ceres was built with SuiteSparse; Anchora requires a build without it (see vcpkg.json)")
      endif()
      set(_ceres_checked TRUE)
    endif()
  endforeach()
  if(NOT _ceres_checked)
    message(WARNING "Could not find ceres/internal/config.h to verify the build has no SuiteSparse")
  endif()

  add_library(anchora_vision
    src/io/webcam_source.cpp
    src/io/euroc_source.cpp
    src/io/recorder.cpp
    src/io/tum_source.cpp
    src/io/rig_source.cpp
    src/io/imu_file.cpp
    src/imu/preintegration.cpp
    src/imu/inertial_state.cpp
    src/odometry/wheel_odometry.cpp
    src/calibration/board.cpp
    src/calibration/calibrator.cpp
    src/calibration/validator.cpp
    src/calibration/opencv_import.cpp
    src/calibration/rgbd_check.cpp
    src/frontend/frontend_config.cpp
    src/frontend/first_patch.cpp
    src/frontend/grid_detector.cpp
    src/frontend/outlier_rejection.cpp
    src/frontend/patch_flow.cpp
    src/frontend/feature_tracker.cpp
    src/frontend/rig_tracker.cpp
    src/frontend/orb_features.cpp
    src/frontend/xfeat.cpp
    src/initialization/monocular_initializer.cpp
    src/odometry/monocular_odometry.cpp
    src/odometry/local_map.cpp
    src/odometry/place_loop.cpp
    src/odometry/rig_pnp.cpp
    src/optimization/window_optimizer.cpp
    src/optimization/window_solver.cpp
    src/optimization/pose_graph.cpp
    src/optimization/global_ba.cpp
    src/depth/depth_image.cpp
    src/depth/stereo.cpp
  )
  target_link_libraries(anchora_vision PUBLIC anchora_core ${OpenCV_LIBS} Ceres::ceres)
  target_include_directories(anchora_vision PUBLIC ${OpenCV_INCLUDE_DIRS})

  if(ANCHORA_WITH_ORBBEC)
    if(NOT ORBBEC_SDK_DIR)
      message(FATAL_ERROR "ANCHORA_WITH_ORBBEC=ON requires -DORBBEC_SDK_DIR=<path to OrbbecSDK root>")
    endif()
    set(_orbbec_inc "${ORBBEC_SDK_DIR}/SDK/include")
    set(_orbbec_lib_dir "${ORBBEC_SDK_DIR}/SDK/lib")
    find_library(ORBBEC_SDK_LIBRARY NAMES OrbbecSDK PATHS "${_orbbec_lib_dir}" NO_DEFAULT_PATH REQUIRED)
    target_sources(anchora_vision PRIVATE src/io/orbbec_source.cpp)
    target_include_directories(anchora_vision PUBLIC "${_orbbec_inc}")
    target_link_libraries(anchora_vision PUBLIC "${ORBBEC_SDK_LIBRARY}")
    target_compile_definitions(anchora_vision PUBLIC ANCHORA_HAS_ORBBEC=1)
    if(UNIX AND NOT APPLE)
      set(CMAKE_BUILD_RPATH "${_orbbec_lib_dir}")
    endif()
  endif()

  add_executable(anchora_calib apps/anchora_calib.cpp)
  target_link_libraries(anchora_calib PRIVATE anchora_vision)

  add_executable(anchora_record apps/anchora_record.cpp)
  target_link_libraries(anchora_record PRIVATE anchora_vision)

  add_executable(anchora_track apps/anchora_track.cpp)
  target_link_libraries(anchora_track PRIVATE anchora_vision)

  add_executable(anchora_run apps/anchora_run.cpp)
  target_link_libraries(anchora_run PRIVATE anchora_vision)

  add_executable(anchora_eval apps/anchora_eval.cpp)
  target_link_libraries(anchora_eval PRIVATE anchora_vision)

  # Feature repeatability study (docs/validation/2026-10-28_feature_repeatability.md).
  add_executable(anchora_features apps/anchora_features.cpp)
  target_link_libraries(anchora_features PRIVATE anchora_vision)
endif()

if(ANCHORA_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)
  include(GoogleTest)

  add_executable(anchora_core_tests
    tests/test_camera.cpp
    tests/test_rig_io.cpp
    tests/test_mode.cpp
    tests/test_sanity.cpp
    tests/test_two_view.cpp
    tests/test_trajectory.cpp
    tests/test_rotation.cpp
  )
  target_link_libraries(anchora_core_tests PRIVATE anchora_core GTest::gtest_main)
  gtest_discover_tests(anchora_core_tests)

  if(ANCHORA_BUILD_TOOLS)
    add_executable(anchora_vision_tests tests/test_calibrator.cpp tests/test_frontend.cpp tests/test_initializer.cpp
                                     tests/test_io.cpp tests/test_odometry.cpp tests/test_window_optimizer.cpp
                                     tests/test_pose_graph.cpp tests/test_global_ba.cpp tests/test_loop_evidence.cpp
                                     tests/test_place_loop.cpp tests/test_rgbd.cpp tests/test_rig.cpp tests/test_stereo.cpp
                                     tests/test_imu.cpp)
    target_link_libraries(anchora_vision_tests PRIVATE anchora_vision GTest::gtest_main)
    target_compile_definitions(anchora_vision_tests PRIVATE ANCHORA_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")
    gtest_discover_tests(anchora_vision_tests)
  endif()
endif()
