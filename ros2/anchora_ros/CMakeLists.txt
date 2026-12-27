cmake_minimum_required(VERSION 3.21)
project(anchora_ros LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# Anchora is built along, with its own OpenCV and Ceres from vcpkg (see build.sh). cv_bridge is not used: it would
# bring the system's OpenCV, another version, into the same program.
set(ANCHORA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "The Anchora source tree")
set(ANCHORA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
get_filename_component(_anchora_root "${ANCHORA_ROOT}" REALPATH)
add_subdirectory("${_anchora_root}" anchora EXCLUDE_FROM_ALL)

add_executable(anchora_node src/anchora_node.cpp)
target_compile_options(anchora_node PRIVATE -Wall -Wextra)
target_link_libraries(anchora_node anchora_vision)
ament_target_dependencies(anchora_node geometry_msgs nav_msgs rclcpp sensor_msgs tf2_ros)

install(TARGETS anchora_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/play.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
ament_package()
