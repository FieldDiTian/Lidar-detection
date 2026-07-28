cmake_minimum_required(VERSION 3.16)
project(lidar_detection VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

get_filename_component(
  _DEFAULT_PERCEPTION_WS_ROOT
  "${CMAKE_CURRENT_SOURCE_DIR}/../perception-ws"
  ABSOLUTE
)
set(
  PERCEPTION_WS_ROOT
  "${_DEFAULT_PERCEPTION_WS_ROOT}"
  CACHE PATH
  "Sibling perception-ws checkout that owns the validated Luminar decoder/codec"
)
set(
  _PERCEPTION_WS_LUMINAR_SDK
  "${PERCEPTION_WS_ROOT}/src/pcap/thirdparty/luminar_sdk"
)
if(NOT EXISTS
  "${PERCEPTION_WS_ROOT}/src/pcap/src/decoders/luminar_iris_decoder.cpp"
  OR NOT EXISTS "${_PERCEPTION_WS_LUMINAR_SDK}/lib")
  message(FATAL_ERROR
    "PERCEPTION_WS_ROOT=${PERCEPTION_WS_ROOT} does not contain the "
    "validated perception-ws Luminar decoder and SDK"
  )
endif()
file(GLOB _PERCEPTION_WS_LUMINAR_INCLUDE_DIRS
  LIST_DIRECTORIES true
  CONFIGURE_DEPENDS
  "${_PERCEPTION_WS_LUMINAR_SDK}/lib/*/include"
)
if(NOT _PERCEPTION_WS_LUMINAR_INCLUDE_DIRS)
  message(FATAL_ERROR
    "No Luminar SDK headers found below ${_PERCEPTION_WS_LUMINAR_SDK}"
  )
endif()
add_library(perception_ws_luminar_headers INTERFACE)
target_include_directories(perception_ws_luminar_headers
  SYSTEM INTERFACE
    ${_PERCEPTION_WS_LUMINAR_INCLUDE_DIRS}
)

add_library(lidar_detection_core
  src/multi_sensor_merger.cpp
  src/perception_ws_luminar_adapter.cpp
  src/range_image_segmenter.cpp
)
target_include_directories(lidar_detection_core
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_compile_options(lidar_detection_core PRIVATE
  -Wall
  -Wextra
  -Wpedantic
)
ament_target_dependencies(lidar_detection_core
  sensor_msgs
)
target_link_libraries(lidar_detection_core
  perception_ws_luminar_headers
)

add_executable(segmentation_node
  src/segmentation_node.cpp
)
target_link_libraries(segmentation_node
  lidar_detection_core
)
target_compile_options(segmentation_node PRIVATE
  -Wall
  -Wextra
  -Wpedantic
)
ament_target_dependencies(segmentation_node
  diagnostic_msgs
  geometry_msgs
  rclcpp
  sensor_msgs
  std_msgs
  visualization_msgs
)

install(
  TARGETS
    lidar_detection_core
    segmentation_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(
  DIRECTORY include/
  DESTINATION include
)
install(
  DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)
install(
  PROGRAMS
    scripts/assess_stage_a_acceptance.py
    scripts/audit_laguna_assumptions.py
    scripts/audit_stage_a_ground_pair_guard.py
    scripts/evaluate_stage_a_ground_quality.py
    scripts/evaluate_stage_a_normal_knn.py
    scripts/evaluate_stage_a_opponent_proxy.py
    scripts/summarize_stage_a_replay.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)

  ament_add_gtest(test_range_image_segmenter
    test/test_range_image_segmenter.cpp
  )
  if(TARGET test_range_image_segmenter)
    target_link_libraries(test_range_image_segmenter lidar_detection_core)
  endif()

  ament_add_gtest(test_perception_ws_luminar_adapter
    test/test_perception_ws_luminar_adapter.cpp
  )
  if(TARGET test_perception_ws_luminar_adapter)
    target_link_libraries(test_perception_ws_luminar_adapter
      lidar_detection_core
      perception_ws_luminar_headers
    )
    ament_target_dependencies(test_perception_ws_luminar_adapter sensor_msgs)
  endif()

  ament_add_gtest(test_multi_sensor_merger
    test/test_multi_sensor_merger.cpp
  )
  if(TARGET test_multi_sensor_merger)
    target_link_libraries(test_multi_sensor_merger lidar_detection_core)
  endif()

  ament_add_pytest_test(test_laguna_config
    test/test_laguna_config.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_acceptance
    test/test_stage_a_acceptance.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_summary
    test/test_stage_a_summary.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_ground_quality
    test/test_stage_a_ground_quality.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_ground_pair_guard
    test/test_stage_a_ground_pair_guard.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_opponent_proxy
    test/test_stage_a_opponent_proxy.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_normal_knn
    test/test_stage_a_normal_knn.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
endif()

ament_export_include_directories(include)
ament_export_libraries(lidar_detection_core)
ament_export_dependencies(sensor_msgs)

ament_package()
