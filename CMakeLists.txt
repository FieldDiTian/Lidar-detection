cmake_minimum_required(VERSION 3.16)
project(lidar_detection VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(
  LIDAR_DETECTION_BUILD_STAGE_C
  "Build the Stage C tracker, runtime node, and Stage C/Foxglove tests"
  ON
)
option(
  LIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE
  "Require the exact small_gicp install and decoder source from PERCEPTION_WS_ROOT"
  OFF
)

find_package(ament_cmake REQUIRED)
find_package(Boost REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(PCL REQUIRED COMPONENTS io)

if(DEFINED ENV{PERCEPTION_WS_ROOT}
  AND NOT "$ENV{PERCEPTION_WS_ROOT}" STREQUAL "")
  set(_DEFAULT_PERCEPTION_WS_ROOT "$ENV{PERCEPTION_WS_ROOT}")
else()
  set(_DEFAULT_PERCEPTION_WS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../perception-ws")
endif()
get_filename_component(_DEFAULT_PERCEPTION_WS_ROOT
  "${_DEFAULT_PERCEPTION_WS_ROOT}"
  ABSOLUTE
)
set(
  PERCEPTION_WS_ROOT
  "${_DEFAULT_PERCEPTION_WS_ROOT}"
  CACHE PATH
  "perception-ws checkout that owns the validated Luminar decoder/codec"
)
set(
  LIDAR_DETECTION_LUMINAR_SDK_ROOT
  "${PERCEPTION_WS_ROOT}/src/pcap/thirdparty/luminar_sdk"
  CACHE PATH
  "Root of the Luminar SDK headers used by the perception-ws decoder"
)
if(NOT EXISTS "${LIDAR_DETECTION_LUMINAR_SDK_ROOT}/lib")
  message(FATAL_ERROR
    "LIDAR_DETECTION_LUMINAR_SDK_ROOT="
    "${LIDAR_DETECTION_LUMINAR_SDK_ROOT} does not contain the Luminar SDK"
  )
endif()
if(LIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE AND NOT EXISTS
  "${PERCEPTION_WS_ROOT}/src/pcap/src/decoders/luminar_iris_decoder.cpp")
  message(FATAL_ERROR
    "Strict provenance requires the validated perception-ws decoder below "
    "PERCEPTION_WS_ROOT=${PERCEPTION_WS_ROOT}"
  )
endif()
file(GLOB _PERCEPTION_WS_LUMINAR_INCLUDE_DIRS
  LIST_DIRECTORIES true
  CONFIGURE_DEPENDS
  "${LIDAR_DETECTION_LUMINAR_SDK_ROOT}/lib/*/include"
)
if(NOT _PERCEPTION_WS_LUMINAR_INCLUDE_DIRS)
  message(FATAL_ERROR
    "No Luminar SDK headers found below "
    "${LIDAR_DETECTION_LUMINAR_SDK_ROOT}"
  )
endif()
add_library(perception_ws_luminar_headers INTERFACE)
target_include_directories(perception_ws_luminar_headers
  SYSTEM INTERFACE
    ${_PERCEPTION_WS_LUMINAR_INCLUDE_DIRS}
)

set(
  LIDAR_DETECTION_SMALL_GICP_PREFIX
  "${PERCEPTION_WS_ROOT}/install/small_gicp"
  CACHE PATH
  "Preferred small_gicp install prefix; standard package lookup remains available"
)
set(_EXPECTED_SMALL_GICP_DIR
  "${LIDAR_DETECTION_SMALL_GICP_PREFIX}/lib/cmake/small_gicp"
)

if(LIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE)
  if(NOT EXISTS "${_EXPECTED_SMALL_GICP_DIR}/small_gicp-config.cmake")
    message(FATAL_ERROR
      "Strict provenance requires the perception-ws small_gicp config: "
      "${_EXPECTED_SMALL_GICP_DIR}"
    )
  endif()

  # Ignore a caller-provided package directory, an old CMake cache, and the
  # ambient prefix path. Strict mode exists to reproduce the accepted Laguna
  # build against the exact perception-ws installation.
  unset(small_gicp_DIR)
  unset(small_gicp_DIR CACHE)
  find_package(small_gicp 1.0.0 EXACT CONFIG REQUIRED
    PATHS "${LIDAR_DETECTION_SMALL_GICP_PREFIX}"
    NO_DEFAULT_PATH
  )
else()
  # In a merged Colcon workspace, package.xml makes small_gicp build first and
  # its install prefix is provided through CMAKE_PREFIX_PATH. The hint keeps
  # adjacent standalone checkouts convenient without hard-coding that layout.
  find_package(small_gicp 1.0.0 CONFIG REQUIRED
    HINTS "${LIDAR_DETECTION_SMALL_GICP_PREFIX}"
  )
endif()

if(NOT TARGET small_gicp::small_gicp)
  message(FATAL_ERROR "Missing small_gicp::small_gicp imported target")
endif()

if(LIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE)
  get_filename_component(_EXPECTED_SMALL_GICP_DIR_REAL
    "${_EXPECTED_SMALL_GICP_DIR}"
    REALPATH
  )
  get_filename_component(_RESOLVED_SMALL_GICP_DIR_REAL
    "${small_gicp_DIR}"
    REALPATH
  )
  if(NOT "${_RESOLVED_SMALL_GICP_DIR_REAL}" STREQUAL
    "${_EXPECTED_SMALL_GICP_DIR_REAL}")
    message(FATAL_ERROR
      "small_gicp resolved outside the strict prefix: ${small_gicp_DIR}"
    )
  endif()
  get_target_property(_SMALL_GICP_INCLUDES
    small_gicp::small_gicp
    INTERFACE_INCLUDE_DIRECTORIES
  )
  if(NOT "${_SMALL_GICP_INCLUDES}" STREQUAL
    "${LIDAR_DETECTION_SMALL_GICP_PREFIX}/include")
    message(FATAL_ERROR
      "Unexpected small_gicp includes: ${_SMALL_GICP_INCLUDES}"
    )
  endif()
  get_filename_component(_EXPECTED_SMALL_GICP_LIBRARY_REAL
    "${LIDAR_DETECTION_SMALL_GICP_PREFIX}/lib/libsmall_gicp.so"
    REALPATH
  )
  foreach(_CFG RELEASE RELWITHDEBINFO)
    get_target_property(_SMALL_GICP_LOCATION
      small_gicp::small_gicp
      "IMPORTED_LOCATION_${_CFG}"
    )
    get_filename_component(_SMALL_GICP_LOCATION_REAL
      "${_SMALL_GICP_LOCATION}"
      REALPATH
    )
    if(NOT "${_SMALL_GICP_LOCATION_REAL}" STREQUAL
      "${_EXPECTED_SMALL_GICP_LIBRARY_REAL}")
      message(FATAL_ERROR
        "Unexpected small_gicp ${_CFG} library: ${_SMALL_GICP_LOCATION}"
      )
    endif()
  endforeach()
  message(STATUS "Strict small_gicp_DIR=${small_gicp_DIR}")
  message(STATUS "Strict small_gicp includes=${_SMALL_GICP_INCLUDES}")
  message(STATUS
    "Strict small_gicp library=${_EXPECTED_SMALL_GICP_LIBRARY_REAL}"
  )
else()
  message(STATUS "Resolved small_gicp_DIR=${small_gicp_DIR}")
endif()

add_library(lidar_detection_core
  src/ego_motion_deskewer.cpp
  src/map_surface_index.cpp
  src/multi_sensor_merger.cpp
  src/perception_ws_luminar_adapter.cpp
  src/pose_interpolator.cpp
  src/range_image_segmenter.cpp
  src/stage_a_cluster_adapter.cpp
  src/vehicle_pose_estimator.cpp
)
set_target_properties(lidar_detection_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(lidar_detection_core
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_include_directories(lidar_detection_core
  SYSTEM PRIVATE
    ${Boost_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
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
  Eigen3::Eigen
  perception_ws_luminar_headers
  ${PCL_LIBRARIES}
  small_gicp::small_gicp
)

if(LIDAR_DETECTION_BUILD_STAGE_C)
  add_library(lidar_detection_stage_c_core
    src/cvtr_tracker.cpp
    src/stable_ui_target_selector.cpp
    src/vehicle_detection_measurement_adapter.cpp
  )
  set_target_properties(lidar_detection_stage_c_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(lidar_detection_stage_c_core
    PUBLIC
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
      "$<INSTALL_INTERFACE:include>"
  )
  target_compile_options(lidar_detection_stage_c_core PRIVATE
    -Wall
    -Wextra
    -Wpedantic
  )
  ament_target_dependencies(lidar_detection_stage_c_core
    sensor_msgs
  )
  target_link_libraries(lidar_detection_stage_c_core
    Eigen3::Eigen
  )
endif()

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
  nav_msgs
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
)

add_library(segmentation_component SHARED
  src/segmentation_node.cpp
)
target_link_libraries(segmentation_component
  lidar_detection_core
)
target_compile_definitions(segmentation_component PRIVATE
  LIDAR_DETECTION_COMPONENT_BUILD=1
)
target_compile_options(segmentation_component PRIVATE
  -Wall
  -Wextra
  -Wpedantic
)
ament_target_dependencies(segmentation_component
  diagnostic_msgs
  geometry_msgs
  nav_msgs
  rclcpp
  rclcpp_components
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
)
rclcpp_components_register_nodes(segmentation_component
  "lidar_detection::LagunaSegmentationNode"
)

add_executable(vehicle_detection_node
  src/vehicle_detection_node.cpp
)
target_link_libraries(vehicle_detection_node
  lidar_detection_core
  OpenSSL::Crypto
)
target_compile_options(vehicle_detection_node PRIVATE
  -Wall
  -Wextra
  -Wpedantic
)
ament_target_dependencies(vehicle_detection_node
  diagnostic_msgs
  geometry_msgs
  nav_msgs
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
)

add_library(vehicle_detection_component SHARED
  src/vehicle_detection_node.cpp
)
target_link_libraries(vehicle_detection_component
  lidar_detection_core
  OpenSSL::Crypto
)
target_compile_definitions(vehicle_detection_component PRIVATE
  LIDAR_DETECTION_COMPONENT_BUILD=1
)
target_compile_options(vehicle_detection_component PRIVATE
  -Wall
  -Wextra
  -Wpedantic
)
ament_target_dependencies(vehicle_detection_component
  diagnostic_msgs
  geometry_msgs
  nav_msgs
  rclcpp
  rclcpp_components
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
)
rclcpp_components_register_nodes(vehicle_detection_component
  "lidar_detection::VehicleDetectionNode"
)

if(LIDAR_DETECTION_BUILD_STAGE_C)
  add_executable(target_tracking_node
    src/target_tracking_node.cpp
  )
  target_link_libraries(target_tracking_node
    lidar_detection_stage_c_core
  )
  target_compile_options(target_tracking_node PRIVATE
    -Wall
    -Wextra
    -Wpedantic
  )
  ament_target_dependencies(target_tracking_node
    diagnostic_msgs
    geometry_msgs
    nav_msgs
    rclcpp
    sensor_msgs
    std_msgs
    visualization_msgs
  )

  add_library(target_tracking_component SHARED
    src/target_tracking_node.cpp
  )
  target_link_libraries(target_tracking_component
    lidar_detection_stage_c_core
  )
  target_compile_definitions(target_tracking_component PRIVATE
    LIDAR_DETECTION_COMPONENT_BUILD=1
  )
  target_compile_options(target_tracking_component PRIVATE
    -Wall
    -Wextra
    -Wpedantic
  )
  ament_target_dependencies(target_tracking_component
    diagnostic_msgs
    geometry_msgs
    nav_msgs
    rclcpp
    rclcpp_components
    sensor_msgs
    std_msgs
    visualization_msgs
  )
  rclcpp_components_register_nodes(target_tracking_component
    "lidar_detection::TargetTrackingNode"
  )
endif()

set(_LIDAR_DETECTION_INSTALL_TARGETS
  lidar_detection_core
  segmentation_node
  segmentation_component
  vehicle_detection_node
  vehicle_detection_component
)
if(LIDAR_DETECTION_BUILD_STAGE_C)
  list(APPEND _LIDAR_DETECTION_INSTALL_TARGETS
    lidar_detection_stage_c_core
    target_tracking_node
    target_tracking_component
  )
endif()
install(
  TARGETS ${_LIDAR_DETECTION_INSTALL_TARGETS}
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
  FILES CHANGELOG.rst LICENSE
  DESTINATION share/${PROJECT_NAME}
)
install(
  FILES
    docs/stage_a_acceptance.json
    docs/stage_a_acceptance_manifest.json
    docs/stage_b_acceptance.json
    docs/stage_b_acceptance_historical_v1.json
    docs/stage_b_bias_guard_acceptance_addendum.json
    docs/stage_b_bias_guard_center_policy.json
    docs/stage_c_acceptance.json
  DESTINATION share/${PROJECT_NAME}/docs
)
install(
  PROGRAMS
    scripts/assess_stage_a_acceptance.py
    scripts/build_stage_a_acceptance_manifest.py
    scripts/assess_stage_b_acceptance.py
    scripts/assess_stage_c_acceptance.py
    scripts/build_stage_b_stage_c_handoff.py
    scripts/build_stage_b_result_manifest.py
    scripts/build_foxglove_demo_bag.py
    scripts/laguna_gt_overlay_node.py
    scripts/laguna_track_box_overlay_node.py
    scripts/monitor_full_live_evidence.py
    scripts/evaluate_full_continuous_section_v.py
    scripts/audit_laguna_assumptions.py
    scripts/audit_stage_a_ground_pair_guard.py
    scripts/audit_stage_b_false_positive_proxy.py
    scripts/audit_stage_b_center_policy.py
    scripts/audit_stage_b_motion_distortion.py
    scripts/audit_stage_b_raw_observability.py
    scripts/audit_stage_b_replay_time.py
    scripts/audit_stage_b_target_lineage.py
    scripts/audit_stage_b_test_evidence.py
    scripts/audit_stage_b_track_reference.py
    scripts/audit_stage_b_wire.py
    scripts/audit_stage_c_internal_invariance.py
    scripts/audit_stage_c_replay_time.py
    scripts/evaluate_stage_a_ground_quality.py
    scripts/evaluate_stage_a_normal_knn.py
    scripts/evaluate_stage_a_opponent_proxy.py
    scripts/evaluate_stage_b_dimension_sensitivity.py
    scripts/evaluate_stage_b_center_calibration.py
    scripts/evaluate_stage_b_nms_sensitivity.py
    scripts/evaluate_stage_b_pose.py
    scripts/evaluate_stage_c_tracking.py
    scripts/generate_stage_b_shared_evidence.py
    scripts/generate_stage_c_tested_source.py
    scripts/run_stage_c_windows.py
    scripts/run_stage_b_windows.py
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

  ament_add_gtest(test_three_sensor_approximate_time_synchronizer
    test/test_three_sensor_approximate_time_synchronizer.cpp
  )
  if(TARGET test_three_sensor_approximate_time_synchronizer)
    target_link_libraries(test_three_sensor_approximate_time_synchronizer
      lidar_detection_core
    )
  endif()

  ament_add_gtest(test_segmentation_finalize_state
    test/test_segmentation_finalize_state.cpp
  )
  if(TARGET test_segmentation_finalize_state)
    target_link_libraries(test_segmentation_finalize_state
      lidar_detection_core
    )
  endif()

  ament_add_gtest(test_input_transport_timing
    test/test_input_transport_timing.cpp
  )
  if(TARGET test_input_transport_timing)
    target_link_libraries(test_input_transport_timing lidar_detection_core)
  endif()

  ament_add_gtest(test_ego_motion_deskewer
    test/test_ego_motion_deskewer.cpp
  )
  if(TARGET test_ego_motion_deskewer)
    target_link_libraries(test_ego_motion_deskewer lidar_detection_core)
  endif()

  ament_add_gtest(test_map_surface_index
    test/test_map_surface_index.cpp
  )
  if(TARGET test_map_surface_index)
    target_link_libraries(test_map_surface_index lidar_detection_core)
  endif()

  ament_add_gtest(test_pose_interpolator
    test/test_pose_interpolator.cpp
  )
  if(TARGET test_pose_interpolator)
    target_link_libraries(test_pose_interpolator lidar_detection_core)
  endif()

  ament_add_gtest(test_replay_epoch_guard
    test/test_replay_epoch_guard.cpp
  )
  if(TARGET test_replay_epoch_guard)
    target_link_libraries(test_replay_epoch_guard lidar_detection_core)
  endif()

  ament_add_gtest(test_stage_a_cluster_adapter
    test/test_stage_a_cluster_adapter.cpp
  )
  if(TARGET test_stage_a_cluster_adapter)
    target_link_libraries(test_stage_a_cluster_adapter lidar_detection_core)
    ament_target_dependencies(test_stage_a_cluster_adapter sensor_msgs)
  endif()

  ament_add_gtest(test_vehicle_pose_estimator
    test/test_vehicle_pose_estimator.cpp
  )
  if(TARGET test_vehicle_pose_estimator)
    target_link_libraries(test_vehicle_pose_estimator lidar_detection_core)
  endif()

  if(LIDAR_DETECTION_BUILD_STAGE_C)
    ament_add_gtest(test_cvtr_tracker
      test/test_cvtr_tracker.cpp
    )
    if(TARGET test_cvtr_tracker)
      target_link_libraries(test_cvtr_tracker lidar_detection_stage_c_core)
    endif()

    ament_add_gtest(test_stable_ui_target_selector
      test/test_stable_ui_target_selector.cpp
    )
    if(TARGET test_stable_ui_target_selector)
      target_link_libraries(
        test_stable_ui_target_selector
        lidar_detection_stage_c_core
      )
    endif()

    ament_add_gtest(test_vehicle_detection_measurement_adapter
      test/test_vehicle_detection_measurement_adapter.cpp
    )
    if(TARGET test_vehicle_detection_measurement_adapter)
      target_link_libraries(test_vehicle_detection_measurement_adapter
        lidar_detection_stage_c_core
      )
      ament_target_dependencies(test_vehicle_detection_measurement_adapter
        sensor_msgs
      )
    endif()

    ament_add_gtest(test_sensor_time_epoch_guard
      test/test_sensor_time_epoch_guard.cpp
    )
    if(TARGET test_sensor_time_epoch_guard)
      target_link_libraries(test_sensor_time_epoch_guard
        lidar_detection_stage_c_core
      )
    endif()

    ament_add_gtest(test_prediction_horizon_guard
      test/test_prediction_horizon_guard.cpp
    )
    if(TARGET test_prediction_horizon_guard)
      target_link_libraries(test_prediction_horizon_guard
        lidar_detection_stage_c_core
      )
    endif()
  endif()

  ament_add_pytest_test(test_laguna_config
    test/test_laguna_config.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_acceptance
    test/test_stage_a_acceptance.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_a_manifest_builder
    test/test_stage_a_manifest_builder.py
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
  ament_add_pytest_test(test_stage_b_evaluator
    test/test_stage_b_evaluator.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_false_positive_proxy
    test/test_stage_b_false_positive_proxy.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_acceptance
    test/test_stage_b_acceptance.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_bias_guard_acceptance
    test/test_stage_b_bias_guard_acceptance.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_center_policy
    test/test_stage_b_center_policy.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_config
    test/test_stage_b_config.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_raw_observability
    test/test_stage_b_raw_observability.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_target_lineage
    test/test_stage_b_target_lineage.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_replay_time
    test/test_stage_b_replay_time.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_shared_evidence
    test/test_stage_b_shared_evidence.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_wire
    test/test_stage_b_wire.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_dimension_sensitivity
    test/test_stage_b_dimension_sensitivity.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_center_calibration
    test/test_stage_b_center_calibration.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_motion_distortion
    test/test_stage_b_motion_distortion.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_nms_sensitivity
    test/test_stage_b_nms_sensitivity.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_test_evidence
    test/test_stage_b_test_evidence.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_track_reference
    test/test_stage_b_track_reference.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_runner
    test/test_stage_b_runner.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_backend_composition
    test/test_backend_composition.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_full_live_evidence_monitor
    test/test_full_live_evidence_monitor.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_full_continuous_section_v
    test/test_full_continuous_section_v.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_stage_b_result_manifest
    test/test_stage_b_result_manifest.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_laguna_gt_overlay_node
    test/test_laguna_gt_overlay_node.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_laguna_track_box_overlay_node
    test/test_laguna_track_box_overlay_node.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  ament_add_pytest_test(test_laguna_foxglove_online
    test/test_laguna_foxglove_online.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  if(LIDAR_DETECTION_BUILD_STAGE_C)
    ament_add_pytest_test(test_stage_c_runner
      test/test_stage_c_runner.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_config
      test/test_stage_c_config.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_temporal_contract
      test/test_stage_c_temporal_contract.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_evaluator
      test/test_stage_c_evaluator.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_replay_time
      test/test_stage_c_replay_time.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_internal_invariance
      test/test_stage_c_internal_invariance.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_acceptance
      test/test_stage_c_acceptance.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_motion_guard_acceptance
      test/test_stage_c_motion_guard_acceptance.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_c_tested_source
      test/test_stage_c_tested_source.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_stage_b_stage_c_handoff
      test/test_stage_b_stage_c_handoff.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    ament_add_pytest_test(test_foxglove_demo_builder
      test/test_foxglove_demo_builder.py
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
  endif()
endif()

# The static core is shared by this package's nodes and tests only.  Its PCL
# and pinned perception-ws small_gicp implementation details are intentionally
# not advertised as a stable cross-package ABI.  Stage C remains in this
# package but uses a separate optional core so Stage A/B validation does not
# compile or register Stage C implementation and tests.

ament_package()
