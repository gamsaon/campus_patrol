cmake_minimum_required(VERSION 3.16)
project(campus_patrol)
find_package(ament_cmake REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
add_executable(patrol_voxel src/voxel_map.cpp)
target_compile_features(patrol_voxel PRIVATE cxx_std_17)
target_link_libraries(patrol_voxel PRIVATE nav2_costmap_2d::layers
                                          nav2_costmap_2d::nav2_costmap_2d_core)
install(TARGETS patrol_voxel DESTINATION lib/${PROJECT_NAME})

# Keep individual source files small enough for a normal GitHub clone.
set(reference "${CMAKE_CURRENT_BINARY_DIR}/reference.npz")
file(GLOB_RECURSE assets CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/assets/*")
add_custom_command(OUTPUT "${reference}"
  COMMAND /usr/bin/python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/scripts/assets.py"
          "${CMAKE_CURRENT_SOURCE_DIR}/assets" "${reference}"
  DEPENDS ${assets} scripts/assets.py VERBATIM)
add_custom_target(verify_map ALL DEPENDS "${reference}")
set(share share/${PROJECT_NAME})
install(DIRECTORY assets/map assets/models DESTINATION ${share}/assets)
install(FILES "${reference}" DESTINATION ${share}/assets/map)
install(DIRECTORY scripts launch DESTINATION ${share}
        PATTERN "__pycache__" EXCLUDE PATTERN "*.pyc" EXCLUDE)
install(FILES THIRD_PARTY.md ULTRALYTICS_LICENSE DESTINATION ${share})
ament_package()
