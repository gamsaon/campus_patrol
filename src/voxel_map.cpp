// One Nav2 VoxelLayer per patrol. Each input is a complete set of synchronous
// returns in the vehicle frame. Do not carry moving objects into the next pose.
#include <algorithm>
#include <cmath>
#include <memory>
#include <nav2_costmap_2d/voxel_layer.hpp>
#include <nav2_util/lifecycle_node.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

using Cloud = sensor_msgs::msg::PointCloud2;
using Grid = nav_msgs::msg::OccupancyGrid;
namespace cost = nav2_costmap_2d;

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  constexpr unsigned int cells = 200;
  constexpr double resolution = 0.20;
  constexpr double radius = cells * resolution / 2;
  auto node = std::make_shared<nav2_util::LifecycleNode>("ws5_voxel_map");
  node->declare_parameter("track_unknown_space", true);
  node->declare_parameter("transform_tolerance", 0.1);
  node->declare_parameter("depth.footprint_clearing_enabled", false);
  node->declare_parameter("depth.z_resolution", 0.15);
  node->declare_parameter("depth.z_voxels", 16);
  node->declare_parameter("depth.max_obstacle_height", 2.35);
  // Mark only columns with hits in at least THREE distinct height bins.
  node->declare_parameter("depth.mark_threshold", 2);
  tf2_ros::Buffer tf(node->get_clock());
  cost::LayeredCostmap map("base_link", false, true);
  map.resizeMap(cells, cells, resolution, -radius, -radius);
  auto layer = std::make_shared<cost::VoxelLayer>();
  map.addPlugin(layer);
  layer->initialize(&map, "depth", &tf, node, node->get_node_base_interface()->get_default_callback_group());
  auto output = node->create_publisher<Grid>("/ws5_obstacles/voxel_grid", 1);
  output->on_activate();
  auto input = node->create_subscription<Cloud>("/ws5_obstacles/points", 1,
    [&](Cloud::ConstSharedPtr cloud) {
      if (cloud->header.frame_id != "base_link" || cloud->height != 1 ||
          cloud->point_step != 12 || cloud->data.size() != 12ULL * cloud->width ||
          cloud->fields.size() != 3 || cloud->fields[0].name != "x" ||
          cloud->fields[1].name != "y" || cloud->fields[2].name != "z") {
        RCLCPP_ERROR(node->get_logger(), "Expected vehicle-frame XYZ32");
        return;
      }
      layer->clearStaticObservations(true, true);
      layer->reset();
      layer->addExtraBounds(-radius, -radius, radius, radius);
      if (cloud->width) {
        geometry_msgs::msg::Point origin;
        cost::Observation sample(origin, *cloud, radius, 0., radius, 0.);
        // This API supplies an already transformed observation. Replaced per frame.
        layer->addStaticObservation(sample, true, false);
      }
      map.updateMap(0., 0., 0.);
      Grid out;
      out.header = cloud->header;
      out.info.resolution = resolution;
      out.info.width = out.info.height = cells;
      out.info.origin.position.x = out.info.origin.position.y = -radius;
      out.info.origin.orientation.w = 1.;
      const auto *raw = map.getCostmap()->getCharMap();
      out.data.resize(cells * cells);
      // No return does not imply free road. The consumer adds observed ground.
      std::transform(raw, raw + out.data.size(), out.data.begin(),
        [](unsigned char c) {return c == cost::LETHAL_OBSTACLE ? 100 : -1;});
      output->publish(out);
    });
  RCLCPP_INFO(node->get_logger(), "Nav2 VoxelLayer ready, %u x %u cells", cells, cells);
  rclcpp::spin(node->get_node_base_interface());
  output->on_deactivate();
  rclcpp::shutdown();
  return 0;
}
