#include "lidar_detection/map_surface_index.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace lidar_detection {
namespace {

class TemporaryPcd {
public:
  explicit TemporaryPcd(const std::string &contents) {
    static std::atomic<unsigned int> sequence{0U};
    const auto timestamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("lidar_detection_map_surface_" + std::to_string(timestamp) + "_" +
             std::to_string(sequence.fetch_add(1U)) + ".pcd");

    std::ofstream stream(path_);
    if (!stream) {
      throw std::runtime_error("failed to create temporary PCD");
    }
    stream << contents;
    if (!stream) {
      throw std::runtime_error("failed to write temporary PCD");
    }
  }

  ~TemporaryPcd() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  TemporaryPcd(const TemporaryPcd &) = delete;
  TemporaryPcd &operator=(const TemporaryPcd &) = delete;

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return path_;
  }

private:
  std::filesystem::path path_;
};

std::string validPcdContents() {
  return R"pcd(# .PCD v0.7
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH 5
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 5
DATA ascii
0.1 0.1 5
0.2 0.2 -3
1.1 0.1 2
1.2 0.2 4
-0.2 2.1 7
)pcd";
}

std::string emptyPcdContents() {
  return R"pcd(# .PCD v0.7
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH 0
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 0
DATA ascii
)pcd";
}

std::string nonFinitePcdContents() {
  return R"pcd(# .PCD v0.7
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH 2
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 2
DATA ascii
0 0 0
nan 1 2
)pcd";
}

TEST(MapSurfaceIndexTest, DeterministicallyBuildsAPlanarOwningIndex) {
  const TemporaryPcd pcd(validPcdContents());

  MapSurfaceIndex first;
  first.load(pcd.path().string(), 1.0);
  ASSERT_TRUE(first.loaded());

  const MapSurfaceIndexStats &stats = first.stats();
  EXPECT_EQ(stats.source_path, pcd.path().string());
  EXPECT_EQ(stats.raw_point_count, 5U);
  // The two pairs differ in Z but share XY voxels. Flattening before the
  // deterministic small_gicp sampler must therefore produce three points.
  EXPECT_EQ(stats.downsampled_point_count, 3U);
  EXPECT_DOUBLE_EQ(stats.voxel_size_m, 1.0);

  EXPECT_NEAR(stats.raw_bounds.min_x, -0.2, 1.0e-6);
  EXPECT_NEAR(stats.raw_bounds.min_y, 0.1, 1.0e-6);
  EXPECT_NEAR(stats.raw_bounds.min_z, -3.0, 1.0e-6);
  EXPECT_NEAR(stats.raw_bounds.max_x, 1.2, 1.0e-6);
  EXPECT_NEAR(stats.raw_bounds.max_y, 2.1, 1.0e-6);
  EXPECT_NEAR(stats.raw_bounds.max_z, 7.0, 1.0e-6);

  EXPECT_NEAR(first.nearest_xy_distance(0.15, 0.15), 0.0, 1.0e-6);
  EXPECT_NEAR(first.nearest_xy_distance(0.15, 0.65), 0.5, 1.0e-6);
  EXPECT_NEAR(first.nearest_xy_distance(-0.2, 2.1), 0.0, 1.0e-6);

  MapSurfaceIndex second;
  second.load(pcd.path().string(), 1.0);
  EXPECT_EQ(second.stats().raw_point_count, stats.raw_point_count);
  EXPECT_EQ(second.stats().downsampled_point_count,
            stats.downsampled_point_count);
  EXPECT_NEAR(second.nearest_xy_distance(0.15, 0.65),
              first.nearest_xy_distance(0.15, 0.65), 1.0e-12);
}

TEST(MapSurfaceIndexTest, RejectsInvalidVoxelSizesAndQueries) {
  const TemporaryPcd pcd(validPcdContents());
  MapSurfaceIndex index;

  EXPECT_THROW((void)index.nearest_xy_distance(0.0, 0.0), std::logic_error);
  EXPECT_THROW(index.load(pcd.path().string(), 0.0), std::invalid_argument);
  EXPECT_THROW(index.load(pcd.path().string(), -1.0), std::invalid_argument);
  EXPECT_THROW(
      index.load(pcd.path().string(), std::numeric_limits<double>::infinity()),
      std::invalid_argument);
  EXPECT_THROW(
      index.load(pcd.path().string(), std::numeric_limits<double>::quiet_NaN()),
      std::invalid_argument);

  index.load(pcd.path().string(), 1.0);
  EXPECT_THROW((void)index.nearest_xy_distance(
                   std::numeric_limits<double>::quiet_NaN(), 0.0),
               std::invalid_argument);
  EXPECT_THROW((void)index.nearest_xy_distance(
                   0.0, std::numeric_limits<double>::infinity()),
               std::invalid_argument);
}

TEST(MapSurfaceIndexTest, RejectsMissingEmptyAndNonFiniteClouds) {
  const TemporaryPcd valid(validPcdContents());
  const TemporaryPcd empty(emptyPcdContents());
  const TemporaryPcd non_finite(nonFinitePcdContents());

  MapSurfaceIndex index;
  EXPECT_THROW(index.load("", 1.0), std::invalid_argument);
  EXPECT_THROW(index.load(valid.path().string() + ".missing", 1.0),
               std::runtime_error);
  EXPECT_THROW(index.load(empty.path().string(), 1.0), std::runtime_error);
  EXPECT_THROW(index.load(non_finite.path().string(), 1.0), std::runtime_error);
  EXPECT_FALSE(index.loaded());
}

TEST(MapSurfaceIndexTest, FailedReloadPreservesThePreviousIndex) {
  const TemporaryPcd valid(validPcdContents());
  const TemporaryPcd non_finite(nonFinitePcdContents());

  MapSurfaceIndex index;
  index.load(valid.path().string(), 1.0);
  const double baseline = index.nearest_xy_distance(0.15, 0.65);
  const std::size_t baseline_count = index.stats().downsampled_point_count;

  EXPECT_THROW(index.load(non_finite.path().string(), 1.0), std::runtime_error);
  ASSERT_TRUE(index.loaded());
  EXPECT_EQ(index.stats().source_path, valid.path().string());
  EXPECT_EQ(index.stats().downsampled_point_count, baseline_count);
  EXPECT_NEAR(index.nearest_xy_distance(0.15, 0.65), baseline, 1.0e-12);
}

TEST(MapSurfaceIndexTest, OptInExactLagunaMasterRuntimeAudit) {
  const char *path = std::getenv("LIDAR_DETECTION_REAL_MAP");
  if (path == nullptr || std::string(path).empty()) {
    GTEST_SKIP() << "set LIDAR_DETECTION_REAL_MAP for the 32.5M-point audit";
  }

  MapSurfaceIndex index;
  index.load(path, 0.25);
  ASSERT_TRUE(index.loaded());
  const auto &stats = index.stats();
  EXPECT_EQ(stats.raw_point_count, 32'494'754U);
  EXPECT_GT(stats.downsampled_point_count, 0U);
  EXPECT_LT(stats.downsampled_point_count, stats.raw_point_count);
  EXPECT_NEAR(stats.raw_bounds.min_x, -266.241394, 1.0e-3);
  EXPECT_NEAR(stats.raw_bounds.min_y, -877.278564, 1.0e-3);
  EXPECT_NEAR(stats.raw_bounds.min_z, -26.004795, 1.0e-3);
  EXPECT_NEAR(stats.raw_bounds.max_x, 701.035340, 1.0e-3);
  EXPECT_NEAR(stats.raw_bounds.max_y, 291.631836, 1.0e-3);
  EXPECT_NEAR(stats.raw_bounds.max_z, 70.733955, 1.0e-3);
  EXPECT_TRUE(std::isfinite(index.nearest_xy_distance(0.0, 0.0)));
}

} // namespace
} // namespace lidar_detection
