// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// anchora_eval: ATE / RPE of an estimated trajectory against ground truth (TUM format).
// See docs/design/06_tracking_and_keyframes.md.
#include "app_common.hpp"

#include "anchora/common/time.hpp"
#include "anchora/evaluation/trajectory.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>

using namespace anchora;
using app::Args;

namespace {

constexpr const char* kUsage = R"(anchora_eval --estimate traj.txt --groundtruth groundtruth.txt [options]

  --se3                 align with SE(3) (metric scale) instead of Sim(3)
  --max-dt S            association window in seconds (default 0.02)
  --rpe-delta S         relative pose error time step in seconds (default 1.0)
  --min-poses N         skip segments with fewer matched poses (default 10)
  --from T --to T       only poses with timestamps in [T_from, T_to] (seconds, absolute)
  --merge-segments      evaluate all segments as one trajectory with a single alignment
                        (meaningful when segments were chained into one frame)

Each '# segment N' block of the estimate is aligned and evaluated on its own.
)";

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv, 1);
    if (args.has("help") || !args.has("estimate") || !args.has("groundtruth")) {
      std::cout << kUsage;
      return args.has("help") ? 0 : 1;
    }
    args.allowOnly({"estimate", "groundtruth", "se3", "max-dt", "rpe-delta", "min-poses", "merge-segments", "from",
                    "to", "help"});

    auto estimate = readTumTrajectory(args.get("estimate"));
    if (args.has("from") || args.has("to")) {
      const int64_t from = args.has("from") ? parseSecondsToNs(args.get("from")) : 0;
      const int64_t to = args.has("to") ? parseSecondsToNs(args.get("to")) : INT64_MAX;
      for (auto& segment : estimate) {
        segment.erase(std::remove_if(segment.begin(), segment.end(),
                                     [&](const StampedPose& p) { return p.timestamp_ns < from || p.timestamp_ns > to; }),
                      segment.end());
      }
      estimate.erase(std::remove_if(estimate.begin(), estimate.end(), [](const auto& s) { return s.empty(); }),
                     estimate.end());
    }
    if (args.has("merge-segments") && estimate.size() > 1) {
      TrajectorySegment merged;
      for (const auto& segment : estimate) merged.insert(merged.end(), segment.begin(), segment.end());
      std::sort(merged.begin(), merged.end(),
                [](const StampedPose& a, const StampedPose& b) { return a.timestamp_ns < b.timestamp_ns; });
      estimate = {merged};
    }
    const auto groundtruth_segments = readTumTrajectory(args.get("groundtruth"));
    if (groundtruth_segments.size() != 1) throw std::runtime_error("ground truth must be a single segment");
    const TrajectorySegment& groundtruth = groundtruth_segments.front();

    EvaluationOptions options;
    options.with_scale = !args.has("se3");
    options.max_dt_s = args.getDouble("max-dt", 0.02);
    options.rpe_delta_s = args.getDouble("rpe-delta", 1.0);
    const int min_poses = args.getInt("min-poses", 10);

    std::cout << std::fixed << "alignment: " << (options.with_scale ? "Sim(3)" : "SE(3)") << ", " << estimate.size()
              << " segment(s)\n\n"
              << " seg  poses  matched  duration  gt length   scale   ATE rmse  median     max   RPE trans  RPE rot\n";
    int total_matched = 0;
    double total_sq = 0.0, total_length = 0.0;
    for (size_t i = 0; i < estimate.size(); ++i) {
      const SegmentEvaluation e = evaluateSegment(estimate[i], groundtruth, options);
      std::cout << std::setw(4) << i << std::setw(7) << e.poses << std::setw(9) << e.matched;
      if (e.matched < min_poses) {
        std::cout << "   (too short, skipped)\n";
        continue;
      }
      std::cout << std::setprecision(1) << std::setw(9) << e.duration_s << "s" << std::setprecision(3)
                << std::setw(10) << e.length_m << "m" << std::setw(8) << e.alignment.scale << std::setw(10)
                << e.ate_rmse_m << "m" << std::setw(7) << e.ate_median_m << "m" << std::setw(7) << e.ate_max_m << "m"
                << std::setw(10) << e.rpe_translation_rmse_m << "m" << std::setprecision(2) << std::setw(8)
                << e.rpe_rotation_rmse_deg << "d\n";
      total_matched += e.matched;
      total_sq += e.ate_rmse_m * e.ate_rmse_m * e.matched;
      total_length += e.length_m;
    }
    if (total_matched == 0) {
      std::cout << "\nno segment could be evaluated\n";
      return 1;
    }
    const double ate = std::sqrt(total_sq / total_matched);
    std::cout << std::setprecision(4) << "\nevaluated poses   " << total_matched << "\n"
              << "ATE RMSE          " << ate << " m (pose-weighted over segments)\n"
              << "ATE / path length " << std::setprecision(2) << 100.0 * ate / std::max(total_length, 1e-9) << " %\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
