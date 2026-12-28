// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Front end that finds the features of the last frames again by their ORB descriptors instead of following
// them with optical flow (FrontendConfig::tracker). See docs/design/21_orb_tracker.md.
#pragma once

#include "anchora/frontend/feature_tracker.hpp"
#include "anchora/frontend/orb_features.hpp"

#include <vector>

namespace anchora {

// A track that is not found stays in memory for some frames, moved along with the camera's rotation, and gets its
// id back when it is found again: the map point it belongs to is then used again as well.
class OrbTracker : public CameraTracker {
 public:
  OrbTracker(const FrontendConfig& config, CameraModelPtr camera);

  TrackedFrame track(const ImageFrame& frame) override;
  void reset() override;

 private:
  struct Track {
    TrackedFeature feature;  // as it was last seen
    Descriptor descriptor{};
    int octave = 0;
    int unseen = 0;          // frames since then
    cv::Point2f expected;    // where it should be in the current frame
  };
  // For every track the keypoint that shows it, or -1.
  std::vector<int> match(const std::vector<OrbKeypoint>& keypoints, const cv::Size& size);

  FrontendConfig config_;
  std::vector<Track> tracks_;
  int64_t next_id_ = 0;
  int64_t previous_timestamp_ns_ = 0;
};

}  // namespace anchora
