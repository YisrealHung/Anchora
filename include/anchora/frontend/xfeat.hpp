// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// XFeat learned features (Potje et al., CVPR 2024; Apache-2.0 code and weights) run with
// OpenCV DNN. The network is exported to ONNX for a fixed input size (scripts/export_xfeat.py);
// the post-processing (keypoint heatmap, non-maximum suppression, descriptor sampling) follows
// the reference implementation. See docs/validation/2026-11-02_xfeat_repeatability.md.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <string>
#include <vector>

namespace anchora {

struct XFeatConfig {
  std::string model_path;
  int top_k = 1000;
  float detection_threshold = 0.05f;
  // The size the model was exported for; other images are resized to it and the keypoints
  // scaled back.
  int width = 640;
  int height = 480;
};

class XFeatExtractor {
 public:
  // Throws if the model cannot be read.
  explicit XFeatExtractor(const XFeatConfig& config);

  // Keypoints (response = detection score, strongest first) and L2-normalized 64-D
  // descriptors (CV_32F, one row each) of an 8-bit grayscale image.
  void detectAndCompute(const cv::Mat& gray, std::vector<cv::KeyPoint>* keypoints, cv::Mat* descriptors);

 private:
  XFeatConfig config_;
  cv::dnn::Net net_;
};

}  // namespace anchora
