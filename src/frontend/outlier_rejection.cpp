// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/outlier_rejection.hpp"

#include <opencv2/calib3d.hpp>

namespace anchora {

bool epipolarInliers(const std::vector<cv::Point2f>& previous, const std::vector<cv::Point2f>& current,
                     EpipolarModel model, double threshold, double confidence, std::vector<uchar>* inliers,
                     int max_iterations) {
  CV_Assert(previous.size() == current.size());
  inliers->assign(previous.size(), 1);
  if (previous.size() < 8) return false;

  cv::Mat mask;
  cv::Mat estimate;
  if (model == EpipolarModel::Essential) {
    // Five-point RANSAC; with normalized points focal = 1 and principal point = 0.
    estimate = cv::findEssentialMat(previous, current, 1.0, cv::Point2d(0, 0), cv::RANSAC, confidence, threshold,
                                    max_iterations, mask);
  } else {
    estimate = cv::findFundamentalMat(previous, current, cv::FM_RANSAC, threshold, confidence, max_iterations, mask);
  }
  if (estimate.empty() || mask.empty()) return false;

  mask = mask.reshape(1, 1);
  for (size_t i = 0; i < previous.size(); ++i) (*inliers)[i] = mask.at<uchar>(0, static_cast<int>(i)) ? 1 : 0;
  return true;
}

}  // namespace anchora
