// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/xfeat.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace anchora {

namespace {

// Cubic convolution weights with A = -0.75, as torch's bicubic grid_sample.
void cubicWeights(double t, double w[4]) {
  constexpr double A = -0.75;
  auto near = [&](double x) { return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0; };
  auto far = [&](double x) { return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A; };
  w[0] = far(t + 1.0);
  w[1] = near(t);
  w[2] = near(1.0 - t);
  w[3] = far(2.0 - t);
}

// A (channels x h x w) float tensor.
struct Planes {
  int channels = 0, h = 0, w = 0;
  const float* data = nullptr;
  float at(int c, int y, int x) const {
    if (x < 0 || y < 0 || x >= w || y >= h) return 0.0f;  // zero padding
    return data[(static_cast<size_t>(c) * h + y) * w + x];
  }
};

// The pixel coordinate x of an image `size` wide, in a map `cells` wide, as grid_sample
// (align_corners = false) after the reference's normalization 2 * x / (size - 1) - 1.
double mapCoordinate(double x, int size, int cells) { return x / (size - 1) * cells - 0.5; }

float bilinear(const Planes& p, int c, double u, double v) {
  const int x0 = static_cast<int>(std::floor(u)), y0 = static_cast<int>(std::floor(v));
  const double fx = u - x0, fy = v - y0;
  return static_cast<float>((1 - fy) * ((1 - fx) * p.at(c, y0, x0) + fx * p.at(c, y0, x0 + 1)) +
                            fy * ((1 - fx) * p.at(c, y0 + 1, x0) + fx * p.at(c, y0 + 1, x0 + 1)));
}

void bicubicAll(const Planes& p, double u, double v, float* out) {
  const int x0 = static_cast<int>(std::floor(u)), y0 = static_cast<int>(std::floor(v));
  double wx[4], wy[4];
  cubicWeights(u - x0, wx);
  cubicWeights(v - y0, wy);
  for (int c = 0; c < p.channels; ++c) {
    double sum = 0.0;
    for (int j = 0; j < 4; ++j) {
      double row = 0.0;
      for (int i = 0; i < 4; ++i) row += wx[i] * p.at(c, y0 - 1 + j, x0 - 1 + i);
      sum += wy[j] * row;
    }
    out[c] = static_cast<float>(sum);
  }
}

}  // namespace

XFeatExtractor::XFeatExtractor(const XFeatConfig& config) : config_(config) {
  net_ = cv::dnn::readNetFromONNX(config.model_path);
  if (net_.empty()) throw std::runtime_error("cannot read the XFeat model " + config.model_path);
  net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
  net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

void XFeatExtractor::detectAndCompute(const cv::Mat& gray, std::vector<cv::KeyPoint>* keypoints,
                                      cv::Mat* descriptors) {
  keypoints->clear();
  *descriptors = cv::Mat();
  if (gray.empty() || gray.type() != CV_8UC1) throw std::runtime_error("XFeat needs an 8-bit grayscale image");
  const int W = config_.width, H = config_.height;
  cv::Mat input;
  if (gray.cols != W || gray.rows != H) {
    cv::resize(gray, input, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
  } else {
    input = gray;
  }
  net_.setInput(cv::dnn::blobFromImage(input, 1.0, cv::Size(W, H), cv::Scalar(), false, false, CV_32F));
  std::vector<cv::Mat> out;
  net_.forward(out, std::vector<std::string>{"feats", "keypoints", "heatmap"});
  const cv::Mat& feats = out[0];     // 1 x 64 x H/8 x W/8
  const cv::Mat& logits = out[1];    // 1 x 65 x H/8 x W/8
  const cv::Mat& heatmap = out[2];   // 1 x 1 x H/8 x W/8
  const int h8 = H / 8, w8 = W / 8, plane = h8 * w8;
  if (feats.total() != static_cast<size_t>(64 * plane) || logits.total() != static_cast<size_t>(65 * plane) ||
      heatmap.total() != static_cast<size_t>(plane)) {
    throw std::runtime_error("the XFeat model does not match the configured input size");
  }

  // Keypoint heatmap at full resolution: softmax over the 65 channels, the 64 pixels of each
  // 8x8 cell (the 65th is "no keypoint") laid out in raster order.
  const float* L = logits.ptr<float>();
  cv::Mat keypoint_map(H, W, CV_32F);
  for (int y = 0; y < h8; ++y) {
    for (int x = 0; x < w8; ++x) {
      float peak = -1e30f;
      for (int c = 0; c < 65; ++c) peak = std::max(peak, L[c * plane + y * w8 + x]);
      double sum = 0.0;
      float e[65];
      for (int c = 0; c < 65; ++c) {
        e[c] = std::exp(L[c * plane + y * w8 + x] - peak);
        sum += e[c];
      }
      for (int c = 0; c < 64; ++c) {
        keypoint_map.at<float>(y * 8 + c / 8, x * 8 + c % 8) = static_cast<float>(e[c] / sum);
      }
    }
  }

  // Non-maximum suppression (5x5), then the score: heatmap value times reliability.
  cv::Mat local_max;
  cv::dilate(keypoint_map, local_max, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  const Planes reliability{1, h8, w8, heatmap.ptr<float>()};
  struct Candidate {
    int x, y;
    float score;
  };
  std::vector<Candidate> found;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float k = keypoint_map.at<float>(y, x);
      if (k <= config_.detection_threshold || k != local_max.at<float>(y, x)) continue;
      const float score = k * bilinear(reliability, 0, mapCoordinate(x, W, w8), mapCoordinate(y, H, h8));
      if (score > 0.0f) found.push_back({x, y, score});
    }
  }
  const size_t keep = std::min(found.size(), static_cast<size_t>(std::max(config_.top_k, 0)));
  std::partial_sort(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(keep), found.end(),
                    [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  found.resize(keep);

  // Descriptors: L2-normalize the map over channels, sample it (bicubic) at the keypoints,
  // normalize again.
  cv::Mat unit(64, plane, CV_32F);
  const float* F = feats.ptr<float>();
  for (int i = 0; i < plane; ++i) {
    double norm = 0.0;
    for (int c = 0; c < 64; ++c) norm += static_cast<double>(F[c * plane + i]) * F[c * plane + i];
    const float inv = static_cast<float>(1.0 / std::max(std::sqrt(norm), 1e-12));
    for (int c = 0; c < 64; ++c) unit.at<float>(c, i) = F[c * plane + i] * inv;
  }
  const Planes map{64, h8, w8, unit.ptr<float>()};
  descriptors->create(static_cast<int>(found.size()), 64, CV_32F);
  const double sx = static_cast<double>(gray.cols) / W, sy = static_cast<double>(gray.rows) / H;
  for (size_t i = 0; i < found.size(); ++i) {
    float* row = descriptors->ptr<float>(static_cast<int>(i));
    bicubicAll(map, mapCoordinate(found[i].x, W, w8), mapCoordinate(found[i].y, H, h8), row);
    double norm = 0.0;
    for (int c = 0; c < 64; ++c) norm += static_cast<double>(row[c]) * row[c];
    const float inv = static_cast<float>(1.0 / std::max(std::sqrt(norm), 1e-12));
    for (int c = 0; c < 64; ++c) row[c] *= inv;
    keypoints->emplace_back(static_cast<float>(found[i].x * sx), static_cast<float>(found[i].y * sy), 8.0f, -1.0f,
                            found[i].score);
  }
}

}  // namespace anchora
