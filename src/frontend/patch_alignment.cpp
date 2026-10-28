// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/frontend/patch_alignment.hpp"

#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>

#include <cmath>

namespace myvo {

namespace {

constexpr int kTemplate = 8;                // aligned patch, kTemplate x kTemplate
constexpr int kBordered = kTemplate + 2;    // plus one pixel on each side for the gradient
constexpr double kHalf = 0.5 * (kBordered - 1);
constexpr int kMaxIterations = 15;

double sample(const uint8_t* data, int size, double x, double y) {
  const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
  const double ax = x - x0, ay = y - y0;
  const uint8_t* p = data + y0 * size + x0;
  return (1 - ay) * ((1 - ax) * p[0] + ax * p[1]) + ay * ((1 - ax) * p[size] + ax * p[size + 1]);
}

double sample(const cv::Mat& image, double x, double y) {
  const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
  const double ax = x - x0, ay = y - y0;
  const uint8_t* p = image.ptr<uint8_t>(y0) + x0;
  const size_t step = image.step;
  return (1 - ay) * ((1 - ax) * p[0] + ax * p[1]) + ay * ((1 - ax) * p[step] + ax * p[step + 1]);
}

// Template of kBordered x kBordered samples of a stored patch level, warped by ref_from_cur.
bool warpTemplate(const uint8_t* data, int size, const Eigen::Matrix2d& ref_from_cur, double* out) {
  const double center = 0.5 * (size - 1);
  for (int r = 0; r < kBordered; ++r) {
    for (int c = 0; c < kBordered; ++c) {
      const Eigen::Vector2d ref = ref_from_cur * Eigen::Vector2d(c - kHalf, r - kHalf);
      const double x = center + ref.x(), y = center + ref.y();
      if (x < 0.0 || y < 0.0 || x >= size - 1 || y >= size - 1) return false;
      out[r * kBordered + c] = sample(data, size, x, y);
    }
  }
  return true;
}

bool inside(const cv::Mat& image, const Eigen::Vector2d& p) {
  const double margin = kHalf + 1.0;
  return p.x() >= margin && p.y() >= margin && p.x() < image.cols - 1 - margin && p.y() < image.rows - 1 - margin;
}

// Inverse compositional alignment of the template in `image` from `p` (in place).
bool align(const cv::Mat& image, const double* tmpl, Eigen::Vector2d* p) {
  // Gradient of the template's inner kTemplate x kTemplate samples, and the Hessian of
  // r = T(o) + b - I(p + o) over [shift x, shift y, brightness].
  Eigen::Matrix<double, kTemplate * kTemplate, 3> J;
  Eigen::Matrix<double, kTemplate * kTemplate, 1> T;
  for (int r = 0; r < kTemplate; ++r) {
    for (int c = 0; c < kTemplate; ++c) {
      const int i = (r + 1) * kBordered + (c + 1);
      const int k = r * kTemplate + c;
      J(k, 0) = 0.5 * (tmpl[i + 1] - tmpl[i - 1]);
      J(k, 1) = 0.5 * (tmpl[i + kBordered] - tmpl[i - kBordered]);
      J(k, 2) = 1.0;
      T(k) = tmpl[i];
    }
  }
  const Eigen::Matrix3d H = J.transpose() * J;
  // A patch without texture in some direction cannot be located (the 2x2 determinant is
  // written out: Eigen 5.0.1's 2x2 determinant() overflowed the stack with MSVC elsewhere).
  const double det = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
  if (det < 1e-6 * std::pow(H(0, 0) + H(1, 1) + 1.0, 2)) return false;
  const Eigen::Matrix3d H_inv = H.inverse();

  double brightness = 0.0;
  for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
    if (!inside(image, *p)) return false;
    Eigen::Vector3d g = Eigen::Vector3d::Zero();
    for (int r = 0; r < kTemplate; ++r) {
      for (int c = 0; c < kTemplate; ++c) {
        const int k = r * kTemplate + c;
        const double residual =
            T(k) + brightness - sample(image, p->x() + c - (kTemplate - 1) * 0.5, p->y() + r - (kTemplate - 1) * 0.5);
        g += J.row(k).transpose() * residual;
      }
    }
    const Eigen::Vector3d delta = -H_inv * g;
    // The template moved by delta.xy, so the image position moves the other way.
    *p -= delta.head<2>();
    brightness += delta.z();
    if (delta.head<2>().norm() < 0.01) return inside(image, *p);
  }
  return false;
}

}  // namespace

cv::Mat halfResolution(const cv::Mat& gray) {
  cv::Mat half;
  cv::pyrDown(gray, half);
  return half;
}

bool extractPatch(const cv::Mat& gray, const cv::Mat& half, const cv::Point2f& pixel, ReferencePatch* patch) {
  const auto fits = [](const cv::Mat& image, const cv::Point2f& center, int size) {
    const float r = 0.5f * size + 1.0f;
    return center.x >= r && center.y >= r && center.x < image.cols - r && center.y < image.rows - r;
  };
  const cv::Point2f center1 = pixel * 0.5f;
  if (gray.empty() || half.empty() || !fits(gray, pixel, ReferencePatch::kSize0) ||
      !fits(half, center1, ReferencePatch::kSize1)) {
    return false;
  }
  cv::Mat level0(ReferencePatch::kSize0, ReferencePatch::kSize0, CV_8U, patch->level0.data());
  cv::Mat level1(ReferencePatch::kSize1, ReferencePatch::kSize1, CV_8U, patch->level1.data());
  cv::getRectSubPix(gray, level0.size(), pixel, level0);
  cv::getRectSubPix(half, level1.size(), center1, level1);
  return true;
}

PatchAlignment alignPatch(const cv::Mat& gray, const cv::Mat& half, const ReferencePatch& patch,
                          const Eigen::Matrix2d& ref_from_cur, const cv::Point2f& start) {
  PatchAlignment result;
  double tmpl[kBordered * kBordered];
  Eigen::Vector2d p(start.x, start.y);

  // Level 1 widens the convergence range; when the warped patch does not fit there (a large
  // scale change), level 0 starts from the prediction. The offset map is the same on both
  // levels: both images are halved.
  if (warpTemplate(patch.level1.data(), ReferencePatch::kSize1, ref_from_cur, tmpl)) {
    Eigen::Vector2d p1 = 0.5 * p;
    if (align(half, tmpl, &p1)) p = 2.0 * p1;
  }
  if (!warpTemplate(patch.level0.data(), ReferencePatch::kSize0, ref_from_cur, tmpl) || !align(gray, tmpl, &p)) {
    return result;
  }
  result.converged = true;
  result.position = cv::Point2f(static_cast<float>(p.x()), static_cast<float>(p.y()));

  // Similarity over a wider window than the one aligned, insensitive to brightness and
  // contrast: an 8x8 patch of a smooth image holds few independent samples, so unrelated
  // patches correlate well by chance far more often than 15x15 ones.
  constexpr int kCheck = 15;
  constexpr double kCheckHalf = 0.5 * (kCheck - 1);
  const double center0 = 0.5 * (ReferencePatch::kSize0 - 1);
  double st = 0, si = 0, stt = 0, sii = 0, sti = 0;
  constexpr int n = kCheck * kCheck;
  for (int r = 0; r < kCheck; ++r) {
    for (int c = 0; c < kCheck; ++c) {
      const Eigen::Vector2d o(c - kCheckHalf, r - kCheckHalf);
      const Eigen::Vector2d ref = ref_from_cur * o;
      const double x = center0 + ref.x(), y = center0 + ref.y();
      if (x < 0.0 || y < 0.0 || x >= ReferencePatch::kSize0 - 1 || y >= ReferencePatch::kSize0 - 1) return result;
      const double px = p.x() + o.x(), py = p.y() + o.y();
      if (px < 0.0 || py < 0.0 || px >= gray.cols - 1 || py >= gray.rows - 1) return result;
      const double t = sample(patch.level0.data(), ReferencePatch::kSize0, x, y);
      const double i = sample(gray, px, py);
      st += t;
      si += i;
      stt += t * t;
      sii += i * i;
      sti += t * i;
    }
  }
  const double cov = sti - st * si / n, vt = stt - st * st / n, vi = sii - si * si / n;
  result.zncc = vt > 1e-9 && vi > 1e-9 ? cov / std::sqrt(vt * vi) : 0.0;
  return result;
}

}  // namespace myvo
