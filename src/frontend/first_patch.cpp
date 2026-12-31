// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/first_patch.hpp"

#include <Eigen/LU>
#include <opencv2/core/hal/intrin.hpp>

#include <algorithm>
#include <cmath>

namespace anchora {

namespace {

constexpr int kInner = 4;  // the last step uses 9 x 9 pixels: the background pulls at a larger window
constexpr int kIterations = 6;
constexpr int kMaxMisses = 3;

float sample(const cv::Mat& gray, float x, float y) {
  const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
  const float ax = x - static_cast<float>(x0), ay = y - static_cast<float>(y0);
  const uchar* a = gray.ptr<uchar>(y0) + x0;
  const uchar* b = gray.ptr<uchar>(y0 + 1) + x0;
  return (1 - ay) * ((1 - ax) * a[0] + ax * a[1]) + ay * ((1 - ax) * b[0] + ax * b[1]);
}

// Four pixels from (x, y) on, each (dx, dy) further.
cv::v_float32x4 sample4(const cv::Mat& gray, const cv::v_float32x4& x, const cv::v_float32x4& y) {
  const cv::v_int32x4 x0 = cv::v_trunc(x), y0 = cv::v_trunc(y);
  alignas(16) int xi[4], yi[4];
  cv::v_store_aligned(xi, x0);
  cv::v_store_aligned(yi, y0);
  alignas(16) float a[4], b[4], c[4], d[4];
  for (int i = 0; i < 4; ++i) {
    const uchar* p = gray.ptr<uchar>(yi[i]) + xi[i];
    a[i] = p[0];
    b[i] = p[1];
    c[i] = p[gray.step];
    d[i] = p[gray.step + 1];
  }
  const cv::v_float32x4 ax = cv::v_sub(x, cv::v_cvt_f32(x0)), ay = cv::v_sub(y, cv::v_cvt_f32(y0));
  const cv::v_float32x4 top = cv::v_muladd(ax, cv::v_sub(cv::v_load_aligned(b), cv::v_load_aligned(a)), cv::v_load_aligned(a));
  const cv::v_float32x4 low = cv::v_muladd(ax, cv::v_sub(cv::v_load_aligned(d), cv::v_load_aligned(c)), cv::v_load_aligned(c));
  return cv::v_muladd(ay, cv::v_sub(low, top), top);
}

bool fits(const cv::Mat& gray, float x, float y, float reach) {
  return x - reach >= 0.0f && y - reach >= 0.0f && x + reach < static_cast<float>(gray.cols - 1) &&
         y + reach < static_cast<float>(gray.rows - 1);
}

}  // namespace

bool FirstPatch::start(const cv::Mat& gray, const cv::Point2f& at, int half) {
  half_ = 0;
  if (!fits(gray, at.x, at.y, static_cast<float>(half + 1))) return false;
  const int side = 2 * half + 1, wide = side + 2;
  std::vector<float> around(static_cast<size_t>(wide * wide));
  for (int y = 0; y < wide; ++y) {
    for (int x = 0; x < wide; ++x) {
      around[static_cast<size_t>(y * wide + x)] =
          sample(gray, at.x + static_cast<float>(x - half - 1), at.y + static_cast<float>(y - half - 1));
    }
  }
  stride_ = (side + 3) / 4 * 4;  // the rest of each row stays zero
  const auto count = static_cast<size_t>(side * stride_);
  values_.assign(count, 0.0f);
  inside_.assign(count, 0.0f);
  dx_.assign(count, 0.0f);
  dy_.assign(count, 0.0f);
  Eigen::Matrix<double, 8, 8> H = Eigen::Matrix<double, 8, 8>::Zero();
  Eigen::Matrix4d inner = Eigen::Matrix4d::Zero();
  for (int y = -half; y <= half; ++y) {
    auto k = static_cast<size_t>((y + half) * stride_);
    for (int x = -half; x <= half; ++x, ++k) {
      const float* p = &around[static_cast<size_t>((y + half + 1) * wide + x + half + 1)];
      values_[k] = p[0];
      inside_[k] = 1.0f;
      dx_[k] = 0.5f * (p[1] - p[-1]);
      dy_[k] = 0.5f * (p[wide] - p[-wide]);
      Eigen::Matrix<double, 8, 1> J;
      J << dx_[k] * x, dx_[k] * y, dy_[k] * x, dy_[k] * y, dx_[k], dy_[k], p[0], 1.0;
      H.noalias() += J * J.transpose();
      if (std::abs(x) <= kInner && std::abs(y) <= kInner) inner.noalias() += J.tail<4>() * J.tail<4>().transpose();
    }
  }
  const Eigen::FullPivLU<Eigen::Matrix<double, 8, 8>> lu(H);
  const Eigen::FullPivLU<Eigen::Matrix4d> inner_lu(inner);
  if (!lu.isInvertible() || !inner_lu.isInvertible()) return false;
  constexpr int kRow = (2 * kInner + 4) / 4 * 4;
  inner_sum_ = inner_squares_ = 0.0f;
  for (auto& values : inner_) values.fill(0.0f);
  for (int y = 0; y <= 2 * kInner; ++y) {
    for (int x = 0; x <= 2 * kInner; ++x) {
      const auto from = static_cast<size_t>((y - kInner + half) * stride_ + x - kInner + half);
      const auto to = static_cast<size_t>(y * kRow + x);
      inner_[0][to] = dx_[from];
      inner_[1][to] = dy_[from];
      inner_[2][to] = values_[from];
      inner_[3][to] = 1.0f;
      inner_sum_ += values_[from];
      inner_squares_ += values_[from] * values_[from];
    }
  }
  affine_inverse_ = lu.inverse().cast<float>();
  shift_inverse_ = inner_lu.inverse().cast<float>();
  warp_.setIdentity();
  misses_ = 0;
  half_ = half;
  return true;
}

bool FirstPatch::refine(const cv::Mat& gray, double max_shift_px, double min_correlation, cv::Point2f* at) {
  if (!valid()) return false;
  // Mostly the distortion found before still does.
  constexpr float kAlike = 0.97f;
  const Eigen::Vector2f start(at->x, at->y);
  Eigen::Vector2f position = start;
  Eigen::Matrix2f warp = warp_;
  float correlation = 0.0f;
  bool ok = shift(gray, warp, &position, &correlation);
  if (!ok || correlation < kAlike || (position - start).norm() > max_shift_px) {
    position = start;
    ok = distort(gray, max_shift_px + 1.0, &warp, &position) && shift(gray, warp, &position, &correlation);
  }
  if (!ok || correlation < min_correlation || (position - start).norm() > max_shift_px) {
    if (++misses_ >= kMaxMisses) half_ = 0;
    return false;
  }
  warp_ = warp;
  misses_ = 0;
  *at = {position.x(), position.y()};
  return true;
}

bool FirstPatch::inside(const cv::Mat& gray, const Eigen::Matrix2f& warp, const Eigen::Vector2f& position, int half) const {
  const float reach =
      static_cast<float>(half + 3) * std::max(warp.row(0).cwiseAbs().sum(), warp.row(1).cwiseAbs().sum()) + 1.0f;
  return position.allFinite() && warp.allFinite() && fits(gray, position.x(), position.y(), reach);
}

// The image is explained as gain * patch + offset, seen through a distortion (inverse compositional).
bool FirstPatch::distort(const cv::Mat& gray, double max_shift_px, Eigen::Matrix2f* warp, Eigen::Vector2f* position) const {
  const Eigen::Vector2f start = *position;
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    if (!inside(gray, *warp, *position, half_)) return false;
    const Eigen::Matrix2f& w = *warp;
    const cv::v_float32x4 zero = cv::v_setzero_f32(), four = cv::v_setall_f32(4.0f);
    cv::v_float32x4 xx = zero, xy = zero, yx = zero, yy = zero, gx = zero, gy = zero, tv = zero, vs = zero;
    for (int y = -half_; y <= half_; ++y) {
      const auto fy = static_cast<float>(y);
      const cv::v_float32x4 row = cv::v_setall_f32(fy);
      const cv::v_float32x4 bx = cv::v_setall_f32(position->x() + w(0, 1) * fy), by = cv::v_setall_f32(position->y() + w(1, 1) * fy);
      const auto h = static_cast<float>(half_);
      cv::v_float32x4 fx(-h, 1.0f - h, 2.0f - h, 3.0f - h);
      const auto first = static_cast<size_t>((y + half_) * stride_);
      for (size_t k = first; k < first + static_cast<size_t>(stride_); k += 4, fx = cv::v_add(fx, four)) {
        const cv::v_float32x4 v = sample4(gray, cv::v_muladd(cv::v_setall_f32(w(0, 0)), fx, bx), cv::v_muladd(cv::v_setall_f32(w(1, 0)), fx, by));
        const cv::v_float32x4 dx = cv::v_mul(cv::v_load(&dx_[k]), v), dy = cv::v_mul(cv::v_load(&dy_[k]), v);
        xx = cv::v_muladd(dx, fx, xx);
        xy = cv::v_muladd(dx, row, xy);
        yx = cv::v_muladd(dy, fx, yx);
        yy = cv::v_muladd(dy, row, yy);
        gx = cv::v_add(gx, dx);
        gy = cv::v_add(gy, dy);
        tv = cv::v_muladd(cv::v_load(&values_[k]), v, tv);
        vs = cv::v_muladd(cv::v_load(&inside_[k]), v, vs);
      }
    }
    Eigen::Matrix<float, 8, 1> b;
    b << cv::v_reduce_sum(xx), cv::v_reduce_sum(xy), cv::v_reduce_sum(yx), cv::v_reduce_sum(yy), cv::v_reduce_sum(gx),
        cv::v_reduce_sum(gy), cv::v_reduce_sum(tv), cv::v_reduce_sum(vs);
    const Eigen::Matrix<float, 8, 1> d = affine_inverse_ * b;
    if (!(d[6] > 0.2f)) return false;
    Eigen::Matrix2f D;
    D << 1.0f + d[0] / d[6], d[1] / d[6], d[2] / d[6], 1.0f + d[3] / d[6];
    if (!(std::abs(D.determinant()) > 0.2f)) return false;
    // The patch, moved by (D, step), is what is seen now: go the other way.
    const Eigen::Vector2f step = d.segment<2>(4) / d[6];
    *warp = *warp * D.inverse();
    *position -= *warp * step;
    if ((*position - start).norm() > max_shift_px) return false;
    if (step.norm() < 0.02f) break;
  }
  return true;
}

// The same for the inner pixels, with the distortion as it is.
bool FirstPatch::shift(const cv::Mat& gray, const Eigen::Matrix2f& w, Eigen::Vector2f* position, float* correlation) const {
  constexpr float n = (2 * kInner + 1) * (2 * kInner + 1);
  constexpr int kRow = (2 * kInner + 4) / 4 * 4;  // with zeros at the end
  const cv::v_float32x4 zero = cv::v_setzero_f32(), four = cv::v_setall_f32(4.0f);
  for (int iteration = 0;; ++iteration) {
    if (!inside(gray, w, *position, kInner)) return false;
    cv::v_float32x4 gx = zero, gy = zero, tv = zero, vs = zero, sq = zero;
    for (int y = 0; y <= 2 * kInner; ++y) {
      const auto fy = static_cast<float>(y - kInner);
      const cv::v_float32x4 bx = cv::v_setall_f32(position->x() + w(0, 1) * fy), by = cv::v_setall_f32(position->y() + w(1, 1) * fy);
      constexpr auto first = static_cast<float>(-kInner);
      cv::v_float32x4 fx(first, first + 1.0f, first + 2.0f, first + 3.0f);
      for (int k = y * kRow; k < (y + 1) * kRow; k += 4, fx = cv::v_add(fx, four)) {
        const cv::v_float32x4 v = cv::v_mul(cv::v_load(&inner_[3][k]), sample4(gray, cv::v_muladd(cv::v_setall_f32(w(0, 0)), fx, bx),
                                                                              cv::v_muladd(cv::v_setall_f32(w(1, 0)), fx, by)));
        gx = cv::v_muladd(cv::v_load(&inner_[0][k]), v, gx);
        gy = cv::v_muladd(cv::v_load(&inner_[1][k]), v, gy);
        tv = cv::v_muladd(cv::v_load(&inner_[2][k]), v, tv);
        vs = cv::v_add(vs, v);
        sq = cv::v_muladd(v, v, sq);
      }
    }
    const Eigen::Vector4f b(cv::v_reduce_sum(gx), cv::v_reduce_sum(gy), cv::v_reduce_sum(tv), cv::v_reduce_sum(vs));
    const float vv = cv::v_reduce_sum(sq), tt = inner_squares_, t = inner_sum_;
    const float scale = (vv - b[3] * b[3] / n) * (tt - t * t / n);
    *correlation = scale > 0.0f ? (b[2] - b[3] * t / n) / std::sqrt(scale) : 0.0f;
    const Eigen::Vector4f d = shift_inverse_ * b;
    if (!(d[2] > 0.2f)) return false;
    const Eigen::Vector2f step = w * d.head<2>() / d[2];
    if (iteration == 3 || step.norm() < 0.01f) return true;
    *position -= step;
  }
}

}  // namespace anchora
