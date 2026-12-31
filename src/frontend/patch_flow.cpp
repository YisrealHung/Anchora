// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/patch_flow.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace anchora {

namespace {

constexpr int kBorder = 21;       // around every image of the pyramid
constexpr int kScaleBits = 4;     // the interpolated values are 16 times the gray values
constexpr int kMaxColumns = 24, kMaxRows = 16;
using Patch = std::array<short, kMaxColumns * kMaxRows>;

struct Weights {  // bilinear, 14 bits
  cv::v_int16x8 upper, lower;
  Weights(float ax, float ay) {
    const int w01 = cvRound(ax * (1.0f - ay) * 16384.0f), w10 = cvRound((1.0f - ax) * ay * 16384.0f), w11 = cvRound(ax * ay * 16384.0f);
    const int w00 = 16384 - w01 - w10 - w11;
    const auto pair = [](int a, int b) {
      const auto s = static_cast<short>(a), t = static_cast<short>(b);
      return cv::v_int16x8(s, t, s, t, s, t, s, t);
    };
    upper = pair(w00, w01);
    lower = pair(w10, w11);
  }
};

// Eight interpolated pixels from p on.
inline cv::v_int16x8 interpolate(const uchar* p, size_t step, const Weights& w) {
  const auto expand = [](const uchar* q) { return cv::v_reinterpret_as_s16(cv::v_load_expand(q)); };
  cv::v_int16x8 a, b, c, d;
  cv::v_zip(expand(p), expand(p + 1), a, b);
  cv::v_zip(expand(p + step), expand(p + step + 1), c, d);
  const cv::v_int32x4 low = cv::v_add(cv::v_dotprod(a, w.upper), cv::v_dotprod(c, w.lower));
  const cv::v_int32x4 high = cv::v_add(cv::v_dotprod(b, w.upper), cv::v_dotprod(d, w.lower));
  return cv::v_rshr_pack<14 - kScaleBits>(low, high);
}

struct Corner {  // of the window in the image
  int x, y;
  float ax, ay;
  Corner(const cv::Point2f& center, const FlowPatch& patch) {
    const float left = center.x - 0.5f * static_cast<float>(patch.columns - 1);
    const float top = center.y - 0.5f * static_cast<float>((patch.rows - 1) * patch.row_step);
    x = cvFloor(left);
    y = cvFloor(top);
    ax = left - static_cast<float>(x);
    ay = top - static_cast<float>(y);
  }
  // With a pixel around it for the gradients.
  bool inside(const cv::Mat& image, const FlowPatch& patch) const {
    return x - 1 >= -kBorder && y - 1 >= -kBorder && x + patch.columns + 2 < image.cols + kBorder &&
           y + (patch.rows - 1) * patch.row_step + 3 < image.rows + kBorder;
  }
};

inline float sum(const cv::v_float32x4& v) { return cv::v_reduce_sum(v); }

// One level: moves `q` in `to` to where the window around `p` in `from` is.
bool step(const cv::Mat& from, const cv::Mat& to, const cv::Point2f& p, const FlowPatch& patch, cv::Point2f* q) {
  const Corner corner(p, patch);
  if (!corner.inside(from, patch)) return false;
  alignas(16) Patch value, dx, dy;
  const auto step_from = static_cast<std::ptrdiff_t>(from.step), step_to = static_cast<std::ptrdiff_t>(to.step);
  cv::v_float32x4 xx = cv::v_setzero_f32(), xy = xx, yy = xx, sx = xx, sy = xx;
  const Weights w(corner.ax, corner.ay);
  const cv::v_int16x8 ones = cv::v_setall_s16(1);
  for (int r = 0; r < patch.rows; ++r) {
    const uchar* row = from.data + (corner.y + r * patch.row_step) * step_from + corner.x;
    for (int c = 0; c < patch.columns; c += 8) {
      const auto at = static_cast<size_t>(r * patch.columns + c);
      const auto near = [&](std::ptrdiff_t offset) { return interpolate(row + c + offset, from.step, w); };
      const cv::v_int16x8 gx = cv::v_shr<1>(cv::v_sub(near(1), near(-1)));
      const cv::v_int16x8 gy = cv::v_shr<1>(cv::v_sub(near(step_from), near(-step_from)));
      cv::v_store_aligned(&value[at], near(0));
      cv::v_store_aligned(&dx[at], gx);
      cv::v_store_aligned(&dy[at], gy);
      xx = cv::v_add(xx, cv::v_cvt_f32(cv::v_dotprod(gx, gx)));
      xy = cv::v_add(xy, cv::v_cvt_f32(cv::v_dotprod(gx, gy)));
      yy = cv::v_add(yy, cv::v_cvt_f32(cv::v_dotprod(gy, gy)));
      sx = cv::v_add(sx, cv::v_cvt_f32(cv::v_dotprod(gx, ones)));
      sy = cv::v_add(sy, cv::v_cvt_f32(cv::v_dotprod(gy, ones)));
    }
  }
  // Without the brightness offset, which is solved for along with the shift.
  const auto count = static_cast<float>(patch.rows * patch.columns);
  const float mx = sum(sx) / count, my = sum(sy) / count;
  const float a = sum(xx) - mx * mx * count, b = sum(xy) - mx * my * count, d = sum(yy) - my * my * count;
  const float determinant = a * d - b * b;
  const float least = 0.5f * (a + d - std::sqrt((a - d) * (a - d) + 4.0f * b * b));
  if (!(least > 0.25f * count) || !(determinant > 0.0f)) return false;  // a gradient of 1/32 gray value
  cv::Point2f before(0.0f, 0.0f);
  for (int iteration = 0; iteration < patch.iterations; ++iteration) {
    const Corner now(*q, patch);
    if (!now.inside(to, patch)) return false;
    const Weights v(now.ax, now.ay);
    cv::v_float32x4 ex = cv::v_setzero_f32(), ey = ex, e = ex;
    for (int r = 0; r < patch.rows; ++r) {
      const uchar* row = to.data + (now.y + r * patch.row_step) * step_to + now.x;
      for (int c = 0; c < patch.columns; c += 8) {
        const auto at = static_cast<size_t>(r * patch.columns + c);
        const cv::v_int16x8 difference = cv::v_sub(interpolate(row + c, to.step, v), cv::v_load_aligned(&value[at]));
        ex = cv::v_add(ex, cv::v_cvt_f32(cv::v_dotprod(difference, cv::v_load_aligned(&dx[at]))));
        ey = cv::v_add(ey, cv::v_cvt_f32(cv::v_dotprod(difference, cv::v_load_aligned(&dy[at]))));
        e = cv::v_add(e, cv::v_cvt_f32(cv::v_dotprod(difference, ones)));
      }
    }
    const float offset = sum(e);
    const float bx = sum(ex) - mx * offset, by = sum(ey) - my * offset;
    cv::Point2f move((b * by - d * bx) / determinant, (b * bx - a * by) / determinant);
    if (iteration > 0 && std::abs(move.x + before.x) < 0.01f && std::abs(move.y + before.y) < 0.01f) {
      *q += 0.5f * move;  // to and fro
      break;
    }
    *q += move;
    if (move.dot(move) < patch.epsilon_px * patch.epsilon_px) break;
    before = move;
  }
  return std::isfinite(q->x) && std::isfinite(q->y);
}

}  // namespace

void patchFlow(const std::vector<cv::Mat>& from_pyramid, const std::vector<cv::Mat>& to_pyramid,
               const std::vector<cv::Point2f>& from, const FlowPatch& patch, int levels, std::vector<cv::Point2f>* to,
               std::vector<uchar>* status) {
  CV_Assert(to->size() == from.size() && patch.columns <= kMaxColumns && patch.rows <= kMaxRows);
  levels = std::min({levels, static_cast<int>(from_pyramid.size()) - 1, static_cast<int>(to_pyramid.size()) - 1});
  status->assign(from.size(), 0);
  cv::parallel_for_(cv::Range(0, static_cast<int>(from.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto k = static_cast<size_t>(i);
      cv::Point2f q = (*to)[k] * (1.0f / static_cast<float>(1 << levels));
      bool ok = false;
      for (int level = levels; level >= 0; --level) {
        const auto l = static_cast<size_t>(level);
        const cv::Point2f start = q;
        ok = step(from_pyramid[l], to_pyramid[l], from[k] * (1.0f / static_cast<float>(1 << level)), patch, &q);
        if (!ok) q = start;  // the next level may do better
        if (level > 0) q *= 2.0f;
      }
      if (ok) (*to)[k] = q;
      (*status)[k] = ok ? 1 : 0;
    }
  });
}

}  // namespace anchora
