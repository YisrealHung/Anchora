// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Can a feature type find the same points again after N seconds? For frame pairs of a TUM
// RGB-D sequence whose views overlap, features are matched by descriptor alone (no pose
// prior, as a relocalization would) and the relative pose is solved by PnP RANSAC from the
// first frame's depths. Reports, per time gap, the matches, the PnP inliers and how often
// the pose agrees with the ground truth.
#include "app_sources.hpp"

#include "anchora/depth/depth_image.hpp"
#include "anchora/evaluation/trajectory.hpp"
#include "anchora/frontend/frontend_config.hpp"
#include "anchora/frontend/grid_detector.hpp"
#include "anchora/frontend/xfeat.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <map>
#include <sstream>

using anchora::app::Args;

namespace anchora {
namespace {

constexpr const char* kUsage = R"(anchora_features --tum DIR --rig rig.yaml --groundtruth groundtruth.txt [options]

  --step S          seconds between the frames that are compared (default 0.5)
  --min-overlap F   share of the first frame's features that project into the second (default 0.5)
  --methods LIST    comma separated: grid (Anchora's grid corners + single-scale ORB descriptor),
                    orb (ORB detector, 1000 features, 8 levels), orbN (N features),
                    xfeat (XFeat, 1000 features; needs --xfeat-model), xfeatN (default grid,orb)
  --xfeat-model F   xfeat.onnx exported by scripts/export_xfeat.py (640x480 input)
  --xfeat-dump IMAGE --out FILE   write XFeat's keypoints of one image (x, y, score, 64 descriptor values
                    per line) to FILE and exit; for checking the post-processing against the reference
                    implementation

Frame pairs are grouped by time gap. For each: descriptor matches (mutual nearest, ratio 0.8,
distance <= 64; XFeat: L2 distance of unit descriptors <= 0.6, i.e. cosine >= 0.82 as in the reference),
PnP RANSAC inliers (3 px) from the first frame's depths, and success: at least
15 inliers and a relative pose within 3 deg and 10 cm of the ground truth.
)";

struct Features {
  std::vector<Eigen::Vector3d> bearing;  // unit z (normalized), per keypoint
  std::vector<double> depth;             // m, 0 = none
  cv::Mat descriptors;                   // CV_8U, 32 bytes per row (ORB), or CV_32F, 64 per row (XFeat)
  double ms = 0.0;
};

struct Frame {
  int64_t timestamp_ns = 0;
  StampedPose truth;  // world_from_cam
  std::map<std::string, Features> features;
};

// Intensity-centroid orientation (degrees) of the radius-15 disc around (x, y).
float centroidAngle(const cv::Mat& gray, int x, int y) {
  double m01 = 0.0, m10 = 0.0;
  for (int dy = -15; dy <= 15; ++dy) {
    const uint8_t* row = gray.ptr<uint8_t>(y + dy);
    const int half = static_cast<int>(std::sqrt(225.0 - dy * dy));
    for (int dx = -half; dx <= half; ++dx) {
      m10 += dx * row[x + dx];
      m01 += dy * row[x + dx];
    }
  }
  return static_cast<float>(std::atan2(m01, m10) * 180.0 / CV_PI);
}

std::vector<cv::KeyPoint> gridKeypoints(const cv::Mat& gray) {
  GridDetectorState state;
  std::vector<cv::KeyPoint> keypoints;
  for (const cv::Point2f& p : detectGridFeatures(gray, {}, FrontendConfig{}, &state)) {
    const int x = cvRound(p.x), y = cvRound(p.y);
    if (x <= 15 || y <= 15 || x >= gray.cols - 16 || y >= gray.rows - 16) continue;
    keypoints.emplace_back(p, 31.0f, centroidAngle(gray, x, y));
  }
  return keypoints;
}

Features describe(const std::string& method, const cv::Mat& gray, const cv::Mat& depth_m, const CameraModel& camera,
                  const std::string& xfeat_model) {
  const auto start = std::chrono::steady_clock::now();
  std::vector<cv::KeyPoint> keypoints;
  Features f;
  if (method == "grid") {
    keypoints = gridKeypoints(gray);
    cv::ORB::create(500, 1.2f, 1, 16, 0, 2, cv::ORB::HARRIS_SCORE, 31)->compute(gray, keypoints, f.descriptors);
  } else if (method.rfind("orb", 0) == 0) {
    // "orb" = 1000 features, "orbN" = N features.
    const int count = method.size() > 3 ? std::stoi(method.substr(3)) : 1000;
    cv::ORB::create(count, 1.2f, 8)->detectAndCompute(gray, cv::noArray(), keypoints, f.descriptors);
  } else if (method.rfind("xfeat", 0) == 0) {
    // "xfeat" = 1000 features, "xfeatN" = N features.
    if (xfeat_model.empty()) throw std::runtime_error("xfeat needs --xfeat-model");
    XFeatConfig config;
    config.model_path = xfeat_model;
    config.top_k = method.size() > 5 ? std::stoi(method.substr(5)) : 1000;
    static std::map<int, std::unique_ptr<XFeatExtractor>> extractors;  // one network per feature count
    auto& extractor = extractors[config.top_k];
    if (!extractor) extractor = std::make_unique<XFeatExtractor>(config);
    extractor->detectAndCompute(gray, &keypoints, &f.descriptors);
  } else {
    throw std::runtime_error("unknown method " + method);
  }
  f.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  for (const cv::KeyPoint& k : keypoints) {
    Eigen::Vector3d b;
    if (!camera.unproject(Eigen::Vector2d(k.pt.x, k.pt.y), &b) || b.z() <= 1e-9) b = Eigen::Vector3d(0, 0, 1);
    f.bearing.push_back(b / b.z());
    const int x = cvRound(k.pt.x), y = cvRound(k.pt.y);
    const float d = (x >= 0 && y >= 0 && x < depth_m.cols && y < depth_m.rows) ? depth_m.at<float>(y, x) : 0.0f;
    f.depth.push_back(std::isfinite(d) && d > 0.3f && d < 4.0f ? d : 0.0);
  }
  return f;
}

// Ground-truth pose nearest in time (within 20 ms).
bool truthAt(const TrajectorySegment& gt, int64_t t, StampedPose* pose) {
  const auto it = std::lower_bound(gt.begin(), gt.end(), t,
                                   [](const StampedPose& p, int64_t v) { return p.timestamp_ns < v; });
  const StampedPose* best = nullptr;
  if (it != gt.end()) best = &*it;
  if (it != gt.begin() && (!best || std::llabs(std::prev(it)->timestamp_ns - t) < std::llabs(best->timestamp_ns - t))) {
    best = &*std::prev(it);
  }
  if (!best || std::llabs(best->timestamp_ns - t) > 20'000'000) return false;
  *pose = *best;
  return true;
}

struct Bucket {
  int pairs = 0, successes = 0;
  double matches = 0.0, inliers = 0.0;
};

}  // namespace
}  // namespace anchora

int main(int argc, char** argv) {
  using namespace anchora;
  try {
    const Args args(argc, argv, 1);
    if (args.has("xfeat-dump")) {
      if (!args.has("xfeat-model") || !args.has("out")) throw std::runtime_error("--xfeat-dump needs --xfeat-model and --out");
      cv::Mat gray = cv::imread(args.get("xfeat-dump"), cv::IMREAD_GRAYSCALE);
      if (gray.empty()) throw std::runtime_error("cannot read " + args.get("xfeat-dump"));
      XFeatConfig config;
      config.model_path = args.get("xfeat-model");
      std::vector<cv::KeyPoint> keypoints;
      cv::Mat descriptors;
      XFeatExtractor(config).detectAndCompute(gray, &keypoints, &descriptors);
      std::ofstream out(args.get("out"));
      out << std::setprecision(7);
      for (size_t i = 0; i < keypoints.size(); ++i) {
        out << keypoints[i].pt.x << "," << keypoints[i].pt.y << "," << keypoints[i].response;
        for (int c = 0; c < 64; ++c) out << "," << descriptors.at<float>(static_cast<int>(i), c);
        out << "\n";
      }
      std::cout << keypoints.size() << " keypoints written to " << args.get("out") << "\n";
      return 0;
    }
    if (args.has("help") || !args.has("tum") || !args.has("rig") || !args.has("groundtruth")) {
      std::cout << kUsage;
      return args.has("help") ? 0 : 1;
    }
    args.allowOnly({"tum", "rig", "groundtruth", "step", "min-overlap", "methods", "xfeat-model", "xfeat-dump", "out", "help"});
    const double step = args.getDouble("step", 0.5);
    const double min_overlap = args.getDouble("min-overlap", 0.5);
    std::vector<std::string> methods;
    {
      std::stringstream list(args.get("methods", "grid,orb"));
      for (std::string m; std::getline(list, m, ',');) methods.push_back(m);
    }

    const auto source = app::openSource(args, true);
    const ResolvedCalibration calibration = app::loadCalibration(args, *source, Mode::Rgbd);
    const CameraModel& camera = *calibration.camera;
    const auto gt_segments = readTumTrajectory(args.get("groundtruth"));
    if (gt_segments.empty()) throw std::runtime_error("empty ground truth");
    const TrajectorySegment& gt = gt_segments.front();
    const double width = source->width(), height = source->height();

    // Frames every `step` seconds, with depth and ground truth.
    std::vector<Frame> frames;
    std::map<std::string, double> ms;
    ImageFrame image;
    int64_t next_ns = 0;
    while (source->next(&image)) {
      if (image.depth.empty() || image.timestamp_ns < next_ns) continue;
      Frame frame;
      frame.timestamp_ns = image.timestamp_ns;
      if (!truthAt(gt, image.timestamp_ns, &frame.truth)) continue;
      cv::Mat gray = image.image;
      if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
      const cv::Mat depth_m = depthToMeters(image.depth, calibration.depth->scale);
      for (const auto& m : methods) {
        frame.features[m] = describe(m, gray, depth_m, camera, args.get("xfeat-model", ""));
        ms[m] += frame.features[m].ms;
      }
      frames.push_back(std::move(frame));
      next_ns = image.timestamp_ns + static_cast<int64_t>(step * 1e9);
    }

    const std::vector<double> edges = {0.3, 1.0, 3.0, 6.0, 12.0, 1e9};
    std::cout << frames.size() << " frames, every " << step << " s\n";
    for (const auto& m : methods) {
      std::vector<Bucket> buckets(edges.size() - 1);
      const bool learned = m.rfind("xfeat", 0) == 0;
      const cv::BFMatcher matcher(learned ? cv::NORM_L2 : cv::NORM_HAMMING);
      const float max_distance = learned ? 0.6f : 64.0f;
      double keypoints = 0.0;
      for (const auto& f : frames) keypoints += static_cast<double>(f.features.at(m).bearing.size());
      for (size_t a = 0; a < frames.size(); ++a) {
        for (size_t b = a + 1; b < frames.size(); ++b) {
          const double gap = (frames[b].timestamp_ns - frames[a].timestamp_ns) * 1e-9;
          const auto bucket = std::upper_bound(edges.begin(), edges.end(), gap) - edges.begin() - 1;
          if (bucket < 0 || bucket >= static_cast<long long>(buckets.size())) continue;
          const Features& A = frames[a].features.at(m);
          const Features& B = frames[b].features.at(m);
          // True relative pose: X_b = R X_a + t.
          const Eigen::Matrix3d R = frames[b].truth.R.transpose() * frames[a].truth.R;
          const Eigen::Vector3d t = frames[b].truth.R.transpose() * (frames[a].truth.p - frames[b].truth.p);

          // Overlap: the first frame's features with depth that land in the second image.
          std::vector<int> with_depth;
          int inside = 0;
          for (size_t i = 0; i < A.bearing.size(); ++i) {
            if (A.depth[i] <= 0.0) continue;
            with_depth.push_back(static_cast<int>(i));
            Eigen::Vector2d px;
            const Eigen::Vector3d X = R * (A.bearing[i] * A.depth[i]) + t;
            if (X.z() > 0.1 && camera.project(X, &px) && px.x() >= 0 && px.y() >= 0 && px.x() < width && px.y() < height) {
              ++inside;
            }
          }
          if (with_depth.size() < 20 || inside < min_overlap * static_cast<double>(with_depth.size())) continue;
          Bucket& out = buckets[static_cast<size_t>(bucket)];
          ++out.pairs;

          // Descriptor matches: mutual nearest neighbours that pass the ratio test.
          cv::Mat query;
          for (int i : with_depth) query.push_back(A.descriptors.row(i));
          if (B.descriptors.empty()) continue;
          std::vector<std::vector<cv::DMatch>> forward;
          std::vector<cv::DMatch> backward;
          matcher.knnMatch(query, B.descriptors, forward, 2);
          matcher.match(B.descriptors, query, backward);
          std::vector<cv::Point3d> object;
          std::vector<cv::Point2d> observed;
          for (const auto& k : forward) {
            if (k.empty() || k[0].distance > max_distance) continue;
            if (k.size() > 1 && k[0].distance >= 0.8f * k[1].distance) continue;
            if (backward[static_cast<size_t>(k[0].trainIdx)].trainIdx != k[0].queryIdx) continue;
            const int i = with_depth[static_cast<size_t>(k[0].queryIdx)];
            const Eigen::Vector3d X = A.bearing[i] * A.depth[i];
            const Eigen::Vector3d& n = B.bearing[static_cast<size_t>(k[0].trainIdx)];
            object.emplace_back(X.x(), X.y(), X.z());
            observed.emplace_back(n.x(), n.y());
          }
          out.matches += static_cast<double>(object.size());
          if (object.size() < 6) continue;

          cv::Mat rvec, tvec;
          std::vector<int> inliers;
          const bool ok = cv::solvePnPRansac(object, observed, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvec, tvec,
                                             false, 300, static_cast<float>(3.0 / camera.fx()), 0.999, inliers,
                                             cv::SOLVEPNP_SQPNP);
          if (!ok) continue;
          out.inliers += static_cast<double>(inliers.size());
          cv::Mat Rcv;
          cv::Rodrigues(rvec, Rcv);
          Eigen::Matrix3d Re;
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) Re(r, c) = Rcv.at<double>(r, c);
          }
          const Eigen::Vector3d te(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
          const double angle = Eigen::AngleAxisd(Re * R.transpose()).angle() * 180.0 / M_PI;
          if (inliers.size() >= 15 && angle < 3.0 && (te - t).norm() < 0.10) ++out.successes;
        }
      }
      std::cout << "\n" << m << ": " << std::fixed << std::setprecision(0) << keypoints / frames.size()
                << " features per frame, " << std::setprecision(1) << ms[m] / frames.size()
                << " ms per frame to detect and describe\n"
                << "  gap (s)     pairs  matches  inliers  pose found\n";
      for (size_t k = 0; k < buckets.size(); ++k) {
        const Bucket& o = buckets[k];
        if (o.pairs == 0) continue;
        std::ostringstream range;
        range << std::setprecision(1) << edges[k] << "-";
        if (edges[k + 1] < 1e8) range << edges[k + 1];
        std::cout << "  " << std::left << std::setw(10) << range.str() << std::right << std::setw(7) << o.pairs
                  << std::setw(9) << std::setprecision(0) << o.matches / o.pairs << std::setw(9)
                  << o.inliers / o.pairs << std::setw(10) << std::setprecision(0)
                  << 100.0 * o.successes / o.pairs << "%\n";
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
