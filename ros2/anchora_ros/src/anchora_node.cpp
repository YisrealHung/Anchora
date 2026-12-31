// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// ROS 2 node: images and depth of 1-4 synchronized RGB-D cameras, optionally an IMU and the odometry of the wheels, to nav_msgs/Odometry and
// TF. `odometry` and odom -> base_link never jump, but drift; map -> odom carries the corrections of the map (REP 105)
// and `map_pose` is the corrected pose. Only the transport is here; see docs/design/19_simulation.md.
#include "anchora/calibration/rig_io.hpp"
#include "anchora/frontend/frontend_config.hpp"
#include "anchora/frontend/rig_tracker.hpp"
#include "anchora/odometry/monocular_odometry.hpp"

#include <Eigen/Geometry>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

namespace {

using namespace anchora;
using ImageMsg = sensor_msgs::msg::Image;

int64_t nanoseconds(const builtin_interfaces::msg::Time& t) {
  return static_cast<int64_t>(t.sec) * 1000000000 + t.nanosec;
}

void requireSize(const ImageMsg& m, size_t bytes_per_pixel) {
  if (m.step < m.width * bytes_per_pixel || m.data.size() < static_cast<size_t>(m.step) * m.height) {
    throw std::runtime_error("an image message with too little data");
  }
}

cv::Mat colorOf(const ImageMsg& m) {
  const bool gray = m.encoding == "mono8";
  if (!gray && m.encoding != "rgb8" && m.encoding != "bgr8") {
    throw std::runtime_error("image encoding " + m.encoding + ": only rgb8, bgr8 and mono8 are supported");
  }
  requireSize(m, gray ? 1 : 3);
  const cv::Mat view(static_cast<int>(m.height), static_cast<int>(m.width), gray ? CV_8UC1 : CV_8UC3,
                     const_cast<uint8_t*>(m.data.data()), m.step);
  cv::Mat out;
  if (m.encoding == "rgb8") {
    cv::cvtColor(view, out, cv::COLOR_RGB2BGR);
  } else {
    out = view.clone();
  }
  return out;
}

// In units of `scale` meters, as rig.yaml has it. 16UC1 is taken as it is.
cv::Mat depthOf(const ImageMsg& m, double scale) {
  if (m.is_bigendian) throw std::runtime_error("big-endian depth is not supported");
  cv::Mat out;
  if (m.encoding == "16UC1" || m.encoding == "mono16") {
    requireSize(m, 2);
    cv::Mat(static_cast<int>(m.height), static_cast<int>(m.width), CV_16UC1, const_cast<uint8_t*>(m.data.data()), m.step)
        .copyTo(out);
  } else if (m.encoding == "32FC1") {
    requireSize(m, 4);
    out = cv::Mat::zeros(static_cast<int>(m.height), static_cast<int>(m.width), CV_16UC1);
    for (int y = 0; y < out.rows; ++y) {
      const uint8_t* row = m.data.data() + static_cast<size_t>(y) * m.step;
      for (int x = 0; x < out.cols; ++x) {
        float z;
        std::memcpy(&z, row + 4 * x, 4);
        const double units = z / scale;
        if (units > 0.5 && units < 65535.0) out.at<uint16_t>(y, x) = static_cast<uint16_t>(units + 0.5);  // not NaN, inf
      }
    }
  } else {
    throw std::runtime_error("depth encoding " + m.encoding + ": only 16UC1 and 32FC1 are supported");
  }
  return out;
}

Pose inverse(const Pose& p) { return {p.R.transpose(), -(p.R.transpose() * p.t)}; }
Pose operator*(const Pose& a, const Pose& b) { return {a.R * b.R, a.R * b.t + a.t}; }

class AnchoraNode : public rclcpp::Node {
 public:
  AnchoraNode() : Node("anchora") {
    const auto text = [&](const char* name, const std::string& value) {
      return declare_parameter<std::string>(name, value);
    };
    const std::string rig_file = text("rig", "");
    if (rig_file.empty()) throw std::runtime_error("parameter rig: the rig.yaml with the calibration");
    const Rig rig = loadRig(rig_file);
    std::vector<std::string> names = declare_parameter<std::vector<std::string>>("cameras", rig.rgbd_cameras);
    if (names.empty()) throw std::runtime_error("no cameras: rgbd_cameras in rig.yaml or the parameter cameras");
    use_imu_ = declare_parameter<bool>("use_imu", rig.imu.has_value());
    ResolveOptions options;
    options.mode = use_imu_ ? Mode::RgbdImu : Mode::Rgbd;
    cameras_ = resolveRig(rig, names, options);
    const auto& mount = rig.cameras.at(names[0]).T_rig_cam;
    if (mount) base_from_cam_ = Pose{mount->topLeftCorner<3, 3>(), mount->topRightCorner<3, 1>()};

    const std::string frontend = text("frontend_config", ""), config = text("odometry_config", "");
    use_wheels_ = declare_parameter<bool>("use_wheels", false);
    const FrontendConfig frontend_defaults = rgbdFrontendConfig(cameras_.size(), use_imu_ || use_wheels_);
    const FrontendConfig frontend_config = frontend.empty() ? frontend_defaults : loadFrontendConfig(frontend, frontend_defaults);
    tracker_ = std::make_unique<RigTracker>(frontend_config, cameras_);
    const ResolvedCalibration& first = cameras_[0].calibration;
    const OdometryConfig odometry_defaults = rgbdOdometryConfig(cameras_.size(), use_imu_ || use_wheels_);
    odometry_ = std::make_unique<MonocularOdometry>(
        config.empty() ? odometry_defaults : loadOdometryConfig(config, odometry_defaults), InitializerConfig{},
        first.camera->fx());
    odometry_->enableDepth(*first.depth);
    if (cameras_.size() > 1) odometry_->setRig(rigGeometry(cameras_), rigImaging(cameras_));
    if (use_imu_) {
      odometry_->setImu(*first.imu);
      tracker_->setBlindCheck(true);
      imu_offset_ns_ = std::llround(first.imu->time_offset_s * 1e9);
    }
    if (use_wheels_) odometry_->useWheels();
    odometry_->setCamera(first.camera);
    tracker_->setKeepKeypoints(odometry_->usesLocalMap());

    map_frame_ = text("map_frame", "map");
    odom_frame_ = text("odom_frame", "odom");
    base_frame_ = text("base_frame", "base_link");
    if (declare_parameter<bool>("publish_tf", true)) tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    tolerance_ns_ = std::llround(declare_parameter<double>("sync_tolerance_ms", 2.0) * 1e6);
    max_waiting_ = static_cast<size_t>(std::max<int64_t>(1, declare_parameter<int>("queue", 5)));
    publisher_ = create_publisher<nav_msgs::msg::Odometry>("odometry", 50);
    map_publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>("map_pose", 50);

    const std::string color_topic = text("image_topic", "image"), depth_topic = text("depth_topic", "depth_image");
    const rclcpp::QoS qos = declare_parameter<bool>("best_effort", false) ? rclcpp::QoS(10).best_effort() : rclcpp::QoS(10);
    // Each sensor in a callback group of its own, so that copying one image does not hold up the others.
    for (size_t i = 0; i < cameras_.size(); ++i) {
      for (const bool depth : {false, true}) {
        rclcpp::SubscriptionOptions o;
        o.callback_group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        groups_.push_back(o.callback_group);
        images_.push_back(create_subscription<ImageMsg>(
            "/" + names[i] + "/" + (depth ? depth_topic : color_topic), qos,
            [this, i, depth](ImageMsg::ConstSharedPtr m) { onImage(i, depth, std::move(m)); }, o));
      }
    }
    if (use_imu_) {
      rclcpp::SubscriptionOptions o;
      o.callback_group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      groups_.push_back(o.callback_group);
      imu_subscription_ = create_subscription<sensor_msgs::msg::Imu>(
          text("imu_topic", "/imu"), rclcpp::QoS(1000),
          [this](sensor_msgs::msg::Imu::ConstSharedPtr m) {
            const auto& w = m->angular_velocity;
            const auto& a = m->linear_acceleration;
            std::lock_guard<std::mutex> lock(mutex_);
            imu_.push_back({nanoseconds(m->header.stamp), {w.x, w.y, w.z}, {a.x, a.y, a.z}});
            wake_.notify_one();
          },
          o);
    }
    if (use_wheels_) {
      rclcpp::SubscriptionOptions o;
      o.callback_group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      groups_.push_back(o.callback_group);
      wheel_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
          text("wheel_topic", "/wheel_odometry"), rclcpp::QoS(100),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
            const auto& p = m->pose.pose.position;
            const auto& q = m->pose.pose.orientation;
            const Pose odom_from_base{Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix(), {p.x, p.y, p.z}};
            std::lock_guard<std::mutex> lock(mutex_);
            last_wheels_ns_ = nanoseconds(m->header.stamp);
            wheels_.emplace_back(last_wheels_ns_, inverse(odom_from_base * base_from_cam_));
            while (wheels_.size() > 1000) wheels_.pop_front();
            wake_.notify_one();
          },
          o);
    }
    worker_ = std::thread([this] { work(); });
    RCLCPP_INFO(get_logger(), "%zu camera(s)%s, reference %s", cameras_.size(),
                use_imu_ && use_wheels_ ? ", an IMU and wheels" : use_imu_ ? " and an IMU" : use_wheels_ ? " and wheels" : "",
                names[0].c_str());
  }

  ~AnchoraNode() override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    worker_.join();
    std::sort(ms_.begin(), ms_.end());
    // Not by the logger: at shutdown it may not get out any more.
    std::fprintf(stderr, "anchora: %zu frames, %zu with a pose, lost %d times, %d loops, %zu dropped, %zu incomplete, p95 %.1f ms\n",
                 frames_, posed_, lost_, loops_, dropped_, incomplete_,
                 ms_.empty() ? 0.0 : ms_[std::min(ms_.size() - 1, ms_.size() * 95 / 100)]);
  }

 private:
  struct Set {
    std::vector<ImageMsg::ConstSharedPtr> color, depth;
    bool complete() const {
      const auto there = [](const ImageMsg::ConstSharedPtr& m) { return m != nullptr; };
      return std::all_of(color.begin(), color.end(), there) && std::all_of(depth.begin(), depth.end(), there);
    }
  };

  void onImage(size_t camera, bool depth, ImageMsg::ConstSharedPtr m) {
    const int64_t t = nanoseconds(m->header.stamp);
    std::lock_guard<std::mutex> lock(mutex_);
    if (t <= last_taken_ns_ + tolerance_ns_) {  // its frame was given up already, or the clock went back
      ++late_;
      return;
    }
    auto it = sets_.lower_bound(t - tolerance_ns_);
    if (it == sets_.end() || it->first > t + tolerance_ns_) {
      it = sets_.emplace(t, Set{std::vector<ImageMsg::ConstSharedPtr>(cameras_.size()),
                                std::vector<ImageMsg::ConstSharedPtr>(cameras_.size())}).first;
    }
    (depth ? it->second.depth : it->second.color)[camera] = std::move(m);
    // A computer that is too slow drops the oldest: the pose must not lag behind.
    while (sets_.size() > max_waiting_) {
      ++(sets_.begin()->second.complete() ? dropped_ : incomplete_);
      last_taken_ns_ = sets_.begin()->first;
      sets_.erase(sets_.begin());
    }
    wake_.notify_one();
  }

  // The oldest complete frame; older incomplete ones are given up, as the sensors deliver in order.
  std::map<int64_t, Set>::iterator firstComplete() {
    return std::find_if(sets_.begin(), sets_.end(), [](const auto& s) { return s.second.complete(); });
  }

  void work() {
    while (true) {
      Set set;
      int64_t t = 0;
      std::vector<ImuSample> samples;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return stop_ || firstComplete() != sets_.end(); });
        if (stop_) return;
        // The motion ends between two samples, so one after the frame is needed: it comes within milliseconds.
        if (use_imu_) {
          const int64_t until = firstComplete()->first + imu_offset_ns_;
          wake_.wait_for(lock, std::chrono::milliseconds(30),
                         [&] { return stop_ || (!imu_.empty() && imu_.back().timestamp_ns > until); });
          if (stop_) return;
        }
        // The wheels' pose of the time of the image has no fixed order with it. Without it the motion is taken to
        // go on, but that is a guess: worth a moment, unless they are always this late or have stopped.
        if (use_wheels_ && !wheels_late_) {
          const int64_t t_image = firstComplete()->first;
          const auto there = [&] { return stop_ || last_wheels_ns_ >= t_image - 20000000; };
          wheels_late_ = !wake_.wait_for(lock, std::chrono::milliseconds(30), there);
          if (stop_) return;
        } else if (use_wheels_) {
          wheels_late_ = last_wheels_ns_ < firstComplete()->first - 20000000;
        }
        const auto it = firstComplete();  // another one if the queue ran over meanwhile
        if (it == sets_.end()) continue;
        t = it->first;
        set = std::move(it->second);
        incomplete_ += static_cast<size_t>(std::distance(sets_.begin(), it));
        sets_.erase(sets_.begin(), std::next(it));
        last_taken_ns_ = t;
        while (!imu_.empty() && imu_.front().timestamp_ns <= t + imu_offset_ns_ + 20000000) {
          samples.push_back(imu_.front());
          imu_.pop_front();
        }
        while (!wheels_.empty()) {  // the image comes later than the wheels' pose of its time: all there are
          odometry_->addWheels(wheels_.front().first, wheels_.front().second);
          wheels_.pop_front();
        }
      }
      try {
        process(t, set, samples);
      } catch (const std::exception& e) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "%s", e.what());
      }
    }
  }

  void process(int64_t t, const Set& set, const std::vector<ImuSample>& samples) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<ImageFrame> frames(cameras_.size());
    for (size_t i = 0; i < cameras_.size(); ++i) {
      const auto& calibration = cameras_[i].calibration;
      frames[i] = {t, colorOf(*set.color[i]), depthOf(*set.depth[i], calibration.depth->scale)};
      for (const cv::Mat& image : {frames[i].image, frames[i].depth}) {
        if (image.cols != calibration.camera->width() || image.rows != calibration.camera->height()) {
          throw std::runtime_error("camera " + cameras_[i].name + ": the images are not of the calibrated size");
        }
      }
    }
    for (const ImuSample& s : samples) odometry_->addImu(s);
    tracker_->setMotionPrior(odometry_->motionPrior(t));
    const OdometryResult result = odometry_->process(tracker_->track(frames));
    ms_.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    ++frames_;
    if (result.event != OdometryEvent::None) {
      RCLCPP_INFO(get_logger(), "%s, segment %d%s", toString(result.event), result.segment, result.chained ? " (continued)" : "");
    }
    if (result.event == OdometryEvent::TrackingLost) ++lost_;
    if (result.loop_closed) {
      ++loops_;
      RCLCPP_INFO(get_logger(), "loop closed, the pose moved by %.3f m", result.loop_shift_m);
    }
    size_t dropped, incomplete;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      dropped = dropped_, incomplete = incomplete_;
    }
    if (dropped + incomplete > reported_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%zu frames dropped, %zu incomplete, of %zu", dropped, incomplete,
                           frames_ + dropped + incomplete);
      reported_ = dropped + incomplete;
    }
    if (!result.has_pose) return;
    ++posed_;
    publish(set.color[0]->header.stamp, t, result);
  }

  void publish(const builtin_interfaces::msg::Time& stamp, int64_t t, const OdometryResult& result) {
    // The origin of both frames is where the robot was at the first pose.
    const auto baseIn = [&](const Pose& cam_from) { return base_from_cam_ * inverse(cam_from) * inverse(base_from_cam_); };
    const Pose pose = baseIn(result.cam_from_odom), in_its_map = baseIn(result.cam_from_world);
    // A map that is not connected to the first one has an origin of its own. Until it is joined it is put where the
    // robot is by the odometry, so that map -> odom stays as it is.
    const auto known = map_from_.find(result.map);
    const Pose map_from = known != map_from_.end() ? known->second : map_from_odom_ * pose * inverse(in_its_map);
    if (known == map_from_.end()) map_from_[result.map] = map_from;
    const Pose corrected = map_from * in_its_map;
    map_from_odom_ = corrected * inverse(pose);
    const Eigen::Quaterniond q(pose.R);
    nav_msgs::msg::Odometry out;
    out.header.stamp = stamp;
    out.header.frame_id = odom_frame_;
    out.child_frame_id = base_frame_;
    out.pose.pose.position.x = pose.t.x(), out.pose.pose.position.y = pose.t.y(), out.pose.pose.position.z = pose.t.z();
    out.pose.pose.orientation.x = q.x(), out.pose.pose.orientation.y = q.y();
    out.pose.pose.orientation.z = q.z(), out.pose.pose.orientation.w = q.w();
    if (previous_ && result.continuous && t > previous_ns_) {
      const double dt = (t - previous_ns_) * 1e-9;
      const Pose step = inverse(*previous_) * pose;
      const Eigen::Vector3d v = step.t / dt;
      const Eigen::AngleAxisd turn(step.R);
      const Eigen::Vector3d w = turn.axis() * turn.angle() / dt;
      out.twist.twist.linear.x = v.x(), out.twist.twist.linear.y = v.y(), out.twist.twist.linear.z = v.z();
      out.twist.twist.angular.x = w.x(), out.twist.twist.angular.y = w.y(), out.twist.twist.angular.z = w.z();
    }
    previous_ = pose, previous_ns_ = t;
    publisher_->publish(out);
    const auto transform = [&](const std::string& parent, const std::string& child, const Pose& p) {
      geometry_msgs::msg::TransformStamped tf;
      tf.header.stamp = stamp;
      tf.header.frame_id = parent;
      tf.child_frame_id = child;
      const Eigen::Quaterniond r(p.R);
      tf.transform.translation.x = p.t.x(), tf.transform.translation.y = p.t.y(), tf.transform.translation.z = p.t.z();
      tf.transform.rotation.x = r.x(), tf.transform.rotation.y = r.y();
      tf.transform.rotation.z = r.z(), tf.transform.rotation.w = r.w();
      return tf;
    };
    const auto at = transform(map_frame_, base_frame_, corrected);
    geometry_msgs::msg::PoseStamped map_pose;
    map_pose.header = at.header;
    map_pose.pose.position.x = corrected.t.x(), map_pose.pose.position.y = corrected.t.y();
    map_pose.pose.position.z = corrected.t.z();
    map_pose.pose.orientation = at.transform.rotation;
    map_publisher_->publish(map_pose);
    if (tf_) {
      tf_->sendTransform({transform(map_frame_, odom_frame_, map_from_odom_), transform(odom_frame_, base_frame_, pose)});
    }
  }

  std::vector<RigCameraSetup> cameras_;
  Pose base_from_cam_;
  bool use_imu_ = false, use_wheels_ = false;
  int64_t imu_offset_ns_ = 0, tolerance_ns_ = 0;
  size_t max_waiting_ = 5;
  std::string map_frame_, odom_frame_, base_frame_;
  std::unique_ptr<RigTracker> tracker_;
  std::unique_ptr<MonocularOdometry> odometry_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr map_publisher_;
  std::vector<rclcpp::CallbackGroup::SharedPtr> groups_;
  std::vector<rclcpp::Subscription<ImageMsg>::SharedPtr> images_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheel_subscription_;

  std::mutex mutex_;  // guards the following
  std::condition_variable wake_;
  std::map<int64_t, Set> sets_;
  std::deque<ImuSample> imu_;
  std::deque<std::pair<int64_t, Pose>> wheels_;  // cam_from_odom
  int64_t last_wheels_ns_ = 0;
  bool wheels_late_ = false;  // at the last image
  int64_t last_taken_ns_ = std::numeric_limits<int64_t>::min() / 2;
  size_t dropped_ = 0, incomplete_ = 0, late_ = 0;
  bool stop_ = false;

  // Of the worker thread.
  std::optional<Pose> previous_;
  int64_t previous_ns_ = 0;
  std::map<int64_t, Pose> map_from_{};  // by OdometryResult::map: where the origin of that map is
  Pose map_from_odom_;
  size_t frames_ = 0, posed_ = 0, reported_ = 0;
  int lost_ = 0, loops_ = 0;
  std::vector<double> ms_;
  std::thread worker_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    const auto node = std::make_shared<AnchoraNode>();
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "anchora_node: %s\n", e.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
