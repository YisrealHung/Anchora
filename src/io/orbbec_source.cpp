// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/orbbec_source.hpp"

#include "anchora/camera/pinhole_distortion.hpp"
#include "anchora/common/time.hpp"

#include <libobsensor/ObSensor.hpp>
#include <libobsensor/hpp/Error.hpp>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace anchora {

namespace {

std::shared_ptr<ob::VideoStreamProfile> pickVideoProfile(const std::shared_ptr<ob::StreamProfileList>& profiles,
                                                         int width, int height, int fps,
                                                         const std::vector<OBFormat>& preferred_formats) {
  if (!profiles || profiles->count() == 0) return nullptr;
  for (OBFormat fmt : preferred_formats) {
    try {
      auto p = profiles->getVideoStreamProfile(width, height, fmt, fps);
      if (p) return p;
    } catch (...) {
    }
  }
  for (OBFormat fmt : preferred_formats) {
    try {
      auto p = profiles->getVideoStreamProfile(width, height, fmt, OB_FPS_ANY);
      if (p) return p;
    } catch (...) {
    }
  }
  return std::const_pointer_cast<ob::StreamProfile>(profiles->getProfile(OB_PROFILE_DEFAULT))
      ->as<ob::VideoStreamProfile>();
}

cv::Mat decodeColorFrame(const std::shared_ptr<ob::ColorFrame>& color) {
  const int w = static_cast<int>(color->width());
  const int h = static_cast<int>(color->height());
  const auto* data = static_cast<const uint8_t*>(color->data());
  const uint32_t size = color->dataSize();
  cv::Mat bgr;
  switch (color->format()) {
    case OB_FORMAT_BGR:
      bgr = cv::Mat(h, w, CV_8UC3, const_cast<uint8_t*>(data)).clone();
      break;
    case OB_FORMAT_RGB: {
      cv::Mat rgb(h, w, CV_8UC3, const_cast<uint8_t*>(data));
      cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
      break;
    }
    case OB_FORMAT_MJPG: {
      cv::Mat raw(1, static_cast<int>(size), CV_8UC1, const_cast<uint8_t*>(data));
      bgr = cv::imdecode(raw, cv::IMREAD_COLOR);
      break;
    }
    case OB_FORMAT_YUYV: {
      cv::Mat yuyv(h, w, CV_8UC2, const_cast<uint8_t*>(data));
      cv::cvtColor(yuyv, bgr, cv::COLOR_YUV2BGR_YUYV);
      break;
    }
    case OB_FORMAT_UYVY: {
      cv::Mat uyvy(h, w, CV_8UC2, const_cast<uint8_t*>(data));
      cv::cvtColor(uyvy, bgr, cv::COLOR_YUV2BGR_UYVY);
      break;
    }
    default:
      throw std::runtime_error("unsupported Orbbec color format: " + std::to_string(static_cast<int>(color->format())));
  }
  return bgr;
}

}  // namespace

struct OrbbecSource::Impl {
  ob::Pipeline pipeline;
  std::shared_ptr<ob::Sensor> gyro_sensor;
  std::shared_ptr<ob::Sensor> accel_sensor;
  OBCameraParam camera_param{};
  bool has_camera_param = false;
  int timeout_ms = 2000;

  std::mutex imu_mutex;
  std::vector<ImuSample> imu_buffer;
  Eigen::Vector3d last_accel = Eigen::Vector3d::Zero();
  bool have_accel = false;
};

OrbbecSource::OrbbecSource(const OrbbecOptions& options) : impl_(std::make_unique<Impl>()) {
  impl_->timeout_ms = options.timeout_ms;
  try {
    auto dev = impl_->pipeline.getDevice();
    auto info = dev->getDeviceInfo();
    device_name_ = info->name();
    serial_number_ = info->serialNumber();
    firmware_version_ = info->firmwareVersion();

    auto config = std::make_shared<ob::Config>();

    auto color_profiles = impl_->pipeline.getStreamProfileList(OB_SENSOR_COLOR);
    auto color_profile = pickVideoProfile(color_profiles, options.width, options.height, options.fps,
                                          {OB_FORMAT_RGB, OB_FORMAT_BGR, OB_FORMAT_MJPG, OB_FORMAT_YUYV});
    if (!color_profile) throw std::runtime_error("Orbbec device has no color stream");
    config->enableStream(color_profile);
    width_ = static_cast<int>(color_profile->width());
    height_ = static_cast<int>(color_profile->height());

    std::shared_ptr<ob::VideoStreamProfile> depth_profile;
    if (options.align_depth_to_color) {
      try {
        auto aligned = impl_->pipeline.getD2CDepthProfileList(color_profile, ALIGN_D2C_HW_MODE);
        if (aligned && aligned->count() > 0) {
          depth_profile = pickVideoProfile(aligned, options.width, options.height, options.fps, {OB_FORMAT_Y16});
          if (depth_profile) {
            config->setAlignMode(ALIGN_D2C_HW_MODE);
            aligned_to_color_ = true;
          }
        }
      } catch (...) {
      }
      if (!depth_profile) {
        try {
          auto aligned = impl_->pipeline.getD2CDepthProfileList(color_profile, ALIGN_D2C_SW_MODE);
          if (aligned && aligned->count() > 0) {
            depth_profile = pickVideoProfile(aligned, options.width, options.height, options.fps, {OB_FORMAT_Y16});
            if (depth_profile) {
              config->setAlignMode(ALIGN_D2C_SW_MODE);
              aligned_to_color_ = true;
            }
          }
        } catch (...) {
        }
      }
    }
    if (!depth_profile) {
      auto depth_profiles = impl_->pipeline.getStreamProfileList(OB_SENSOR_DEPTH);
      depth_profile = pickVideoProfile(depth_profiles, options.width, options.height, options.fps, {OB_FORMAT_Y16});
      if (!depth_profile) throw std::runtime_error("Orbbec device has no depth stream");
      if (options.align_depth_to_color) {
        try {
          config->setAlignMode(ALIGN_D2C_SW_MODE);
          aligned_to_color_ = true;
        } catch (...) {
          config->setAlignMode(ALIGN_DISABLE);
          aligned_to_color_ = false;
        }
      } else {
        config->setAlignMode(ALIGN_DISABLE);
      }
    }
    config->enableStream(depth_profile);

    if (options.enable_frame_sync) {
      try {
        impl_->pipeline.enableFrameSync();
      } catch (...) {
      }
    }

    impl_->pipeline.start(config);

    try {
      impl_->camera_param = impl_->pipeline.getCameraParam();
      impl_->has_camera_param = impl_->camera_param.rgbIntrinsic.fx > 0.0f && impl_->camera_param.rgbIntrinsic.fy > 0.0f;
    } catch (...) {
      impl_->has_camera_param = false;
    }

    if (options.enable_imu) {
      try {
        auto sensors = dev->getSensorList();
        impl_->gyro_sensor = sensors->getSensor(OB_SENSOR_GYRO);
        impl_->accel_sensor = sensors->getSensor(OB_SENSOR_ACCEL);
        if (impl_->gyro_sensor && impl_->accel_sensor) {
          auto accel_profile = impl_->accel_sensor->getStreamProfileList()->getProfile(OB_PROFILE_DEFAULT);
          auto gyro_profile = impl_->gyro_sensor->getStreamProfileList()->getProfile(OB_PROFILE_DEFAULT);
          impl_->accel_sensor->start(accel_profile, [this](std::shared_ptr<ob::Frame> frame) {
            auto af = frame->as<ob::AccelFrame>();
            if (!af) return;
            const auto v = af->value();
            std::lock_guard<std::mutex> lock(impl_->imu_mutex);
            impl_->last_accel = Eigen::Vector3d(v.x, v.y, v.z);
            impl_->have_accel = true;
          });
          impl_->gyro_sensor->start(gyro_profile, [this](std::shared_ptr<ob::Frame> frame) {
            auto gf = frame->as<ob::GyroFrame>();
            if (!gf) return;
            const auto v = gf->value();
            ImuSample sample;
            sample.timestamp_ns = static_cast<int64_t>(gf->timeStampUs()) * 1000LL;
            sample.gyro = Eigen::Vector3d(v.x, v.y, v.z);
            std::lock_guard<std::mutex> lock(impl_->imu_mutex);
            if (!impl_->have_accel) return;
            sample.accel = impl_->last_accel;
            impl_->imu_buffer.push_back(sample);
          });
          has_imu_ = true;
        }
      } catch (...) {
        impl_->gyro_sensor.reset();
        impl_->accel_sensor.reset();
        has_imu_ = false;
      }
    }
  } catch (ob::Error& e) {
    throw std::runtime_error(std::string("OrbbecSDK error in ") + e.getName() + ": " + e.getMessage());
  }
}

OrbbecSource::~OrbbecSource() {
  if (!impl_) return;
  try {
    if (impl_->gyro_sensor) impl_->gyro_sensor->stop();
    if (impl_->accel_sensor) impl_->accel_sensor->stop();
    impl_->pipeline.stop();
  } catch (...) {
  }
}

bool OrbbecSource::next(ImageFrame* frame) {
  try {
    for (int attempt = 0; attempt < 5; ++attempt) {
      auto frameset = impl_->pipeline.waitForFrames(impl_->timeout_ms);
      if (!frameset) return false;
      auto color = frameset->colorFrame();
      auto depth = frameset->depthFrame();
      if (!color || !depth) continue;

      cv::Mat bgr = decodeColorFrame(color);
      if (bgr.empty()) continue;

      const int dw = static_cast<int>(depth->width());
      const int dh = static_cast<int>(depth->height());
      cv::Mat depth_mat(dh, dw, CV_16UC1);
      std::memcpy(depth_mat.data, depth->data(), static_cast<size_t>(dw) * static_cast<size_t>(dh) * sizeof(uint16_t));

      const double unit_mm = static_cast<double>(depth->getValueScale());
      if (unit_mm > 0.0) depth_scale_m_ = unit_mm * 1e-3;

      const uint64_t ts_us = color->timeStampUs();
      if (ts_us > 0) {
        frame->timestamp_ns = static_cast<int64_t>(ts_us) * 1000LL;
      } else {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        frame->timestamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
      }
      frame->image = std::move(bgr);
      frame->depth = std::move(depth_mat);
      return true;
    }
    return false;
  } catch (ob::Error& e) {
    throw std::runtime_error(std::string("OrbbecSDK error in ") + e.getName() + ": " + e.getMessage());
  }
}

void OrbbecSource::drainImu(std::vector<ImuSample>* out) {
  if (!out) return;
  std::lock_guard<std::mutex> lock(impl_->imu_mutex);
  out->insert(out->end(), impl_->imu_buffer.begin(), impl_->imu_buffer.end());
  impl_->imu_buffer.clear();
}

Rig OrbbecSource::factoryRig() const {
  Rig rig;
  if (!impl_->has_camera_param) {
    throw std::runtime_error("Orbbec camera did not report factory intrinsics");
  }
  rig.name = device_name_;
  const OBCameraIntrinsic& ci = impl_->camera_param.rgbIntrinsic;
  const OBCameraDistortion& cd = impl_->camera_param.rgbDistortion;

  CameraCalibration color_cal;
  color_cal.model = "pinhole_radtan";
  color_cal.width = ci.width > 0 ? ci.width : width_;
  color_cal.height = ci.height > 0 ? ci.height : height_;
  color_cal.K = Eigen::Vector4d(ci.fx, ci.fy, ci.cx, ci.cy);
  color_cal.D = {cd.k1, cd.k2, cd.p1, cd.p2, cd.k3};
  color_cal.source = "OrbbecSDK factory intrinsics (" + device_name_ + " " + serial_number_ + ")";
  rig.cameras["color"] = color_cal;

  DepthCalibration depth;
  depth.registered_to = aligned_to_color_ ? "color" : "depth";
  depth.scale = depth_scale_m_;
  depth.min_range = 0.15;
  depth.max_range = 6.0;
  // Conservative default until measured with `anchora_calib validate-rgbd`.
  depth.noise_a = 0.0015;
  depth.noise_b = 0.0020;
  depth.source = "OrbbecSDK factory depth scale";
  rig.depth = depth;
  return rig;
}

}  // namespace anchora
