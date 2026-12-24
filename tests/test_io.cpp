// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/euroc_source.hpp"
#include "anchora/io/recorder.hpp"
#include "anchora/io/tum_source.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <fstream>

namespace anchora {
namespace {

namespace fs = std::filesystem;

fs::path freshDir(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

TEST(ParseSecondsToNs, KeepsEveryDigit) {
  EXPECT_EQ(parseSecondsToNs("1305031102.175304"), 1305031102175304000LL);
  EXPECT_EQ(parseSecondsToNs("12"), 12000000000LL);
  EXPECT_EQ(parseSecondsToNs("0.000000001"), 1LL);
  EXPECT_THROW(parseSecondsToNs("1.0000000001"), std::runtime_error);
  EXPECT_THROW(parseSecondsToNs("abc"), std::runtime_error);
}

TEST(TumSource, ReadsRgbList) {
  const fs::path root = freshDir("anchora_tum_test");
  fs::create_directories(root / "rgb");
  const cv::Mat image(48, 64, CV_8UC3, cv::Scalar(10, 20, 30));
  cv::imwrite((root / "rgb" / "1.500000.png").string(), image);
  cv::imwrite((root / "rgb" / "1.533333.png").string(), image);
  std::ofstream(root / "rgb.txt") << "# color images\n# timestamp filename\n"
                                     "1.500000 rgb/1.500000.png\n1.533333 rgb/1.533333.png\n";

  TumSource source(root.string());
  EXPECT_EQ(source.size(), 2u);
  EXPECT_EQ(source.width(), 64);
  ImageFrame frame;
  ASSERT_TRUE(source.next(&frame));
  EXPECT_EQ(frame.timestamp_ns, 1500000000LL);
  ASSERT_TRUE(source.next(&frame));
  EXPECT_EQ(frame.timestamp_ns, 1533333000LL);
  EXPECT_FALSE(source.next(&frame));
}

TEST(Recorder, RoundTripsThroughEurocSource) {
  const fs::path root = freshDir("anchora_record_test");
  {
    Recorder recorder(root.string());
    for (int64_t t : {100LL, 200LL, 300LL}) {
      recorder.write({t, cv::Mat(30, 40, CV_8UC1, cv::Scalar(static_cast<double>(t % 256)))});
    }
    EXPECT_EQ(recorder.count(), 3u);
  }
  EurocSource source(root.string());
  ASSERT_EQ(source.size(), 3u);
  ImageFrame frame;
  for (int64_t t : {100LL, 200LL, 300LL}) {
    ASSERT_TRUE(source.next(&frame));
    EXPECT_EQ(frame.timestamp_ns, t);
    EXPECT_EQ(frame.image.at<uchar>(0, 0), t % 256);
  }
}

TEST(TumRecorder, RoundTripsRgbDepthAndImu) {
  const fs::path root = freshDir("anchora_tum_record_test");
  {
    TumRecorder recorder(root.string());
    for (int i = 0; i < 3; ++i) {
      ImageFrame f;
      f.timestamp_ns = 1500000000LL + i * 33333000LL;
      f.image = cv::Mat(30, 40, CV_8UC3, cv::Scalar(10 * i, 20 * i, 30 * i));
      f.depth = cv::Mat(30, 40, CV_16UC1, cv::Scalar(1000 + i * 250));
      recorder.write(f);
    }
    recorder.writeImu({{1500000000LL, {0.1, 0.2, 0.3}, {0.0, 0.0, 9.81}}});
    EXPECT_EQ(recorder.count(), 3u);
    EXPECT_EQ(recorder.depthCount(), 3u);
    EXPECT_EQ(recorder.imuCount(), 1u);
  }
  TumSource source(root.string(), true);
  ASSERT_EQ(source.size(), 3u);
  EXPECT_EQ(source.framesWithDepth(), 3u);
  ImageFrame frame;
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(source.next(&frame));
    EXPECT_EQ(frame.timestamp_ns, 1500000000LL + i * 33333000LL);
    ASSERT_EQ(frame.depth.type(), CV_16UC1);
    EXPECT_EQ(frame.depth.at<uint16_t>(0, 0), static_cast<uint16_t>(1000 + i * 250));
  }
  EXPECT_TRUE(fs::exists(root / "imu.csv"));
}

}  // namespace
}  // namespace anchora
