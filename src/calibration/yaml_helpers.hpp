// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Small yaml-cpp helpers shared by the calibration readers and writers.
#pragma once

#include "anchora/calibration/rig_io.hpp"

#include <Eigen/Core>
#include <yaml-cpp/yaml.h>

#include <string>
#include <vector>

namespace anchora::yaml {

inline void flatten(const YAML::Node& node, std::vector<double>* out) {
  if (node.IsSequence()) {
    for (const auto& item : node) flatten(item, out);
  } else {
    out->push_back(node.as<double>());
  }
}

// Reads `key` as a list of numbers. Accepts a plain list, a list of lists (flattened
// row by row) and the ROS matrix form {rows, cols, data}. expected < 0 accepts any size.
inline std::vector<double> readNumbers(const YAML::Node& parent, const std::string& key,
                                       const std::string& where, int expected) {
  YAML::Node node = parent[key];
  if (!node) throw CalibrationError(where + ": missing '" + key + "'");
  if (node.IsMap() && node["data"]) node = node["data"];
  std::vector<double> values;
  try {
    if (!node.IsSequence()) throw CalibrationError(where + "." + key + ": expected a list of numbers");
    flatten(node, &values);
  } catch (const YAML::Exception&) {
    throw CalibrationError(where + "." + key + ": expected a list of numbers");
  }
  if (expected >= 0 && static_cast<int>(values.size()) != expected) {
    throw CalibrationError(where + "." + key + ": expected " + std::to_string(expected) + " values, got " +
                           std::to_string(values.size()));
  }
  return values;
}

inline double readNumber(const YAML::Node& parent, const std::string& key, const std::string& where) {
  const YAML::Node node = parent[key];
  if (!node) throw CalibrationError(where + ": missing '" + key + "'");
  try {
    return node.as<double>();
  } catch (const YAML::Exception&) {
    throw CalibrationError(where + "." + key + ": expected a number");
  }
}

template <int Rows, int Cols>
Eigen::Matrix<double, Rows, Cols> toMatrix(const std::vector<double>& row_major) {
  Eigen::Matrix<double, Rows, Cols> m;
  for (int r = 0; r < Rows; ++r) {
    for (int c = 0; c < Cols; ++c) m(r, c) = row_major[static_cast<size_t>(r * Cols + c)];
  }
  return m;
}

template <typename Derived>
std::vector<double> fromMatrix(const Eigen::MatrixBase<Derived>& m) {
  std::vector<double> row_major;
  for (int r = 0; r < m.rows(); ++r) {
    for (int c = 0; c < m.cols(); ++c) row_major.push_back(m(r, c));
  }
  return row_major;
}

inline void emitNumbers(YAML::Emitter& out, const std::string& key, const std::vector<double>& values) {
  out << YAML::Key << key << YAML::Value << YAML::Flow << YAML::BeginSeq;
  for (double v : values) out << v;
  out << YAML::EndSeq;
}

}  // namespace anchora::yaml
