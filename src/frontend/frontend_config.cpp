// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/frontend_config.hpp"

#include "anchora/calibration/importers.hpp"

#include <yaml-cpp/yaml.h>

#include <functional>
#include <map>
#include <stdexcept>

namespace anchora {

FrontendConfig monocularFrontendConfig() {
  FrontendConfig c;
  c.klt_window = 41;
  c.klt_refine_window = 0;
  c.klt_levels = 4;
  c.fb_threshold_px = 2.0;
  return c;
}

FrontendConfig rgbdFrontendConfig(size_t cameras) {
  FrontendConfig c;
  if (cameras <= 1) {
    // Both together: at 15 px there is no room for more features.
    c.max_features = 800;
    c.min_distance_px = 7.0;
  }
  return c;
}

FrontendConfig loadFrontendConfig(const std::string& path, const FrontendConfig& defaults) {
  FrontendConfig c = defaults;
  // Every accepted key and how to read it; anything else in the file is a typo.
  const std::map<std::string, std::function<void(const YAML::Node&)>> fields = {
      {"tracker", [&](const YAML::Node& n) { c.tracker = n.as<std::string>(); }},
      {"orb_features", [&](const YAML::Node& n) { c.orb_features = n.as<int>(); }},
      {"orb_memory_frames", [&](const YAML::Node& n) { c.orb_memory_frames = n.as<int>(); }},
      {"orb_max_hamming", [&](const YAML::Node& n) { c.orb_max_hamming = n.as<int>(); }},
      {"orb_max_ratio", [&](const YAML::Node& n) { c.orb_max_ratio = n.as<double>(); }},
      {"orb_search_px", [&](const YAML::Node& n) { c.orb_search_px = n.as<double>(); }},
      {"orb_refine_px", [&](const YAML::Node& n) { c.orb_refine_px = n.as<double>(); }},
      {"max_features", [&](const YAML::Node& n) { c.max_features = n.as<int>(); }},
      {"grid_cols", [&](const YAML::Node& n) { c.grid_cols = n.as<int>(); }},
      {"grid_rows", [&](const YAML::Node& n) { c.grid_rows = n.as<int>(); }},
      {"min_distance_px", [&](const YAML::Node& n) { c.min_distance_px = n.as<double>(); }},
      {"quality_level", [&](const YAML::Node& n) { c.quality_level = n.as<double>(); }},
      {"min_response", [&](const YAML::Node& n) { c.min_response = n.as<double>(); }},
      {"border_px", [&](const YAML::Node& n) { c.border_px = n.as<int>(); }},
      {"klt_window", [&](const YAML::Node& n) { c.klt_window = n.as<int>(); }},
      {"klt_refine_window", [&](const YAML::Node& n) { c.klt_refine_window = n.as<int>(); }},
      {"klt_refine_min_tracks", [&](const YAML::Node& n) { c.klt_refine_min_tracks = n.as<int>(); }},
      {"klt_levels", [&](const YAML::Node& n) { c.klt_levels = n.as<int>(); }},
      {"klt_iterations", [&](const YAML::Node& n) { c.klt_iterations = n.as<int>(); }},
      {"klt_epsilon", [&](const YAML::Node& n) { c.klt_epsilon = n.as<double>(); }},
      {"fb_threshold_px", [&](const YAML::Node& n) { c.fb_threshold_px = n.as<double>(); }},
      {"min_track_correlation", [&](const YAML::Node& n) { c.min_track_correlation = n.as<double>(); }},
      {"ransac_threshold_px", [&](const YAML::Node& n) { c.ransac_threshold_px = n.as<double>(); }},
      {"ransac_confidence", [&](const YAML::Node& n) { c.ransac_confidence = n.as<double>(); }},
      {"min_flow_for_ransac_px", [&](const YAML::Node& n) { c.min_flow_for_ransac_px = n.as<double>(); }},
      {"max_ransac_reject_ratio", [&](const YAML::Node& n) { c.max_ransac_reject_ratio = n.as<double>(); }},
      {"use_clahe", [&](const YAML::Node& n) { c.use_clahe = n.as<bool>(); }},
      {"ransac_max_iterations", [&](const YAML::Node& n) { c.ransac_max_iterations = n.as<int>(); }},
      {"ransac_method", [&](const YAML::Node& n) { c.ransac_method = n.as<std::string>(); }},
      {"redetect_ratio", [&](const YAML::Node& n) { c.redetect_ratio = n.as<double>(); }},
      {"redetect_max_interval", [&](const YAML::Node& n) { c.redetect_max_interval = n.as<int>(); }},
  };

  YAML::Node root;
  try {
    root = YAML::Load(readTextFile(path));
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(path + " is not valid YAML: " + e.what());
  }
  if (!root.IsMap()) throw std::runtime_error(path + ": expected a map of frontend parameters");
  for (const auto& entry : root) {
    const std::string key = entry.first.as<std::string>();
    const auto field = fields.find(key);
    if (field == fields.end()) throw std::runtime_error(path + ": unknown frontend parameter '" + key + "'");
    try {
      field->second(entry.second);
    } catch (const YAML::Exception&) {
      throw std::runtime_error(path + ": bad value for '" + key + "'");
    }
  }

  if (c.max_features < 1 || c.grid_cols < 1 || c.grid_rows < 1 || c.klt_window < 5 || c.klt_levels < 0 ||
      c.klt_refine_window > c.klt_window || c.klt_refine_window < 0 || (c.klt_refine_window > 0 && c.klt_refine_window < 5) ||
      c.fb_threshold_px <= 0 || c.min_track_correlation < 0 || c.min_track_correlation >= 1 || c.ransac_threshold_px <= 0 ||
      (c.ransac_method != "ransac" && c.ransac_method != "usac") || (c.tracker != "klt" && c.tracker != "orb") ||
      c.orb_features < 1 || c.orb_memory_frames < 0 || c.orb_max_hamming < 0 || c.orb_max_hamming > 256 ||
      c.orb_max_ratio <= 0 || c.orb_max_ratio > 1 || c.orb_search_px <= 0 || c.orb_refine_px <= 0) {
    throw std::runtime_error(path + ": frontend parameter out of range");
  }
  return c;
}

}  // namespace anchora
