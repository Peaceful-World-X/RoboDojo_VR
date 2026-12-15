#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <sstream>
#include <string>
#include <nlohmann/json.hpp>

struct ControllerStateSnapshot {
    bool valid = false;
    bool poseValid = false;
    std::optional<bool> trackingValid;
    std::array<double, 7> pose{};
    double trigger = 0.0;
    double grip = 0.0;
    std::array<double, 2> axis{};
    bool menu = false;
    bool axisClick = false;
    bool primary = false;
    bool secondary = false;
};

inline bool parseControllerPose(const std::string& text, std::array<double, 7>& pose) {
    std::stringstream stream(text);
    std::string token;
    std::size_t index = 0;
    try {
        while (std::getline(stream, token, ',')) {
            if (index == pose.size() || token.empty()) return false;
            std::size_t consumed = 0;
            double value = std::stod(token, &consumed);
            if (token.find_first_not_of(" \t\r\n", consumed) != std::string::npos || !std::isfinite(value)) return false;
            pose[index++] = value;
        }
    } catch (const std::exception&) {
        return false;
    }
    if (index != pose.size() || text.empty() || text.back() == ',') return false;
    const double norm = std::hypot(std::hypot(pose[3], pose[4]), std::hypot(pose[5], pose[6]));
    if (!std::isfinite(norm) || norm < 0.5 || norm > 1.5) return false;
    for (std::size_t i = 3; i < pose.size(); ++i) pose[i] /= norm;
    return true;
}

inline ControllerStateSnapshot parseControllerSnapshot(const nlohmann::json& controller) {
    ControllerStateSnapshot state;
    if (!controller.is_object()) return state;
    bool controlsValid = true;
    try {
        if (controller.contains("pose") && controller["pose"].is_string()) {
            state.poseValid = parseControllerPose(controller["pose"].get<std::string>(), state.pose);
        }
        auto analog = [&](const char* key, double minimum, double maximum) {
            double value = 0.0;
            if (controller.contains(key)) {
                if (!controller[key].is_number()) controlsValid = false;
                else value = controller[key].get<double>();
            }
            if (!std::isfinite(value) || value < minimum || value > maximum) {
                controlsValid = false;
                return 0.0;
            }
            return value;
        };
        auto button = [&](const char* key) {
            if (!controller.contains(key)) return false;
            if (!controller[key].is_boolean()) { controlsValid = false; return false; }
            return controller[key].get<bool>();
        };
        state.trigger = analog("trigger", 0.0, 1.0);
        state.grip = analog("grip", 0.0, 1.0);
        state.axis = {analog("axisX", -1.0, 1.0), analog("axisY", -1.0, 1.0)};
        state.menu = button("menuButton");
        state.axisClick = button("axisClick");
        state.primary = button("primaryButton");
        state.secondary = button("secondaryButton");
        // Only explicit device flags are interpreted; no pose/object heuristic.
        const char* trackingKey = controller.contains("trackingValid") ? "trackingValid" : "tracking_valid";
        if (controller.contains(trackingKey) && !controller[trackingKey].is_null()) {
            if (controller[trackingKey].is_boolean()) state.trackingValid = controller[trackingKey].get<bool>();
            else controlsValid = false;
        }
    } catch (const nlohmann::json::exception&) {
        controlsValid = false;
    }
    state.valid = state.poseValid && controlsValid && state.trackingValid != false;
    if (!state.poseValid) state.pose = {};
    return state;
}
