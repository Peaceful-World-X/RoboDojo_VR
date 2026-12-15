#include "controller_snapshot.h"
#include <cstdlib>
#include <iostream>

void check(bool condition, const char* name) {
    if (!condition) { std::cerr << name << '\n'; std::exit(1); }
}

int main() {
    using nlohmann::json;
    auto good = parseControllerSnapshot(json{{"pose", "1,2,3,0,0,0,1"}, {"trigger", 0.3}, {"grip", 0.9}});
    check(good.valid && good.poseValid && !good.trackingValid.has_value(), "valid pose, unknown tracking");
    check(good.pose[0] == 1 && good.pose[6] == 1 && good.trigger == 0.3, "pose order and analog");
    for (const char* pose : {"1,2,3", "1,2,3,0,0,0,1,9", "1,2,3,0,0,0,1,", "1,2,3,0,0,0,0", "nan,2,3,0,0,0,1", "inf,2,3,0,0,0,1", "1x,2,3,0,0,0,1", "1,2,3,0,0,0,99"}) {
        check(!parseControllerSnapshot(json{{"pose", pose}}).valid, pose);
    }
    check(!parseControllerSnapshot(json::object()).valid, "missing pose");
    check(!parseControllerSnapshot(json{{"pose", 7}}).valid, "pose type");
    check(!parseControllerSnapshot(json{{"pose", "1,2,3,0,0,0,1"}, {"trigger", 2}}).valid, "analog range");
    check(!parseControllerSnapshot(json{{"pose", "1,2,3,0,0,0,1"}, {"menuButton", "true"}}).valid, "button type");
    auto lost = parseControllerSnapshot(json{{"pose", "1,2,3,0,0,0,1"}, {"trackingValid", false}});
    check(lost.poseValid && !lost.valid && lost.trackingValid == false, "explicit tracking loss");
    auto normalized = parseControllerSnapshot(json{{"pose", "1,2,3,0,0,0,0.8"}});
    check(normalized.valid && normalized.pose[6] == 1, "normalized quaternion");
    std::cout << "Controller parser cases passed\n";
}
