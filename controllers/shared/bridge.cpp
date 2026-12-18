/**
 * bridge.cpp
 * What:  A small C door into the C++ code, so Python can run the same controllers.
 * Core:  none
 * Shell: every function
 */
#include "controllers/shared/bridge.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "arena/figure8.hpp"
#include "arena/gate.hpp"
#include "arena/run_log.hpp"
#include "controllers/shared/controller.hpp"

namespace {

struct Run {
    elbow::Figure8 figure8;
    elbow::Push push;
    double limit;
    std::optional<elbow::Pilot> pilot;
};

thread_local std::string last_error;

// C can't catch C++ errors, so turn them into a return value and a message
template <typename Work, typename Failed>
auto guarded(Work work, Failed failed) -> decltype(work()) {
    try {
        return work();
    } catch (const std::exception& error) {
        last_error = error.what();
        return failed;
    }
}

Run& run(void* handle) {
    // CONTRACT
    if (handle == nullptr) {
        throw std::invalid_argument("this run is not open");
    }
    return *static_cast<Run*>(handle);
}

}  // namespace

void* elbow_open(const char* controller, const char* params_path, const char* urdf_xml) {
    return guarded(
        [&]() -> void* {
            const elbow::Params params(params_path);
            auto out = std::make_unique<Run>(Run{elbow::Figure8(params),
                                                 elbow::Push(params),
                                                 params.number("fixed.arm.max_torque_nm"),
                                                 {}});
            const std::string name(controller);
            if (name != "none") {
                auto model = std::make_shared<const elbow::ArmModel>(
                    urdf_xml, params.number("fixed.arm.gravity_m_s2"));
                out->pilot.emplace(elbow::make_controller(name, model, params),
                                   elbow::RescuePath(params));
            }
            return out.release();
        },
        static_cast<void*>(nullptr));
}

const char* elbow_log_header() {
    static const std::string header = elbow::log_header();
    return header.c_str();
}

void elbow_close(void* handle) { delete static_cast<Run*>(handle); }

const char* elbow_error() { return last_error.c_str(); }

int elbow_target(void* handle, double time, double* target) {
    return guarded(
        [&] {
            const elbow::Target goal = run(handle).figure8.at(time);
            Eigen::Map<Eigen::Matrix<double, 4, 3>> out(target);
            out << goal.q, goal.dq, goal.ddq;
            return 0;
        },
        -1);
}

double elbow_snap_time(void* handle, const char* spot) {
    return guarded([&] { return run(handle).figure8.snap_time(spot); }, -1.0);
}

int elbow_command(void* handle, const double* q, const double* dq, double time, int failed,
                  double dt, double* torque) {
    return guarded(
        [&] {
            Run& now = run(handle);
            // CONTRACT
            if (!now.pilot) {
                throw std::logic_error("this run was opened without a controller");
            }
            const elbow::ArmState state{Eigen::Map<const elbow::Vec4>(q),
                                        Eigen::Map<const elbow::Vec4>(dq)};
            Eigen::Map<elbow::Vec4>(torque, 4) =
                now.pilot->command(state, now.figure8.at(time), failed != 0, dt);
            return 0;
        },
        -1);
}

int elbow_gate(void* handle, const double* asked, double time, int failed, int pushed,
               double* given, double* felt) {
    return guarded(
        [&] {
            const Run& now = run(handle);
            const elbow::Vec4 out =
                elbow::apply_gate(Eigen::Map<const elbow::Vec4>(asked), now.limit, failed != 0);
            Eigen::Map<elbow::Vec4>(given, 4) = out;
            Eigen::Map<elbow::Vec4>(felt, 4) = out;
            if (pushed != 0) {
                Eigen::Map<elbow::Vec4>(felt, 4) += elbow::report_push(now.push, time);
            }
            return 0;
        },
        -1);
}
