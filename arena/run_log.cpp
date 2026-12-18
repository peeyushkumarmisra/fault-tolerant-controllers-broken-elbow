/**
 * run_log.cpp
 * What:  Writes one Gazebo run in the same files as the quick simulator.
 * Core:  log_header
 * Shell: RunLog::save
 */
#include "arena/run_log.hpp"

#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace elbow {

std::string log_header() {
    std::string out = "time";
    for (const char* kind : {"q", "dq", "q_want", "asked", "given"}) {
        for (const char* joint : {"base", "shoulder", "elbow_pitch", "elbow_side"}) {
            out += std::string(",") + kind + "_" + joint;
        }
    }
    return out + ",elbow_failed,compute_us,compute_worst_us";
}

std::string RunLog::save(const std::string& results, const RunLabel& label) const {
    const std::string last = label.snap.empty() ? "run" : label.snap;
    const auto folder = std::filesystem::path(results) / label.scenario / label.controller / last;
    std::filesystem::create_directories(folder);

    std::ofstream table(folder / "timeseries.csv");
    // enough digits to get the exact number back
    table << std::setprecision(17) << log_header() << "\n";
    for (const LogRow& row : rows_) {
        table << row.time;
        for (const Vec4& four : {row.state.q, row.state.dq, row.wanted, row.asked, row.given}) {
            for (const double value : four) {
                table << "," << value;
            }
        }
        table << "," << (row.elbow_failed ? 1 : 0) << "," << row.compute_us << ","
              << row.compute_worst_us << "\n";
    }

    const std::time_t now = std::time(nullptr);
    const std::string snap = label.snap.empty() ? "null" : "\"" + label.snap + "\"";
    std::ofstream about(folder / "meta.json");
    about << "{\n    \"controller\": \"" << label.controller << "\",\n    \"scenario\": \""
          << label.scenario << "\",\n    \"snap\": " << snap
          << ",\n    \"simulator\": \"gazebo\",\n    \"made\": \""
          << std::put_time(std::localtime(&now), "%Y-%m-%dT%H:%M:%S") << "\"\n}\n";
    // NEGATIVE SPACE
    if (!table || !about) {
        throw std::runtime_error("could not write the run to " + folder.string());
    }
    return folder.string();
}

}  // namespace elbow
