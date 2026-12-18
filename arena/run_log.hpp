/**
 * run_log.hpp
 * What:  Writes one Gazebo run in the same files as the quick simulator, so one scoreboard
 *        can read both.
 * Core:  log_header
 * Shell: RunLog::save (writes files)
 */
#pragma once

#include <string>
#include <vector>

#include "controllers/shared/types.hpp"

namespace elbow {

/** One line of the log. */
struct LogRow {
    double time = 0.0;  // s
    ArmState state;
    Vec4 wanted = Vec4::Zero();  // rad
    Vec4 asked = Vec4::Zero();   // N m
    Vec4 given = Vec4::Zero();   // N m
    bool elbow_failed = false;
    double compute_us = 0.0;
    double compute_worst_us = 0.0;
};

/** What this run was. */
struct RunLabel {
    std::string controller;
    std::string scenario;
    std::string snap;  // empty when the elbow never dies
};

/**
 * Purpose:    Column names. Must equal COLUMNS in quick_sim.py; a test compares them.
 * Input:      None.
 * Output:     Names, joined by commas.
 * Complexity: O(1).
 * Hazards:    None.
 */
std::string log_header();

class RunLog {
  public:
    /** Purpose: keeps one row. Input: row. Output: none. Complexity: O(1). Hazards: none. */
    void add(const LogRow& row) { rows_.push_back(row); }

    /**
     * Purpose:    Writes timeseries.csv and meta.json.
     * Input:      results, the results folder. label, what this run was.
     * Output:     The run's folder.
     * Complexity: O(rows).
     * Hazards:    Overwrites an older run of the same case. std::runtime_error if it can't write.
     */
    std::string save(const std::string& results, const RunLabel& label) const;

  private:
    std::vector<LogRow> rows_;
};

}  // namespace elbow
