/**
 * bridge.hpp
 * What:  A small C door into the C++ code, so Python can run the same controllers, the same
 *        figure 8 and the same gate. Nothing is written twice.
 * Core:  none
 * Shell: every function; they hold one running arm between calls
 */
#pragma once

extern "C" {

/**
 * Purpose:    Starts one run. Python calls this first.
 * Input:      controller name, or "none" for figure 8 and gate only. params_path. urdf_xml.
 * Output:     A handle, or nullptr if it failed (see elbow_error).
 * Complexity: O(file size).
 * Hazards:    Every handle needs one elbow_close, or memory leaks.
 */
void* elbow_open(const char* controller, const char* params_path, const char* urdf_xml);

/** Purpose: ends a run. Input: handle. Output: none. Complexity: O(1). Hazards: use it once. */
void elbow_close(void* handle);

/** Purpose: why the last call failed. Output: text. Complexity: O(1). Hazards: none. */
const char* elbow_error();

/**
 * Purpose:    Where the arm should be. Fills target with 4 angles, 4 speeds, 4 accelerations.
 * Input:      handle. time s.
 * Output:     target (12,) rad, rad/s, rad/s^2. Returns 0, or -1 if it failed.
 * Complexity: O(1).
 * Hazards:    target must have room for 12 numbers.
 */
int elbow_target(void* handle, double time, double* target);

/**
 * Purpose:    When the elbow dies.
 * Input:      handle. spot: "edge", "crossing" or "centre".
 * Output:     s since the start, or -1 if it failed.
 * Complexity: O(1).
 * Hazards:    None.
 */
double elbow_snap_time(void* handle, const char* spot);

/**
 * Purpose:    Asks the controller for torque.
 * Input:      handle. q (4,) rad. dq (4,) rad/s. time s. failed, 1 after the snap. dt s.
 * Output:     torque (4,) N m. Returns 0, or -1 if it failed.
 * Complexity: O(1).
 * Hazards:    Fails for a handle opened with "none".
 */
int elbow_command(void* handle, const double* q, const double* dq, double time, int failed,
                  double dt, double* torque);

/**
 * Purpose:    The gate, plus the report's outside push when the scenario asks for it.
 * Input:      handle. asked (4,) N m. time s. failed and pushed, 1 or 0.
 * Output:     given (4,) N m from the motors. felt (4,) N m, motors plus push.
 *             Returns 0, or -1 if it failed.
 * Complexity: O(1).
 * Hazards:    Simulate with felt, score with given.
 */
int elbow_gate(void* handle, const double* asked, double time, int failed, int pushed,
               double* given, double* felt);

/** Purpose: column names of a Gazebo log. Output: text. Complexity: O(1). Hazards: none. */
const char* elbow_log_header();
}
