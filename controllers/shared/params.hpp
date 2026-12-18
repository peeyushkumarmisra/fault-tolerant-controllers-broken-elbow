/**
 * params.hpp
 * What:  Reads params.yaml for the C++ code.
 * Core:  none
 * Shell: Params::Params (reads the file), Params::number, Params::list
 */
#pragma once

#include <yaml-cpp/yaml.h>

#include <Eigen/Dense>
#include <string>

namespace elbow {

class Params {
  public:
    /**
     * Purpose:    Opens the one file that holds every number.
     * Input:      path to params.yaml.
     * Output:     None.
     * Complexity: O(file size) time and memory.
     * Hazards:    YAML::BadFile if the path is wrong.
     */
    explicit Params(const std::string& path);

    /**
     * Purpose:    One number by its dotted name, e.g. "tunable.smc.boundary".
     * Input:      name.
     * Output:     The value, in the unit its name says.
     * Complexity: O(depth of the name).
     * Hazards:    std::out_of_range if the name is missing. Never guesses a default.
     */
    double number(const std::string& name) const;

    /**
     * Purpose:    A list of numbers, such as one gain per joint.
     * Input:      name. size, how many numbers there must be.
     * Output:     (size,) vector.
     * Complexity: O(size).
     * Hazards:    std::out_of_range if missing, std::length_error if the size is wrong.
     */
    Eigen::VectorXd list(const std::string& name, int size) const;

  private:
    YAML::Node find(const std::string& name) const;

    YAML::Node root_;
};

}  // namespace elbow
