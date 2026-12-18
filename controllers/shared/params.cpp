/**
 * params.cpp
 * What:  Reads params.yaml for the C++ code.
 * Core:  none
 * Shell: everything here reads the loaded file
 */
#include "controllers/shared/params.hpp"

#include <sstream>
#include <stdexcept>

namespace elbow {

Params::Params(const std::string& path) : root_(YAML::LoadFile(path)) {}

YAML::Node Params::find(const std::string& name) const {
    YAML::Node node = YAML::Clone(root_);
    std::stringstream parts(name);
    std::string part;
    while (std::getline(parts, part, '.')) {
        // CONTRACT
        if (!node.IsMap() || !node[part]) {
            throw std::out_of_range("params.yaml has no '" + name + "'");
        }
        node.reset(node[part]);
    }
    return node;
}

double Params::number(const std::string& name) const { return find(name).as<double>(); }

Eigen::VectorXd Params::list(const std::string& name, int size) const {
    const auto values = find(name).as<std::vector<double>>();
    // CONTRACT
    if (static_cast<int>(values.size()) != size) {
        throw std::length_error("'" + name + "' needs " + std::to_string(size) + " numbers");
    }
    return Eigen::Map<const Eigen::VectorXd>(values.data(), size);
}

}  // namespace elbow
