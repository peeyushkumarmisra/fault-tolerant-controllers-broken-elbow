# CMakeLists.txt: builds the controllers, the ROS 2 nodes and the tests.
# Without ROS 2 it still builds the controllers and their tests, but skips the nodes.
cmake_minimum_required(VERSION 3.22)
project(broken_elbow LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

# --- Dependencies ---
find_package(ament_cmake QUIET)
find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(yaml-cpp REQUIRED)

# --- Controllers: one shared library, used by the nodes, the tests and the quick simulator ---
add_library(broken_elbow SHARED
    arena/figure8.cpp
    arena/gate.cpp
    arena/run_log.cpp
    controllers/shared/arm_model.cpp
    controllers/shared/bridge.cpp
    controllers/shared/controller.cpp
    controllers/shared/flat_arm.cpp
    controllers/shared/params.cpp
    controllers/shared/rescue_path.cpp
    controllers/shared/riccati.cpp
    controllers/adaptive/adaptive.cpp
    controllers/backstepping/backstepping.cpp
    controllers/computed_torque/computed_torque.cpp
    controllers/h_infinity/h_infinity.cpp
    controllers/lqr/lqr.cpp
    controllers/lqr/planned_pull.cpp
    controllers/nn_smc/nn_smc.cpp
    controllers/pid/pid.cpp
    controllers/smc/smc.cpp
    controllers/smc/whip.cpp
)
target_include_directories(broken_elbow PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(broken_elbow PUBLIC Eigen3::Eigen pinocchio::pinocchio yaml-cpp::yaml-cpp)

# --- Tests: each one sits beside the code it checks ---
include(CTest)
if(BUILD_TESTING)
    # the same arm that Gazebo shows, once normal and once with the hidden weight
    find_program(XACRO xacro REQUIRED)
    set(arm_xacro ${CMAKE_CURRENT_SOURCE_DIR}/arena/arm.urdf.xacro)
    set(arm_urdf ${CMAKE_CURRENT_BINARY_DIR}/arm.urdf)
    set(heavy_urdf ${CMAKE_CURRENT_BINARY_DIR}/heavy_arm.urdf)
    add_custom_command(
        OUTPUT ${arm_urdf} ${heavy_urdf}
        COMMAND ${XACRO} ${arm_xacro} > ${arm_urdf}
        COMMAND ${XACRO} ${arm_xacro} heavy:=true > ${heavy_urdf}
        DEPENDS ${arm_xacro} ${CMAKE_CURRENT_SOURCE_DIR}/params.yaml
        VERBATIM
    )
    add_custom_target(test_arms DEPENDS ${arm_urdf} ${heavy_urdf})

    set(test_names
        arena/test_arena
        controllers/shared/test_shared
        controllers/adaptive/test_adaptive
        controllers/backstepping/test_backstepping
        controllers/computed_torque/test_computed_torque
        controllers/h_infinity/test_h_infinity
        controllers/lqr/test_lqr
        controllers/nn_smc/test_nn_smc
        controllers/pid/test_pid
        controllers/smc/test_smc
    )
    if(ament_cmake_FOUND)
        find_package(ament_cmake_gtest REQUIRED)
    else()
        find_package(GTest REQUIRED)
        enable_testing()
    endif()
    foreach(test_path ${test_names})
        get_filename_component(test_name ${test_path} NAME)
        if(ament_cmake_FOUND)
            ament_add_gtest(${test_name} ${test_path}.cpp)
            target_link_libraries(${test_name} broken_elbow)
        else()
            add_executable(${test_name} ${test_path}.cpp)
            target_link_libraries(${test_name} broken_elbow GTest::gtest_main)
            add_test(NAME ${test_name} COMMAND ${test_name})
        endif()
        add_dependencies(${test_name} test_arms)
        target_compile_definitions(${test_name} PRIVATE
            PARAMS_FILE="${CMAKE_CURRENT_SOURCE_DIR}/params.yaml"
            ARM_URDF="${arm_urdf}"
            HEAVY_URDF="${heavy_urdf}"
        )
    endforeach()
endif()

# --- ROS 2 nodes and files ---
if(ament_cmake_FOUND)
    find_package(rclcpp REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package(std_msgs REQUIRED)
    find_package(trajectory_msgs REQUIRED)

    add_executable(controller_node controllers/shared/controller_node.cpp)
    ament_target_dependencies(controller_node rclcpp sensor_msgs std_msgs trajectory_msgs)
    target_link_libraries(controller_node broken_elbow)

    add_executable(referee_node arena/referee_node.cpp)
    ament_target_dependencies(referee_node rclcpp sensor_msgs std_msgs trajectory_msgs)
    target_link_libraries(referee_node broken_elbow)

    install(TARGETS broken_elbow LIBRARY DESTINATION lib)
    install(TARGETS controller_node referee_node DESTINATION lib/${PROJECT_NAME})
    install(PROGRAMS controllers/shared/python_node.py DESTINATION lib/${PROJECT_NAME})
    install(
        FILES
            arena/arm.urdf.xacro
            arena/arena.sdf.xacro
            arena/motors.yaml
            arena/demo.launch.py
        DESTINATION share/${PROJECT_NAME}/arena
    )
    install(FILES params.yaml DESTINATION share/${PROJECT_NAME})
    ament_package()
endif()
