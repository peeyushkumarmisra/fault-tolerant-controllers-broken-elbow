# Dockerfile: builds this project's Ubuntu 24.04 + ROS 2 Jazzy dev environment.
# Container and image names aren't set here: see devcontainer.json, or compose.yaml for
# projects with several containers.

# --- Baseline ---
# :ST: ROS 2 Jazzy (ros-base) on Ubuntu 24.04 Noble; the tag pins both
FROM ros:jazzy-ros-base-noble

# :ST: apt never stops to ask questions during the build
ARG DEBIAN_FRONTEND=noninteractive

# :ST: Ubuntu 24.04 images ship user "ubuntu" (UID 1000), same as your WSL user
ARG DEV_USER=ubuntu

# :ST: C++ build and lint tools, ROS dev tools, Git LFS, sim health-check tools (glxinfo, file)
RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo git git-lfs curl file less \
        build-essential cmake gdb \
        clang-format clang-tidy \
        python3-pip \
        ros-dev-tools \
        mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# :ST: passwordless sudo, so rosdep and apt work as the normal user
RUN echo "${DEV_USER} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${DEV_USER} \
    && chmod 0440 /etc/sudoers.d/${DEV_USER}

# :ST: pip installs into /opt/pyuser, beside Ubuntu's own Python packages, never over them
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_USER=1 \
    PYTHONUSERBASE=/opt/pyuser \
    PATH=/opt/pyuser/bin:${PATH}

# :ST: copy only the pin list, so code edits never force a full rebuild
COPY requirements.txt /tmp/requirements.txt

# :ST: install the pinned Python packages; the dev user can add more later
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && chown -R ${DEV_USER}:${DEV_USER} /opt/pyuser

# :ST: every new terminal has ROS 2 ready
RUN echo "source /opt/ros/jazzy/setup.bash" >> /home/${DEV_USER}/.bashrc \
    && chown ${DEV_USER}:${DEV_USER} /home/${DEV_USER}/.bashrc

# --- Project additions ---

# :SP: the project sits on the Windows drive, so its files belong to another user; without this
# Git refuses to work in the folder and the commit hook can't install
RUN git config --system --add safe.directory '*'

# :SP: the template's PIP_USER=1 stops pre-commit from installing its hooks, so every commit
# would fail. Emptied here, after the install above; pip still falls back to /opt/pyuser
ENV PIP_USER=

# :SP: Gazebo Harmonic with its ROS bridge, joint motors inside Gazebo, and the arm model tools.
# Pinocchio works out the 4-joint arm's equations, Eigen does the matrix maths, yaml-cpp reads
# params.yaml
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ros-gz \
        ros-jazzy-gz-ros2-control \
        ros-jazzy-ros2-control \
        ros-jazzy-ros2-controllers \
        ros-jazzy-xacro \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-joint-state-publisher-gui \
        ros-jazzy-rviz2 \
        ros-jazzy-pinocchio \
        libeigen3-dev \
        libyaml-cpp-dev \
    && rm -rf /var/lib/apt/lists/*

# :SP: Docker is slow on Windows folders, so colcon builds inside the container instead.
# /opt/colcon disappears with the container; "colcon build" makes it again
ENV COLCON_DEFAULTS_FILE=/opt/colcon/defaults.yaml \
    COLCON_LOG_PATH=/opt/colcon/log
RUN mkdir -p /opt/colcon \
    && printf '%s\n' \
        'build: {build-base: /opt/colcon/build, install-base: /opt/colcon/install, symlink-install: true}' \
        'test: {build-base: /opt/colcon/build, install-base: /opt/colcon/install}' \
        'test-result: {test-result-base: /opt/colcon/build}' \
        > /opt/colcon/defaults.yaml \
    && chown -R ${DEV_USER}:${DEV_USER} /opt/colcon

# :SP: every new terminal also finds this project's own packages, once they are built
RUN echo "[ ! -f /opt/colcon/install/setup.bash ] || source /opt/colcon/install/setup.bash" \
        >> /home/${DEV_USER}/.bashrc
