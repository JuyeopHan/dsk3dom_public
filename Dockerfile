# DS-K3DOM (ICRA 2023): 3-D dynamic occupancy mapping with kernel inference and
# Dempster-Shafer evidential theory. ROS 1 Noetic catkin package with CUDA kernels.
#
# Build (downloads the 153 MB "complex" simulation rosbag from Git LFS into the image):
#     docker build -t osrr/juyeophan__dsk3dom_public:demo .
#     docker build --build-arg CUDA_ARCH=75 ...     # other GPU (default 86 = RTX 30xx)
#
# Run the headless demo (needs an NVIDIA GPU + nvidia-container-toolkit):
#     docker run --rm --gpus all osrr/juyeophan__dsk3dom_public:demo
# It replays complex.bag through ds_k3dom_node (no RViz), and docker/demo_monitor.py
# prints per-frame occupied / dynamic / static cell counts and ends with
#     [demo] RESULT: PASS|FAIL
#
# Options (environment variables of docker/run_demo.sh):
#     METHOD=ds_k3dom|k3dom|dsphdmib    method to run (paper baselines: k3dom, dsphdmib)
#     DATASET=complex|experiment        experiment.bag (260 MB, indoor) is fetched at run time
#     DURATION=<s>                      seconds of the bag to replay (default 20)
#     RATE=<f>                          rosbag play rate (default 0.3, as upstream launch)
#     OUT_DIR=<dir>                     where the summary JSON is written (default: a temp dir)
#     e.g. docker run --rm --gpus all -e METHOD=k3dom osrr/juyeophan__dsk3dom_public:demo
#
# Upstream launch files with RViz (X11 host):
#     xhost +local:docker
#     docker run --rm -it --gpus all -e DISPLAY=$DISPLAY -e NVIDIA_DRIVER_CAPABILITIES=all \
#         -v /tmp/.X11-unix:/tmp/.X11-unix osrr/juyeophan__dsk3dom_public:demo \
#         roslaunch ds_k3dom ds_k3dom_demo.launch bag_dir:=/opt/dsk3dom_data

FROM nvidia/cuda:11.1.1-devel-ubuntu20.04

ARG CUDA_ARCH=86
ARG BUILD_JOBS=3

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=noetic \
    DSK3DOM_DATA=/opt/dsk3dom_data

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ROS Noetic from packages.ros.org (key taken from the rosdistro repository)
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates gnupg lsb-release \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros1.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake python3-catkin-pkg python3-rospkg \
        ros-noetic-ros-base ros-noetic-pcl-ros ros-noetic-tf ros-noetic-tf2-ros \
        ros-noetic-rosbag ros-noetic-nav-msgs ros-noetic-visualization-msgs \
        ros-noetic-geometry-msgs ros-noetic-message-filters ros-noetic-roslaunch ros-noetic-gazebo-msgs \
        libglm-dev libgl1-mesa-dev \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash dsk3dom \
    && mkdir -p /catkin_ws/src "${DSK3DOM_DATA}" \
    && chown -R dsk3dom:dsk3dom /catkin_ws "${DSK3DOM_DATA}"

COPY --chown=dsk3dom:dsk3dom docker/fetch_data.sh /tmp/fetch_data.sh
USER dsk3dom
RUN bash /tmp/fetch_data.sh "${DSK3DOM_DATA}" complex

COPY --chown=dsk3dom:dsk3dom . /catkin_ws/src/ds_k3dom
WORKDIR /catkin_ws
# CMakeLists.txt hard-codes /usr/local/cuda/bin/nvcc (present in this base image);
# CMake 3.16 has no CMAKE_CUDA_ARCHITECTURES, so pass -gencode explicitly.
RUN source /opt/ros/noetic/setup.bash \
    && catkin_make -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CUDA_FLAGS="-gencode arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH} -gencode arch=compute_${CUDA_ARCH},code=compute_${CUDA_ARCH}" \
         -j"${BUILD_JOBS}" \
    && chmod +x src/ds_k3dom/docker/*.sh src/ds_k3dom/docker/*.py

CMD ["/catkin_ws/src/ds_k3dom/docker/run_demo.sh"]
