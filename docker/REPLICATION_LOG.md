---
venue: ICRA
year: 2023
repo: JuyeopHan__dsk3dom_public
url: https://github.com/JuyeopHan/dsk3dom_public
commit: 4e35c46
paper: "DS-K3DOM: 3-D Dynamic Occupancy Mapping with Kernel Inference and Dempster-Shafer Evidential Theory"
languages: C++, CUDA
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo.launch, docker/demo_monitor.py, docker/fetch_data.sh
base_image: nvidia/cuda:11.1.1-devel-ubuntu20.04 (+ ROS Noetic from packages.ros.org)
gpu_required: "yes"
data: downloaded (Git LFS rosbags complex.bag 153 MB baked into image; experiment.bag 260 MB fetched on demand)
demo: headless replay of the simulation rosbag through the CUDA ds_k3dom_node; monitor counts occupied/dynamic/static cells per map frame and scores dynamic cells against Gazebo ground truth
run_command: docker build -t osrr/juyeophan__dsk3dom_public:demo . && docker run --rm --gpus all osrr/juyeophan__dsk3dom_public:demo
result: partial
result_detail: "complex sim bag, 20 s: 198 map frames, 57 ms/update on RTX 3090, moving objects detected as dynamic 96.4% (K3DOM 61.3%, DS-PHD/MIB 94.3% at 8.3% vs 22.9% precision); indoor experiment bag 148 frames PASS"
fixes: Git LFS bags are pointers in the clone, fetched via the LFS batch API (sha256 checked); CMake 3.16 has no CUDA_ARCHITECTURES so -gencode passed via CMAKE_CUDA_FLAGS; RViz-free launch added with a bag duration limit and a self-terminating monitor
image_size: 9 GB
build_minutes: 5
work_minutes: 70
date: "2026-12-13"
---

## Summary

DS-K3DOM is a ROS 1 catkin package that runs 3-D dynamic occupancy mapping on the GPU. It
combines a particle filter with kernel inference of Dempster-Shafer masses. The repository
also contains the paper's two baselines, K3DOM and DS-PHD/MIB. It built unchanged in a CUDA
11.1 + ROS Noetic image. All three nodes ran on the RTX 3090 with the authors' simulation
rosbag, and DS-K3DOM also ran on their indoor experiment rosbag.

The upstream demo only shows the map in RViz. So the replication adds a headless launch
and a monitor. The monitor counts occupied, dynamic and static cells in every published map.
The simulation bag also records Gazebo model poses. The monitor uses them to score the
dynamic cells against the objects that are really moving (2 cars and 1 human):

| method (complex bag, 20 s at rate 0.3) | map frames | mean update | moving objects detected | dynamic cells near a moving object |
|---|---|---|---|---|
| DS-K3DOM (paper) | 198 | 0.057 s | 449/466 (96.4 %) | 22.9 % |
| K3DOM (baseline) | 198 | 0.036 s | 288/470 (61.3 %) | 69.0 % (few cells, max 182) |
| DS-PHD/MIB (baseline) | 198 | 0.027 s | 444/471 (94.3 %) | 8.3 % (about 85 % of all its cells are dynamic) |

This matches the paper's qualitative claim. DS-K3DOM finds moving objects much more
reliably than K3DOM, and it labels static structure as dynamic much less often than
DS-PHD/MIB. The paper's own quantitative tables were not recomputed (see Limitations).

## Repository

- Catkin package `ds_k3dom`. It has three CUDA nodes (`ds_k3dom_node`, `k3dom_node`,
  `dsphdmib_node`) and `tf2pose_node`. The configs are in `config/<method>.yaml` and
  `config/<dataset>.yaml`.
- Inputs are `/velodyne_points` and `/pose`, matched by ApproximateTime. The output is
  `/occupied_cells_vis_array`, a MarkerArray whose colour encodes the pignistic
  probabilities: g = static, b = dynamic.
- `data/complex.bag` (Gazebo simulation, 30 s) and `data/experiment.bag` (indoor Velodyne,
  37 s) are stored in Git LFS. A plain clone only gets 134-byte pointer files.
- There are no upstream Docker files and no tests.

## Steps

1. Read the README, CMakeLists, launch files and nodes. `CMakeLists.txt` hard-codes
   `/usr/local/cuda/bin/nvcc` and needs catkin, pcl_ros, GLM and OpenGL.
2. Found that `data/*.bag` are LFS pointers (`version https://git-lfs.github.com/spec/v1`,
   sizes 153491521 and 259736988). Wrote `docker/fetch_data.sh`. It asks GitHub's LFS batch
   API for the download URL, then downloads and checks the sha256. Both bags downloaded
   fine (about 1.5 min).
3. Wrote the `Dockerfile`. It starts from `nvidia/cuda:11.1.1-devel-ubuntu20.04` (so
   `/usr/local/cuda` exists for the hard-coded path) and adds ROS Noetic from apt with the
   current rosdistro key. complex.bag is fetched at build time. `catkin_make -j3` passes
   `-gencode arch=compute_86,code=sm_86` through `CMAKE_CUDA_FLAGS`, because CMake 3.16
   does not know `CMAKE_CUDA_ARCHITECTURES`. The architecture is the build arg `CUDA_ARCH`.
   The image runs as the non-root user `dsk3dom`. The first build succeeded (apt 142 s,
   CUDA/C++ compile 64 s, only warnings).
4. Wrote `docker/demo.launch`. It is the upstream `ds_k3dom_demo.launch` without RViz, with
   `rosbag play -u <duration>`, and with a required `demo_monitor.py` node. The monitor
   prints one line per map frame and ends the launch once no maps have arrived for 20 s.
   Wrote `docker/run_demo.sh` (env `METHOD`, `DATASET`, `DURATION`, `RATE`, `OUT_DIR`). It
   prints the mean "it took X seconds" update time and exits non-zero unless
   `[demo] RESULT: PASS`.
5. First GPU run (DS-K3DOM, complex, 20 s): 198 frames, about 3000 dynamic cells out of
   about 54 000 occupied cells, PASS. Ran the K3DOM and DS-PHD/MIB baselines for 10 s each,
   and DS-K3DOM on `experiment.bag` (15 s, mounted from a host directory). All passed.
6. Added ground-truth scoring from `/gazebo/model_states` (needs `ros-noetic-gazebo-msgs`).
   The first attempt used `twist` and found 0 moving models, because the simulation moves
   models kinematically and twist stays 0. Switched to speed from position differences
   over at least 0.2 s of sim time. Then car_0, car_1 and human_0 were found as moving.
   Reran all three methods for 20 s (table above). I removed the intermediate images I had
   built by ID.

Resources: every container ran with `--cpus=3`, and the build used `-j3` (build arg
`BUILD_JOBS=3`). GPU: before each GPU run, `nvidia-smi` showed no other process and
30–37 °C. There were 7 short GPU runs (about 2 min each, peak 37 °C). Runs that only
inspected bags used `-e NVIDIA_VISIBLE_DEVICES=void`. ROS 1 is used, so `ROS_DOMAIN_ID=53`
has no effect. Each container starts its own roscore inside its own network namespace, on
`ROS_MASTER_URI=http://localhost:11353`.

## Result

DS-K3DOM, default `docker run`:

```
[demo] method=ds_k3dom dataset=complex duration=20s rate=0.3 out=/tmp/dsk3dom_demo_uSsLND
[demo] frame   0  t=0.30  occupied= 12970  dynamic=    0  static= 12970
[demo] frame   2  t=0.50  occupied= 14135  dynamic=  422  static= 13713  dyn_near_moving=   34  moving_detected=0/1
[demo] frame  50  t=5.30  occupied= 31558  dynamic= 1270  static= 30288  dyn_near_moving=  307  moving_detected=3/3
[demo] frame 100  t=10.30  occupied= 47920  dynamic= 2767  static= 45153  dyn_near_moving=  546  moving_detected=3/3
[demo] frame 150  t=15.30  occupied= 54674  dynamic= 2090  static= 52584  dyn_near_moving=  280  moving_detected=3/3
[demo] ground truth: 196 frames, dynamic cells near moving models 22.9%, moving models detected 449/466 (96.4%)
[demo] method=ds_k3dom dataset=complex map_frames=198 max_occupied=59778 frames_with_dynamic=196 max_dynamic=3123
[demo] RESULT: PASS
[demo] map updates: 197, mean update time 0.057 s
```

Baselines (`-e METHOD=k3dom` / `-e METHOD=dsphdmib`):

```
[demo] ground truth: 196 frames, dynamic cells near moving models 69.0%, moving models detected 288/470 (61.3%)
[demo] method=k3dom dataset=complex map_frames=198 max_occupied=33759 frames_with_dynamic=165 max_dynamic=182
[demo] ground truth: 196 frames, dynamic cells near moving models 8.3%, moving models detected 444/471 (94.3%)
[demo] method=dsphdmib dataset=complex map_frames=198 max_occupied=4827 frames_with_dynamic=197 max_dynamic=4144
```

Indoor experiment bag (`-e DATASET=experiment -e DURATION=15`):

```
[demo] method=ds_k3dom dataset=experiment map_frames=148 max_occupied=11047 frames_with_dynamic=144 max_dynamic=37
[demo] RESULT: PASS
[demo] map updates: 147, mean update time 0.035 s
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/JuyeopHan__dsk3dom_public.git
cd JuyeopHan__dsk3dom_public
docker build -t osrr/juyeophan__dsk3dom_public:demo .          # add --build-arg CUDA_ARCH=75 etc. for other GPUs
docker run --rm --gpus all osrr/juyeophan__dsk3dom_public:demo  # DS-K3DOM on complex.bag
docker run --rm --gpus all -e METHOD=k3dom osrr/juyeophan__dsk3dom_public:demo
docker run --rm --gpus all -e METHOD=dsphdmib osrr/juyeophan__dsk3dom_public:demo
# indoor bag: fetched into the container at run time, or pre-fetched and mounted
docker/fetch_data.sh <data>
docker run --rm --gpus all -e DATASET=experiment -e DURATION=15 -e DSK3DOM_DATA=/bags \
    -v <data>:/bags:ro osrr/juyeophan__dsk3dom_public:demo
```

To use the upstream launch files with RViz, see the Dockerfile header (X11, `NVIDIA_DRIVER_CAPABILITIES=all`).

## Limitations / notes

- The paper's quantitative evaluation was not recomputed. The repo ships no evaluation
  script or ground-truth maps (`do_eval` only publishes `/map_data`). The ground-truth
  score here is my own simple proxy: dynamic cells within 2.5 m (xy) of a model that moves
  faster than 0.2 m/s, and moving models within 15 m with at least 3 dynamic cells nearby.
  It only supports the paper's claim qualitatively.
- The "Pedestrian" actor in the world never changes pose in `/gazebo/model_states`. If it
  walks (Gazebo actor), its dynamic cells are counted as "not near a moving model", so the
  DS-K3DOM precision is a lower bound.
- For DS-PHD/MIB the upstream colouring is speed-based (b = min(speed/1 m/s, 1)), so
  "dynamic" for that method means mean speed > 0.5 m/s, not a mass comparison.
- GPU only: everything runs as CUDA kernels and there is no CPU path. The image is 9 GB
  because of the CUDA devel base.
- `DURATION` limits the bag replay (default 20 s of 30 s). The full bag works too
  (`-e DURATION=30`).
- `.dockerignore` keeps `.git` out of the build context.

## Reviewer note (2026-12-13)

Downgraded from success to partial. The code builds unchanged and runs on the authors' bags, and the ordering of the methods agrees with the paper qualitatively: DS-K3DOM detects more moving objects than K3DOM and marks fewer static cells dynamic than DS-PHD/MIB. But the paper's evaluation numbers were not recomputed. The repository has no evaluation script or ground-truth maps, and the 96.4 % / 61.3 % / 94.3 % figures come from our own check against Gazebo model poses, not the paper's metric.
