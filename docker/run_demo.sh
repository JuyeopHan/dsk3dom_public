#!/usr/bin/env bash
# Headless DS-K3DOM demo: replay a rosbag through the CUDA mapping node and summarise the map.
set -eo pipefail
# shellcheck disable=SC1091
source /catkin_ws/devel/setup.bash
set -u

METHOD="${METHOD:-ds_k3dom}"
DATASET="${DATASET:-complex}"
DURATION="${DURATION:-20}"
RATE="${RATE:-0.3}"
DATA_DIR="${DSK3DOM_DATA:-/opt/dsk3dom_data}"
OUT_DIR="${OUT_DIR:-$(mktemp -d -t dsk3dom_demo_XXXXXX)}"
export OUT_DIR

if [ ! -f "$DATA_DIR/$DATASET.bag" ]; then
  DATA_DIR="${HOME}/dsk3dom_data"
  /catkin_ws/src/ds_k3dom/docker/fetch_data.sh "$DATA_DIR" "$DATASET"
fi

case "$DATASET" in
  complex)    FRAME=velodyne_left; LIDAR_Z=1.9 ;;
  experiment) FRAME=velodyne;      LIDAR_Z=0   ;;
  *) echo "[demo] unknown DATASET=$DATASET"; exit 2 ;;
esac

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || {
  echo "[demo] no GPU visible: run with --gpus all"; echo "[demo] RESULT: FAIL"; exit 1; }

LOG="$OUT_DIR/roslaunch_${METHOD}_${DATASET}.log"
echo "[demo] method=$METHOD dataset=$DATASET duration=${DURATION}s rate=$RATE out=$OUT_DIR"
roslaunch /catkin_ws/src/ds_k3dom/docker/demo.launch \
    method:="$METHOD" dataset:="$DATASET" duration:="$DURATION" rate_factor:="$RATE" \
    bag_dir:="$DATA_DIR" lidar_frame:="$FRAME" lidar_z:="$LIDAR_Z" out_dir:="$OUT_DIR" \
    2>&1 | tee "$LOG" || true

TIMES=$(grep -o 'it took [0-9.e-]* seconds' "$LOG" | awk '{print $3}' || true)
if [ -n "$TIMES" ]; then
  echo "$TIMES" | awk '{s+=$1; n++} END {printf "[demo] map updates: %d, mean update time %.3f s\n", n, s/n}'
fi
grep -q '\[demo\] RESULT: PASS' "$LOG"
