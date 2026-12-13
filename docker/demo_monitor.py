#!/usr/bin/env python3
"""Headless check of the DS-K3DOM map output.

Subscribes to the occupied-cell MarkerArray published by the mapping node.
With map_vis_mode 0 each cell's colour is (r=0, g=pignistic static, b=pignistic dynamic),
so a cell is counted as dynamic when b > g. Prints one line per map frame and, once the
bag replay has stopped producing maps for idle_timeout wall seconds, a summary and
"[demo] RESULT: PASS|FAIL". The summary is also written as JSON to out_dir.

If the bag carries Gazebo ground truth (/gazebo/model_states, simulation bags), each frame
is also scored against the models that are moving at that time (speed estimated from
position differences > min_speed, sensor excluded): "precision" = share of dynamic
cells within gt_radius (xy) of a moving model, "detected" = moving models within
gt_range of the sensor that have at least gt_min_cells dynamic cells within gt_radius.
"""
import json
import os
import tempfile
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import MarkerArray

try:
    from gazebo_msgs.msg import ModelStates
except ImportError:  # ground-truth scoring is optional
    ModelStates = None


class Monitor:
    def __init__(self):
        self.method = rospy.get_param("~method", "ds_k3dom")
        self.dataset = rospy.get_param("~dataset", "complex")
        self.idle_timeout = float(rospy.get_param("~idle_timeout", 20.0))
        self.min_frames = int(rospy.get_param("~min_frames", 5))
        self.out_dir = rospy.get_param("~out_dir", "") or os.environ.get("OUT_DIR", "")
        self.gt_radius = float(rospy.get_param("~gt_radius", 2.5))
        self.gt_range = float(rospy.get_param("~gt_range", 15.0))
        self.gt_min_cells = int(rospy.get_param("~gt_min_cells", 3))
        self.min_speed = float(rospy.get_param("~min_speed", 0.2))
        self.sensor_model = rospy.get_param("~sensor_model", "my_lidar")
        self.moving = None  # list of (name, x, y) or None when no ground truth
        self.sensor_xy = None
        self.gt_prev = None
        self.frames = []
        self.lock = threading.Lock()
        self.last_wall = None
        self.start_wall = time.monotonic()
        rospy.Subscriber("/occupied_cells_vis_array", MarkerArray, self.cb, queue_size=10)
        rospy.Subscriber("/pose", PoseStamped, self.pose_cb, queue_size=10)
        if ModelStates is not None:
            rospy.Subscriber("/gazebo/model_states", ModelStates, self.gt_cb, queue_size=1)

    def pose_cb(self, msg):
        self.sensor_xy = (msg.pose.position.x, msg.pose.position.y)

    def gt_cb(self, msg):
        # Models are moved kinematically in the simulation (twist stays 0), so the speed is
        # estimated from position differences over at least 0.2 s of simulated time.
        now = rospy.get_time()
        if self.gt_prev is not None and now - self.gt_prev[0] < 0.2:
            return
        positions = {name: (pose.position.x, pose.position.y)
                     for name, pose in zip(msg.name, msg.pose)}
        if self.gt_prev is not None and now > self.gt_prev[0]:
            dt = now - self.gt_prev[0]
            moving = []
            for name, (x, y) in positions.items():
                old = self.gt_prev[1].get(name)
                if name == self.sensor_model or old is None:
                    continue
                if ((x - old[0]) ** 2 + (y - old[1]) ** 2) ** 0.5 / dt > self.min_speed:
                    moving.append((name, x, y))
            self.moving = moving
        self.gt_prev = (now, positions)

    def score(self, dyn_pts):
        """Compare dynamic cells (sensor-relative xy, global orientation) with moving models."""
        if self.moving is None or self.sensor_xy is None:
            return None
        sx, sy = self.sensor_xy
        r2 = self.gt_radius ** 2
        near = 0
        for (px, py) in dyn_pts:
            gx, gy = px + sx, py + sy
            if any((gx - mx) ** 2 + (gy - my) ** 2 < r2 for _, mx, my in self.moving):
                near += 1
        in_range = detected = 0
        for _, mx, my in self.moving:
            if (mx - sx) ** 2 + (my - sy) ** 2 > self.gt_range ** 2:
                continue
            in_range += 1
            hits = sum(1 for (px, py) in dyn_pts
                       if (px + sx - mx) ** 2 + (py + sy - my) ** 2 < r2)
            if hits >= self.gt_min_cells:
                detected += 1
        return {"dyn_near_moving": near, "moving_in_range": in_range, "moving_detected": detected}

    def cb(self, msg):
        occ = 0
        dyn_pts = []
        for marker in msg.markers:
            occ += len(marker.points)
            dyn_pts.extend((p.x, p.y) for p, c in zip(marker.points, marker.colors) if c.b > c.g)
        dyn = len(dyn_pts)
        gt = self.score(dyn_pts)
        with self.lock:
            idx = len(self.frames)
            stamp = msg.markers[0].header.stamp.to_sec() if msg.markers else 0.0
            frame = {"frame": idx, "stamp": stamp, "occupied": occ,
                     "dynamic": dyn, "static": occ - dyn}
            if gt is not None:
                frame.update(gt)
            self.frames.append(frame)
            self.last_wall = time.monotonic()
        extra = ""
        if gt is not None:
            extra = "  dyn_near_moving=%5d  moving_detected=%d/%d" % (
                gt["dyn_near_moving"], gt["moving_detected"], gt["moving_in_range"])
        print("[demo] frame %3d  t=%.2f  occupied=%6d  dynamic=%5d  static=%6d%s"
              % (idx, stamp, occ, dyn, occ - dyn, extra), flush=True)

    def finished(self):
        with self.lock:
            now = time.monotonic()
            if self.last_wall is None:
                return now - self.start_wall > 180.0
            return now - self.last_wall > self.idle_timeout

    def summary(self):
        with self.lock:
            frames = list(self.frames)
        n = len(frames)
        max_occ = max((f["occupied"] for f in frames), default=0)
        dyn_frames = sum(1 for f in frames if f["dynamic"] > 0)
        max_dyn = max((f["dynamic"] for f in frames), default=0)
        ok = n >= self.min_frames and max_occ > 0
        res = {"method": self.method, "dataset": self.dataset, "frames": n,
               "max_occupied_cells": max_occ, "frames_with_dynamic_cells": dyn_frames,
               "max_dynamic_cells": max_dyn, "result": "PASS" if ok else "FAIL",
               "per_frame": frames}
        scored = [f for f in frames if "dyn_near_moving" in f]
        if scored:
            tot_dyn = sum(f["dynamic"] for f in scored)
            tot_near = sum(f["dyn_near_moving"] for f in scored)
            tot_in = sum(f["moving_in_range"] for f in scored)
            tot_det = sum(f["moving_detected"] for f in scored)
            res["gt_frames"] = len(scored)
            res["gt_dynamic_precision"] = tot_near / tot_dyn if tot_dyn else 0.0
            res["gt_detection_rate"] = tot_det / tot_in if tot_in else 0.0
            print("[demo] ground truth: %d frames, dynamic cells near moving models %.1f%%, "
                  "moving models detected %d/%d (%.1f%%)" %
                  (len(scored), 100.0 * res["gt_dynamic_precision"], tot_det, tot_in,
                   100.0 * res["gt_detection_rate"]), flush=True)
        out_dir = self.out_dir or tempfile.mkdtemp(prefix="dsk3dom_demo_")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "summary_%s_%s.json" % (self.method, self.dataset))
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        print("[demo] method=%s dataset=%s map_frames=%d max_occupied=%d "
              "frames_with_dynamic=%d max_dynamic=%d" %
              (self.method, self.dataset, n, max_occ, dyn_frames, max_dyn), flush=True)
        print("[demo] summary written to %s" % path, flush=True)
        print("[demo] RESULT: %s" % res["result"], flush=True)


def main():
    rospy.init_node("demo_monitor")
    mon = Monitor()
    while not rospy.is_shutdown() and not mon.finished():
        time.sleep(1.0)
    mon.summary()


if __name__ == "__main__":
    main()
