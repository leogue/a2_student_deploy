"""Fake A2 on the loopback interface, over real DDS with the official SDK: tests every script without the robot.

  uv run python scripts/mock_robot.py --iface lo0 [--wall 1.0] [--rate 20] [--tilt 5]
  uv run python scripts/discover.py --iface lo0
  uv run python scripts/run_a2.py --iface lo0 --front rt/mock/front_cloud --rear rt/mock/rear_cloud --no-release

Publishes ``rt/lowstate`` (``unitree_hg``, 500 Hz, ``mode_machine`` 1): joints
follow the PD targets of ``rt/lowcmd`` with a first-order lag (no dynamics),
IMU pitched by ``--tilt``; checks the CRC of every ``rt/lowcmd``. Publishes two
PointCloud2 topics, ``rt/mock/front_cloud`` and ``rt/mock/rear_cloud``: full
JT128 revolutions (128 x 900, product-page table, Hesai-style fields x y z
intensity ring timestamp, ring numbering reversed) hitting a flat floor
0.325 m under the base and an optional wall.
"""

from __future__ import annotations

import argparse
import math
import threading
import time

import numpy as np

from a2deploy import a2
from a2deploy.a2 import LIDAR_SITES

BASE_HEIGHT = 0.325
CHANNELS, COLUMNS, POLAR_MAX = 128, 900, math.radians(94.5)
HESAI = np.dtype({"names": ["x", "y", "z", "intensity", "ring", "timestamp"], "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f8"],
                  "offsets": [0, 4, 8, 16, 20, 24], "itemsize": 32})
_RAYS = None


def synth_cloud(lidar: int, pitch: float, wall: float | None, rng) -> np.ndarray:
  """One revolution as Hesai-style structured points (sensor frame)."""
  global _RAYS
  if _RAYS is None:
    p, az = np.meshgrid((np.arange(CHANNELS) + 0.5) * POLAR_MAX / CHANNELS, np.arange(COLUMNS) * 2 * math.pi / COLUMNS, indexing="ij")
    _RAYS = np.stack([np.sin(p) * np.cos(az), np.sin(p) * np.sin(az), np.cos(p)], -1).reshape(-1, 3).astype(np.float32)
  rays = _RAYS
  pos, quat = LIDAR_SITES[("front_lidar", "rear_lidar")[lidar]]
  cp, sp = math.cos(pitch), math.sin(pitch)
  tilt = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], np.float32)
  o = tilt @ np.array(pos, np.float32)
  d = rays @ (tilt @ a2.quat_to_mat(quat)).T
  t = np.full(len(d), np.inf, np.float32)
  down = d[:, 2] < -1e-6
  t[down] = (-BASE_HEIGHT - o[2]) / d[down, 2]
  if wall is not None:
    fwd = d[:, 0] > 1e-6
    tw = np.full(len(d), np.inf, np.float32)
    tw[fwd] = (wall - o[0]) / d[fwd, 0]
    t = np.minimum(t, tw)
  ok = np.isfinite(t) & (t > 0.05) & (t < 30.0)
  t = t + rng.normal(0, 0.01, len(t)).astype(np.float32)
  out = np.zeros(int(ok.sum()), HESAI)
  xyz = rays[ok] * t[ok, None]
  out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
  out["intensity"] = 50.0
  out["ring"] = (CHANNELS - 1) - np.repeat(np.arange(CHANNELS), COLUMNS)[ok]
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--iface", default="lo0")
  ap.add_argument("--rate", type=float, default=10.0)
  ap.add_argument("--wall", type=float, default=None)
  ap.add_argument("--tilt", type=float, default=0.0)
  ap.add_argument("--no-lidar", action="store_true", help="state only (the clouds' Python serialization makes the 500 Hz state bursty)")
  a = ap.parse_args()

  from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
  from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
  from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
  from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
  from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_
  from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

  a2.init_dds(a.iface)
  pitch = math.radians(a.tilt)
  lock = threading.Lock()
  q = a2.policy_to_sdk(a2.LIE_POS).astype(np.float64)
  target = {"q": q.copy(), "kp": np.zeros(12)}
  stats = {"cmd": 0, "bad_crc": 0}

  def on_cmd(m) -> None:
    stats["cmd"] += 1
    if a2.lowcmd_crc(m) != m.crc:
      stats["bad_crc"] += 1
      return
    with lock:
      target["q"] = np.array([m.motor_cmd[i].q for i in range(12)])
      target["kp"] = np.array([m.motor_cmd[i].kp for i in range(12)])

  sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
  sub.Init(on_cmd, 0)
  pub_state = ChannelPublisher("rt/lowstate", LowState_)
  pub_state.Init()
  fields = [PointField_(n, HESAI.fields[n][1], {"<f4": 7, "<u2": 4, "<f8": 8}[HESAI.fields[n][0].str], 1) for n in HESAI.names]

  def lidar_loop(i: int, topic: str) -> None:
    pub = ChannelPublisher(topic, PointCloud2_)
    pub.Init()
    rng = np.random.default_rng(i)
    clouds = [synth_cloud(i, pitch, a.wall, rng) for _ in range(4)]  # precomputed: keeps the 500 Hz state loop regular
    nxt, k = time.perf_counter(), 0
    while True:
      pts = clouds[k % len(clouds)]
      k += 1
      now = time.time()
      msg = PointCloud2_(Header_(Time_(int(now), int((now % 1) * 1e9)), f"{('front', 'rear')[i]}_lidar"), 1, len(pts), fields, False,
                         HESAI.itemsize, HESAI.itemsize * len(pts), pts.tobytes(), True)
      pub.Write(msg)
      nxt += 1.0 / a.rate
      time.sleep(max(0.0, nxt - time.perf_counter()))

  for i, topic in enumerate(() if a.no_lidar else ("rt/mock/front_cloud", "rt/mock/rear_cloud")):
    threading.Thread(target=lidar_loop, args=(i, topic), daemon=True).start()

  st = unitree_hg_msg_dds__LowState_()
  st.mode_machine = 1
  cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
  st.imu_state.quaternion = [cp, 0.0, sp, 0.0]
  st.imu_state.rpy = [0.0, pitch, 0.0]
  print(f"[mock] rt/lowstate 500 Hz, clouds rt/mock/front_cloud rt/mock/rear_cloud at {a.rate:.0f} Hz on {a.iface}", flush=True)
  nxt, last, tick = time.perf_counter(), time.time(), 0
  while True:
    with lock:
      tq, kp = target["q"], target["kp"]
    q = np.where(kp > 0, q + 0.02 * (tq - q), q)
    for i in range(12):
      st.motor_state[i].q = float(q[i])
    tick += 2
    st.tick = tick
    pub_state.Write(st)
    if time.time() - last > 5:
      last = time.time()
      print(f"[mock] lowcmd received {stats['cmd']}, bad CRC {stats['bad_crc']}", flush=True)
    nxt += 0.002
    time.sleep(max(0.0, nxt - time.perf_counter()))


if __name__ == "__main__":
  main()
