"""Sensor processes: recording of everything the robot publishes + the LiDAR grids for the policy.

Separate processes (own DDS participant each), so that decoding 2 x ~3.6 MB
clouds 10-20 times a second never delays the 50 Hz control loop:

- ``state``: ``rt/lowstate`` (joints q / dq / ddq / estimated torque /
  temperature / voltage / motor errors, IMU, remote), ``rt/lowcmd`` (what is
  actually sent to the motors, ours included), sport-mode states, other known
  topics; cameras (Unitree video services, polled) and image topics;
- one per LiDAR cloud topic: raw clouds recorded; for the front / rear LiDAR,
  the grid for the policy (``lidar.LidarGridBuilder``), sent to the control
  process through a pipe.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# DDS topics recorded by the state process when published: name -> (module, class).
STATE_TOPICS = {
  "rt/lowstate": ("unitree_sdk2py.idl.unitree_hg.msg.dds_", "LowState_"),
  "rt/lowcmd": ("unitree_sdk2py.idl.unitree_hg.msg.dds_", "LowCmd_"),
  "rt/sportmodestate": ("unitree_sdk2py.idl.unitree_go.msg.dds_", "SportModeState_"),
  "rt/lf/sportmodestate": ("unitree_sdk2py.idl.unitree_go.msg.dds_", "SportModeState_"),
  "rt/lf/lowstate": ("unitree_sdk2py.idl.unitree_hg.msg.dds_", "LowState_"),
}
VIDEO_CLIENTS = {
  "cam_front": ("unitree_sdk2py.b2.front_video.front_video_client", "FrontVideoClient"),
  "cam_back": ("unitree_sdk2py.b2.back_video.back_video_client", "BackVideoClient"),
  "cam_main": ("unitree_sdk2py.go2.video.video_client", "VideoClient"),
}


def alive(stop, parent: int) -> bool:
  """Keep running: not asked to stop, and the parent process still exists (no orphans after a hard kill)."""
  return not stop.is_set() and os.getppid() == parent


def _cls(module: str, name: str):
  import importlib

  return getattr(importlib.import_module(module), name)


def stream_name(topic: str) -> str:
  return topic.replace("rt/", "", 1).strip("/").replace("/", "_")


def _image_types():
  """``sensor_msgs`` Image / CompressedImage (not in unitree_sdk2py)."""
  from dataclasses import dataclass as dc

  import cyclonedds.idl as idl
  import cyclonedds.idl.types as types
  from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

  @dc
  class Image_(idl.IdlStruct, typename="sensor_msgs.msg.dds_.Image_"):
    header: Header_
    height: types.uint32
    width: types.uint32
    encoding: str
    is_bigendian: types.uint8
    step: types.uint32
    data: types.sequence[types.uint8]

  @dc
  class CompressedImage_(idl.IdlStruct, typename="sensor_msgs.msg.dds_.CompressedImage_"):
    header: Header_
    format: str
    data: types.sequence[types.uint8]

  return {"sensor_msgs::msg::dds_::Image_": Image_, "sensor_msgs::msg::dds_::CompressedImage_": CompressedImage_}


##
# State + cameras.
##


def state_worker(iface: str, session: str, topics: dict, camera_hz: float, stop) -> None:
  parent = os.getppid()
  from unitree_sdk2py.core.channel import ChannelSubscriber

  from a2deploy.a2 import init_dds
  from a2deploy.recorder import Recorder

  init_dds(iface)
  rec = Recorder(session)
  subs, counts = [], {}
  images = _image_types()
  # Known topics always (rt/lowcmd only appears once someone drives the motors), plus image topics seen.
  wanted = {t: "" for t in STATE_TOPICS}
  wanted.update({t: ty for t, ty in topics.items() if ty in images})
  for topic, type_name in wanted.items():
    if topic in STATE_TOPICS:
      cls = _cls(*STATE_TOPICS[topic])
    elif type_name in images:
      cls = images[type_name]
    else:
      continue
    name = stream_name(topic)
    rec.add_stream(name, "dds", topic=topic, idl=f"{cls.__module__}.{cls.__name__}")
    counts[name] = 0

    def handler(msg, name=name):
      rec.write(name, msg.serialize())
      counts[name] += 1

    s = ChannelSubscriber(topic, cls)
    s.Init(handler, 64)
    subs.append(s)

  def camera_loop(name: str, client) -> None:
    period = 1.0 / camera_hz
    while alive(stop, parent):
      t0 = time.time()
      code, data = client.GetImageSample()
      if code == 0 and data:
        rec.write(name, bytes(bytearray(data)), t0)
        counts[name] += 1
      time.sleep(max(0.0, period - (time.time() - t0)))

  if camera_hz > 0:
    for name, (module, cls_name) in VIDEO_CLIENTS.items():
      try:
        client = _cls(module, cls_name)()
        client.SetTimeout(1.0)
        client.Init()
        code, data = client.GetImageSample()
      except Exception as e:  # noqa: BLE001
        code, data = -1, str(e)
      if code == 0 and data:
        rec.add_stream(name, "jpeg", service=cls_name)
        counts[name] = 0
        threading.Thread(target=camera_loop, args=(name, client), daemon=True).start()
        print(f"[record] camera {name} ({cls_name}): ok", flush=True)
      else:
        print(f"[record] camera {name} ({cls_name}): no answer (code {code})", flush=True)

  print(f"[record] state streams: {sorted(counts)}", flush=True)
  last = time.time()
  while alive(stop, parent):
    time.sleep(0.2)
    if time.time() - last > 10:
      last = time.time()
      print(f"[record] {dict(counts)} | {rec.bytes / 1e6:.0f} MB written, {rec.dropped} dropped", flush=True)
  rec.close()


##
# LiDAR.
##


def lidar_worker(iface: str, session: str, topic: str, lidar: int | None, conn, record: str, rate: str, frame: str, stop) -> None:
  """``record``: ``raw`` (every cloud as received), ``off``. ``lidar``: 0 front / 1 rear / None (record only)."""
  parent = os.getppid()
  from unitree_sdk2py.core.channel import ChannelSubscriber
  from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
  from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

  from a2deploy.a2 import init_dds
  from a2deploy.lidar import LidarGridBuilder, cloud_points
  from a2deploy.recorder import Recorder, cloud_dtype, cloud_info, pack_cloud

  import torch

  torch.set_num_threads(1)
  init_dds(iface)
  name = stream_name(topic)
  rec = Recorder(session) if record != "off" else None
  if rec:
    rec.add_stream(name, "cloud", topic=topic, lidar=lidar)
  builder = LidarGridBuilder(lidar, rate, frame) if lidar is not None else None
  quat = [None]

  def on_state(msg):
    quat[0] = list(msg.imu_state.quaternion)

  st = ChannelSubscriber("rt/lowstate", LowState_)
  st.Init(on_state, 0)
  stats = {"clouds": 0, "grids": 0, "points": 0, "first": True}

  def on_cloud(msg):
    t = time.time()
    data = bytes(msg.data)
    info = cloud_info(msg)
    if rec:
      rec.write(name, pack_cloud(info, data), t)
    stats["clouds"] += 1
    if stats["first"]:
      stats["first"] = False
      print(f"[{name}] first cloud: {info['width'] * info['height']} points, frame '{info['frame_id']}', fields {[f[0] for f in info['fields']]}", flush=True)
    if builder is None:
      return
    pts = np.frombuffer(data, dtype=cloud_dtype(info["fields"], info["point_step"], info["big_endian"]), count=info["width"] * info["height"])
    xyz, ring = cloud_points(pts)
    grid = builder.process(xyz, ring, quat[0], t)
    if grid is not None:
      stats["grids"] += 1
      conn.put((lidar, builder.version, grid[0].numpy(), t, builder.last_points.numpy()))

  sub = ChannelSubscriber(topic, PointCloud2_)
  sub.Init(on_cloud, 2)
  print(f"[{name}] subscribed ({'front' if lidar == 0 else 'rear' if lidar == 1 else 'record only'})", flush=True)
  while alive(stop, parent):
    time.sleep(0.2)
  if rec:
    rec.close()


##
# Handle for the control process.
##


@dataclass
class LidarGrids:
  packed: list
  version: list
  t: list
  points: list


class Sensors:
  """Starts the sensor processes; ``grids()`` returns the latest grid of each LiDAR."""

  def __init__(self, iface: str, session: str | Path, topics: dict[str, str], front: str | None, rear: str | None,
               camera_hz: float = 10.0, lidar_record: str = "raw", lidar_rate: str = "auto", lidar_frame: str = "sensor"):
    ctx = mp.get_context("spawn")
    self.stop = ctx.Event()
    self.procs = []
    self.grids = LidarGrids([None, None], [0, 0], [0.0, 0.0], [None, None])
    self.queue = ctx.Queue()  # several LiDAR processes write: a Queue, not a Pipe
    self.procs.append(ctx.Process(target=state_worker, args=(iface, str(session), topics, camera_hz, self.stop), daemon=True))
    clouds = [t for t, ty in topics.items() if "PointCloud2" in ty]
    for t in clouds:
      lidar = 0 if t == front else 1 if t == rear else None
      self.procs.append(
        ctx.Process(target=lidar_worker, args=(iface, str(session), t, lidar, self.queue, lidar_record, lidar_rate, lidar_frame, self.stop), daemon=True)
      )
    for p in self.procs:
      p.start()

  def poll(self) -> LidarGrids:
    import queue

    while True:
      try:
        lidar, version, packed, t, pts = self.queue.get_nowait()
      except queue.Empty:
        break
      self.grids.packed[lidar], self.grids.version[lidar], self.grids.t[lidar], self.grids.points[lidar] = packed, version, t, pts
    return self.grids

  def close(self) -> None:
    self.stop.set()
    for p in self.procs:
      p.join(timeout=30)
