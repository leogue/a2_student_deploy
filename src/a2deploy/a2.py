"""Unitree A2: constants and helpers for talking to the real robot with the official SDK.

The laptop sits on the robot's control network (cable on the PC1 switch port,
"Ethernet 1"; laptop address 192.168.123.222/24) and uses ``unitree_sdk2py``
directly: nothing runs on the robot.

From Unitree's own A2 deployment (``unitreerobotics/unitree_rl_mjlab``,
``deploy/robots/a2``, 2026-11-25):

- ``unitree_hg`` ``LowCmd_`` / ``LowState_`` on ``rt/lowcmd`` / ``rt/lowstate``,
  ``mode_machine`` 1 on the A2, CRC32 over the message;
- SDK motor order FR, FL, RR, RL (hip, thigh, calf); policy (MJCF) order FL, FR,
  RL, RR: ``JOINT_IDS_MAP``;
- default pose (-0.1 | 0.1, 0.9, -1.8), Kp 100/100/150, Kd 4/4/6, action scale
  0.25, 50 Hz; passive = mode 1, Kp 0, Kd 10; fix-stand Kp 200, Kd 5;
- IMU quaternion w x y z; gravity in the base frame = conj(q) (0, 0, -1);
- the onboard motion service is released with ``MotionSwitcherClient``.
"""

from __future__ import annotations

import math
import struct
import zlib

import numpy as np

# A2 Pro LiDARs (copy of romulus_adopt_ai.robots.a2.LIDAR_SITES, Unitree URDF a2.urdf):
# name: (position in base_link, quaternion w x y z of the sensor frame; z = dome axis).
LIDAR_SITES = {
  "front_lidar": ((0.33767, 0.0, 0.08134), (0.5, 0.5, 0.5, 0.5)),
  "rear_lidar": ((-0.27997, 0.0, 0.08734), (0.5, 0.5, -0.5, -0.5)),
}

# Network.
PC1_IP = "192.168.123.161"
"""Motion-control computer (motors, IMU): ``rt/lowstate`` / ``rt/lowcmd``."""
PC2_IP = "192.168.123.162"
"""Development computer (also 192.168.124.162 on the LiDAR network)."""
LAPTOP_IP = "192.168.123.222"

# Joints.
NUM_JOINTS = 12
POLICY_JOINTS = tuple(f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf"))
SDK_JOINTS = tuple(f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf"))
JOINT_IDS_MAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
"""SDK motor index of each policy joint: ``policy = sdk[JOINT_IDS_MAP]``."""

DEFAULT_POS = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8], dtype=np.float32)
LIE_POS = np.array([0.0, 1.36, -2.65] * 4, dtype=np.float32)
"""Lying pose of Unitree's A2 FixStand."""
KP = np.array([100.0, 100.0, 150.0] * 4, dtype=np.float32)
KD = np.array([4.0, 4.0, 6.0] * 4, dtype=np.float32)
STAND_KP, STAND_KD = 200.0, 5.0
DAMP_KD = 10.0
ACTION_SCALE = 0.25
STEP_DT = 0.02

# MJCF limits (policy order); targets are clamped 0.02 rad inside.
Q_LOW = np.array([-1.01, -2.34, -2.77, -1.01, -2.34, -2.77, -1.01, -1.56, -2.77, -1.01, -1.56, -2.77], dtype=np.float32)
Q_HIGH = np.array([1.01, 3.15, -0.54, 1.01, 3.15, -0.54, 1.01, 3.94, -0.54, 1.01, 3.94, -0.54], dtype=np.float32)


def sdk_to_policy(x) -> np.ndarray:
  return np.asarray(x, dtype=np.float32)[JOINT_IDS_MAP]


def policy_to_sdk(x) -> np.ndarray:
  out = np.zeros(NUM_JOINTS, dtype=np.float32)
  out[JOINT_IDS_MAP] = x
  return out


##
# Attitude.
##


def quat_to_mat(q) -> np.ndarray:
  w, x, y, z = (float(v) for v in q)
  return np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ],
    dtype=np.float32,
  )


def projected_gravity(q) -> np.ndarray:
  """``mdp.projected_gravity``: R^T (0, 0, -1)."""
  return quat_to_mat(q).T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)


def roll_pitch(q) -> tuple[float, float]:
  r = quat_to_mat(q)
  return math.atan2(float(r[2, 1]), float(r[2, 2])), math.asin(max(-1.0, min(1.0, -float(r[2, 0]))))


##
# Wireless remote (``LowState_.wireless_remote``, Unitree's REMOTE_DATA_RX).
##

_REMOTE = struct.Struct("<2sH5f16s")  # head, buttons, lx, rx, ry, L2, ly, idle
_BUTTONS = ("R1", "L1", "Start", "Select", "R2", "L2", "f1", "f2", "A", "B", "X", "Y", "up", "right", "down", "left")


def parse_remote(raw) -> dict:
  """``{'lx', 'rx', 'ry', 'ly', <button>: bool}``, sticks in [-1, 1]."""
  _, btn, lx, rx, ry, _l2, ly, _ = _REMOTE.unpack(bytes(bytearray(raw[:40])))
  out = {"lx": lx, "rx": rx, "ry": ry, "ly": ly}
  for i, name in enumerate(_BUTTONS):
    out[name] = bool((btn >> i) & 1)
  return out


##
# CRC: Unitree's crc32_core, fast.
##

_REV8 = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))
_HG_LOWCMD = struct.Struct("<2B2x" + "B3x5fI" * 35 + "4I")  # everything before the crc field (1000 B)


def crc32_core(words_le: bytes) -> int:
  """Unitree's ``crc32_core`` over little-endian uint32 words.

  It is CRC-32/MPEG-2 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflection, no
  final xor) over the bits of each word, most significant first, i.e. over the
  words' big-endian bytes. Computed with ``zlib`` (reflected CRC-32) on
  bit-reversed bytes: ~10 us instead of ~2 ms for the SDK's pure-Python
  fallback on macOS."""
  be = np.frombuffer(words_le, dtype="<u4").byteswap().tobytes()
  r = zlib.crc32(be.translate(_REV8)) ^ 0xFFFFFFFF
  return int(f"{r:032b}"[::-1], 2)


def lowcmd_crc(msg) -> int:
  """CRC of a ``unitree_hg`` ``LowCmd_`` (same packing as ``unitree_sdk2py.utils.crc``)."""
  vals = [msg.mode_pr, msg.mode_machine]
  for m in msg.motor_cmd:
    vals += [m.mode, m.q, m.dq, m.tau, m.kp, m.kd, m.reserve]
  vals += list(msg.reserve)
  return crc32_core(_HG_LOWCMD.pack(*vals))


##
# DDS.
##


def init_dds(iface: str) -> None:
  """``ChannelFactoryInitialize(0, iface)``: DDS domain 0 on the interface wired to the robot."""
  from unitree_sdk2py.core.channel import ChannelFactoryInitialize

  ChannelFactoryInitialize(0, iface)


def dds_participant():
  from unitree_sdk2py.core.channel import ChannelFactory

  return ChannelFactory()._ChannelFactory__participant  # the SDK keeps it private


def list_publications(seconds: float = 3.0) -> dict[str, str]:
  """Every DDS topic published on the network (``{name: type}``), seen for ``seconds``."""
  import time

  from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication

  rd = BuiltinDataReader(dds_participant(), BuiltinTopicDcpsPublication)
  seen: dict[str, str] = {}
  t_end = time.time() + seconds
  while time.time() < t_end:
    for s in rd.take(N=200):
      if getattr(s, "topic_name", None):
        seen[s.topic_name] = s.type_name
    time.sleep(0.05)
  return seen


def release_motion_service(log=print) -> None:
  """Release Unitree's onboard locomotion (sport mode), as Unitree's A2 deployment does before low-level control."""
  import time

  from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

  msc = MotionSwitcherClient()
  msc.SetTimeout(5.0)
  msc.Init()
  status, result = msc.CheckMode()
  log(f"motion service: {result} (status {status})")
  while result and result.get("name"):
    msc.ReleaseMode()
    time.sleep(3)
    status, result = msc.CheckMode()
    log(f"motion service: {result} (status {status})")
