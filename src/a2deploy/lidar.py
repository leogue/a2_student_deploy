"""Real LiDAR revolutions (PointCloud2) -> the student's voxel grid, with the training code.

Per LiDAR and per revolution (one PointCloud2 message):
1. points as numpy (``x y z`` + ring / channel field when the driver gives one);
2. channel numbering as in simulation (0 = nearest the dome axis), detected
   from the geometry on the first cloud; without a ring field, from the polar angle;
3. the simulation's beam subset (``perception.lidar.AngleSubsampler``: 10 Hz =
   1 revolution per 100 ms grid, 20 Hz = 2; spin rate measured on the first clouds);
4. sensor frame -> gravity-aligned base frame with the URDF mount and the IMU
   roll / pitch at arrival (``student.deploy.lidar_points_to_grid_frame``,
   returns closer than ``deploy.MIN_RANGE`` and inside the trunk box dropped);
5. ``voxelize_points`` over the grid's revolutions -> bit-packed occupancy.

``frame="base"``: the driver already gives points in ``base_link``; they are
moved back to the sensor frame with the mount first.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from a2deploy.grid import GRIDS, AngleSubsampler, DomeLidarPatternCfg, pack_bits, voxelize_points
from a2deploy.a2 import quat_to_mat, roll_pitch
from a2deploy.a2 import LIDAR_SITES
from a2deploy.deploy import MIN_RANGE, lidar_points_to_grid_frame

LIDAR_NAMES = ("front_lidar", "rear_lidar")
RING_FIELDS = ("ring", "channel", "laser_id", "line")
NUM_VOXELS = sum(g.num_voxels for g in GRIDS)


def cloud_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
  """Structured PointCloud2 points -> (xyz [N, 3] float32, ring [N] int64 or None), invalid points removed."""
  xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(np.float32)
  ring = None
  for name in RING_FIELDS:
    if name in pts.dtype.names:
      ring = pts[name].astype(np.int64)
      break
  ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 1e-3)
  return xyz[ok], (ring[ok] if ring is not None else None)


def polar_from_axis(xyz: np.ndarray) -> np.ndarray:
  r = np.linalg.norm(xyz, axis=1)
  return np.arccos(np.clip(xyz[:, 2] / np.maximum(r, 1e-6), -1.0, 1.0))


class LidarGridBuilder:
  def __init__(self, lidar: int, rate: str = "auto", frame: str = "sensor", log=print):
    self.lidar, self.name, self.rate, self.frame, self.log = lidar, LIDAR_NAMES[lidar], rate, frame, log
    self.pattern = DomeLidarPatternCfg()
    self.sub: AngleSubsampler | None = None
    self.stamps: list[float] = []
    self.orient = 0
    self.acc: list[tuple[torch.Tensor, torch.Tensor]] = []
    self.version = 0
    pos, quat = LIDAR_SITES[self.name]
    self.mount_pos, self.mount_rot = np.array(pos, np.float32), quat_to_mat(quat)

  def channels(self, xyz: np.ndarray, ring: np.ndarray | None) -> np.ndarray:
    pat = self.pattern
    if ring is None:
      return np.clip(np.floor(polar_from_axis(xyz) / pat.channel_step), 0, pat.channels - 1).astype(np.int64)
    if self.orient == 0 and len(ring) > 1000:
      polar = polar_from_axis(xyz)
      lo, hi = np.percentile(ring, 10), np.percentile(ring, 90)
      self.orient = 1 if np.median(polar[ring <= lo]) < np.median(polar[ring >= hi]) else -1
      self.log(f"[{self.name}] rings {ring.min()}..{ring.max()}, numbered {'away from' if self.orient > 0 else 'towards'} the dome axis")
    base = 1 if ring.max() >= pat.channels else 0  # 1-based drivers
    r = ring - base
    return r if self.orient >= 0 else (pat.channels - 1) - r

  def _ready(self, t: float) -> bool:
    if self.sub is not None:
      return True
    if self.rate != "auto":
      hz = float(self.rate)
    else:
      self.stamps.append(t)
      if len(self.stamps) < 12:
        return False
      hz_measured = (len(self.stamps) - 1) / max(1e-6, self.stamps[-1] - self.stamps[0])
      hz = 20.0 if hz_measured > 14.0 else 10.0
      self.log(f"[{self.name}] {hz_measured:.1f} revolutions/s -> {hz:.0f} Hz grid building")
    self.sub = AngleSubsampler(self.pattern, rate_hz=hz)
    return True

  def process(self, xyz: np.ndarray, ring: np.ndarray | None, quat, t: float) -> torch.Tensor | None:
    """One revolution; returns the packed grid ``[1, V/8]`` uint8 when a 100 ms grid completes."""
    if self.frame == "base":
      xyz = (xyz - self.mount_pos) @ self.mount_rot
    ch = self.channels(xyz, ring)
    if not self._ready(t):
      return None
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    keep = self.sub.mask(torch.from_numpy(ch), torch.from_numpy(az)).numpy()
    roll, pitch = roll_pitch(quat) if quat is not None else (0.0, 0.0)
    pts, ok = lidar_points_to_grid_frame(torch.from_numpy(np.ascontiguousarray(xyz[keep])), self.name, roll, pitch, MIN_RANGE)
    self.acc.append((pts, ok))
    if not self.sub.done:
      return None
    p = torch.cat([a for a, _ in self.acc])
    k = torch.cat([b for _, b in self.acc])
    self.acc = []
    self.version += 1
    self.last_points = p[k]
    return pack_bits(voxelize_points(p[None], k[None], GRIDS))


def empty_grid() -> np.ndarray:
  return np.zeros(NUM_VOXELS // 8, dtype=np.uint8)


def union(packed: list[np.ndarray | None]) -> torch.Tensor:
  """Union of bit-packed grids (bitwise OR of the packed bytes) -> ``[1, V/8]`` uint8."""
  out = empty_grid()
  for g in packed:
    if g is not None:
      out |= g
  return torch.from_numpy(out)[None]


def floor_report(points: np.ndarray) -> str:
  """Floor height and slope from grid-frame points (robot on flat ground)."""
  x, y, z = points[:, 0], points[:, 1], points[:, 2]
  m = (np.abs(y) < 0.5) & (np.abs(x) > 0.4) & (np.abs(x) < 1.5) & (z < -0.05)
  if m.sum() < 30:
    return "floor: not enough points"
  zf = z[m]
  sel = zf < np.percentile(zf, 60)
  A = np.stack([x[m][sel], y[m][sel], np.ones(sel.sum())], 1)
  c = np.linalg.lstsq(A, zf[sel], rcond=None)[0]
  return f"floor z {np.median(zf[sel]):.3f} m (standing ~ -0.33), slope x {math.degrees(math.atan(c[0])):.1f} deg, y {math.degrees(math.atan(c[1])):.1f} deg"
