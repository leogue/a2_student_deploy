"""On the robot: JT128 point clouds -> the student's voxel grid -> ONNX policy.

The same functions as in training (``perception/lidar.py``), so that the grid
the policy sees on the A2 Pro is built exactly as in simulation:

1. per LiDAR revolution, keep the beam subset simulation casts: by azimuth
   *angle* (``AngleSubsampler``; any spin rate or resolution, one random offset
   per 100 ms grid). At 20 Hz (the JT128 manual's only rate), the grid is the
   union of two consecutive revolutions, offset by one column, as simulated
   with ``pattern_dr`` (``subsample_mask``: 10 Hz / 900 columns only);
   drop returns closer than ``MIN_RANGE``;
2. points from the sensor frame to the gravity-aligned base frame:
   ``R_yaw^T (R_base (R_mount p + t_mount))`` without translation of the base,
   i.e. ``R_tilt (R_mount p + t_mount)`` where ``R_tilt`` removes roll and
   pitch (IMU attitude, as at capture time);
3. drop points inside the trunk box (``BODY_BOX``, base_link frame);
4. ``voxelize_points``, union of both LiDARs' latest revolutions, bit-pack;
5. the policy also takes the age of each LiDAR's grid (policy steps / 10).

``export_onnx`` writes a single-step policy: inputs ``proprio`` [1, P],
``voxels`` [1, V/8] uint8, ``h`` / ``c`` [2, 1, 256]; outputs ``actions``
[1, 12] and the new ``h`` / ``c`` (zeros at start-up).
"""

from __future__ import annotations

import math

import torch

from a2deploy.grid import BODY_BOX, GRIDS, pack_bits, voxelize_points

MIN_RANGE = 0.15
"""Returns closer than this (m, from the sensor origin) are dropped: inside the range
``PatternRandomizationCfg.min_range`` trains with (0.05-0.3 m); the manual gives no blind zone."""
from a2deploy.a2 import LIDAR_SITES
from a2deploy.policy import StudentPolicy


def _quat_to_mat(q) -> torch.Tensor:
  w, x, y, z = q
  return torch.tensor(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
  )


MOUNTS = {name: (torch.tensor(pos), _quat_to_mat(quat)) for name, (pos, quat) in LIDAR_SITES.items()}


def tilt_matrix(roll: float, pitch: float) -> torch.Tensor:
  """Base orientation without yaw (base -> gravity-aligned frame)."""
  cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
  r_x = torch.tensor([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
  r_y = torch.tensor([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
  return r_y @ r_x


def lidar_points_to_grid_frame(
  points_sensor: torch.Tensor, lidar: str, roll: float, pitch: float, min_range: float = MIN_RANGE
) -> tuple[torch.Tensor, torch.Tensor]:
  """``[N, 3]`` points in a LiDAR's frame -> (grid-frame points, keep mask: outside the trunk box, beyond ``min_range``)."""
  pos, rot = MOUNTS[lidar]
  base = points_sensor @ rot.T + pos
  lo, hi = torch.tensor(BODY_BOX[0]), torch.tensor(BODY_BOX[1])
  keep = ~((base >= lo) & (base <= hi)).all(-1) & (points_sensor.norm(dim=-1) > min_range)
  return base @ tilt_matrix(roll, pitch).T, keep


def grid_from_revolutions(per_lidar: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
  """``[(points [N, 3] grid frame, keep [N])]`` for each LiDAR -> packed grid ``[1, V/8]`` uint8."""
  occ = None
  for pts, keep in per_lidar:
    o = voxelize_points(pts[None], keep[None], GRIDS)
    occ = o if occ is None else occ | o
  return pack_bits(occ)


class _OnnxStep(torch.nn.Module):
  def __init__(self, policy: StudentPolicy):
    super().__init__()
    self.policy = policy

  def forward(self, proprio, voxels, h, c):
    action, _, (h2, c2) = self.policy.step(proprio, voxels, (h, c))
    return action, h2, c2


def export_onnx(checkpoint: str, out: str) -> None:
  ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
  policy = StudentPolicy(ck["num_proprio"], num_aux=ck["num_aux"]).eval()
  policy.load_state_dict(ck["model"])
  step = _OnnxStep(policy)
  n_vox = sum(g.num_voxels for g in GRIDS) // 8
  args = (
    torch.zeros(1, ck["num_proprio"]),
    torch.zeros(1, n_vox, dtype=torch.uint8),
    torch.zeros(policy.layers, 1, policy.hidden),
    torch.zeros(policy.layers, 1, policy.hidden),
  )
  torch.onnx.export(
    step, args, out, input_names=["proprio", "voxels", "h", "c"], output_names=["actions", "h_out", "c_out"], opset_version=17, dynamo=False
  )
