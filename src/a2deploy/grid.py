# Copied verbatim from romulus_adopt_ai/perception/lidar.py (geometry, voxelization, scan pattern; the simulated sensor left out).
"""Simulated A2 Pro LiDARs (two spinning domes, Hesai JT128-like) turned into voxel grids.

What the student policy gets on the real robot is a voxel occupancy grid built
from the two LiDAR point clouds, never the points themselves: the real JT128
returns ~115 k points per revolution, far too many rays to cast for thousands
of simulated robots, but at 5 cm a voxel only needs one hit to be occupied. So
the simulated sensor casts a sparse subset of the JT128 beams (every 2nd ring,
every 4th azimuth column by default) and the real pipeline voxelizes the full
cloud with exactly the same code (``voxelize_points``).

Modelled, because each one differs between a clean simulator and the robot
(Gallant, PointWalker and JEPLO ablations, see docs/student.md):

- **Spinning scan**: 1/``sectors`` of a revolution per policy step (5 at 50 Hz
  = 10 Hz), each sector expressed in the robot frame *at its capture time*, no
  motion compensation (as the raw driver output).
- **Latency**: a finished revolution reaches the policy 1-4 steps (20-80 ms)
  later; the policy is told the age of the grid it sees.
- **Self-scan**: rays hit the robot's own legs (geom group 2, the visual
  meshes); only the trunk carrying the sensor is excluded, and points inside
  the trunk box are cropped, on the robot too.
- **Calibration error**: each LiDAR's pose is off by a few cm / degrees per
  episode; the voxelizer uses the nominal pose.
- **Degradation**: range noise, dropped returns, spurious short returns
  (dust), random occluded cones (tape, mud, an arm), a dead LiDAR now and then,
  random voxel dropout.

Frames: the grid is gravity-aligned (yaw of the base, roll and pitch removed
with the IMU attitude), centred on the base. ``x`` forward, ``z`` up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

LIDAR_FRAMES = ("front_lidar", "rear_lidar")

##
# Geometry.
##


@dataclass(frozen=True)
class VoxelGridCfg:
  """Axis-aligned box in the gravity-aligned base frame, cut into cubes."""

  lower: tuple[float, float, float]
  upper: tuple[float, float, float]
  resolution: float

  @property
  def shape(self) -> tuple[int, int, int]:
    """(nx, ny, nz)."""
    return tuple(int(round((hi - lo) / self.resolution)) for lo, hi in zip(self.lower, self.upper))  # type: ignore[return-value]

  @property
  def num_voxels(self) -> int:
    nx, ny, nz = self.shape
    return nx * ny * nz


NEAR_GRID = VoxelGridCfg(lower=(-0.8, -0.8, -1.4), upper=(1.2, 0.8, 0.6), resolution=0.05)
"""40 x 32 x 40 at 5 cm: footholds, steps, low ceilings, the descent from a podium."""
FAR_GRID = VoxelGridCfg(lower=(1.2, -0.8, -1.4), upper=(2.4, 0.8, 0.6), resolution=0.10)
"""12 x 16 x 20 at 10 cm, ahead only: far edge of a 1 m gap, obstacle approach.
Beyond ~1.5 m the real JT128 samples the ground more coarsely than 5 cm anyway
(points ~6 cm apart at 1.5 m, ~11 cm at 2 m from a 0.47 m mounting height)."""
GRIDS = (NEAR_GRID, FAR_GRID)

CLAMP_BELOW = True
"""Map returns under the grid into its bottom layer (student v3+; v2 checkpoints were trained without)."""

BODY_BOX = ((-0.45, -0.16, -0.12), (0.45, 0.16, 0.16))
"""Points inside this box of ``base_link`` are dropped (the trunk, the sensors' own housings)."""


def grid_offsets(grids: tuple[VoxelGridCfg, ...] = GRIDS) -> list[int]:
  out, n = [], 0
  for g in grids:
    out.append(n)
    n += g.num_voxels
  return out


def total_voxels(grids: tuple[VoxelGridCfg, ...] = GRIDS) -> int:
  return sum(g.num_voxels for g in grids)


def voxel_index(points: torch.Tensor, grids: tuple[VoxelGridCfg, ...] = GRIDS) -> torch.Tensor:
  """Flat voxel index of each point (``[..., 3]`` in the grid frame), -1 if outside every grid.

  Grid ``k``'s voxels follow grid ``k-1``'s; inside a grid, the index is
  ``(ix * ny + iy) * nz + iz``, so a ``[nx, ny, nz]`` view puts z last (the
  channels of the policy's 2D CNN after a permute).
  """
  idx = torch.full(points.shape[:-1], -1, dtype=torch.long, device=points.device)
  for g, base in zip(grids, grid_offsets(grids)):
    lo = torch.tensor(g.lower, device=points.device)
    cell = torch.floor((points - lo) / g.resolution).long()
    if CLAMP_BELOW:
      # Returns below the grid (pit floors deeper than its bottom) land in the bottom layer:
      # "a surface at or below z_min" - a void then differs from a cell no ray reached.
      cell = torch.cat([cell[..., :2], cell[..., 2:].clamp_min(0)], dim=-1)
    nx, ny, nz = g.shape
    inside = (cell[..., 0] >= 0) & (cell[..., 0] < nx) & (cell[..., 1] >= 0) & (cell[..., 1] < ny)
    inside &= (cell[..., 2] >= 0) & (cell[..., 2] < nz) & (idx < 0)
    flat = base + (cell[..., 0] * ny + cell[..., 1]) * nz + cell[..., 2]
    idx = torch.where(inside, flat, idx)
  return idx


def pack_bits(occ: torch.Tensor) -> torch.Tensor:
  """``[B, V]`` bool -> ``[B, V/8]`` uint8 (little-endian bit order)."""
  b, v = occ.shape
  weights = (1 << torch.arange(8, device=occ.device, dtype=torch.uint8))
  return (occ.view(b, v // 8, 8).to(torch.uint8) * weights).sum(-1, dtype=torch.uint8)


def unpack_bits(packed: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
  """``[..., V/8]`` uint8 -> ``[..., V]`` {0, 1} as ``dtype``."""
  shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
  bits = torch.remainder(packed.unsqueeze(-1) >> shifts, 2)  # "& 1" has no ONNX export
  return bits.flatten(-2).to(dtype)


def voxelize_points(points: torch.Tensor, valid: torch.Tensor, grids: tuple[VoxelGridCfg, ...] = GRIDS) -> torch.Tensor:
  """Occupancy ``[B, V]`` bool from points ``[B, N, 3]`` (grid frame). Used on the robot too."""
  b = points.shape[0]
  idx = voxel_index(points, grids)
  idx = torch.where(valid, idx, torch.full_like(idx, -1))
  occ = torch.zeros(b, total_voxels(grids) + 1, dtype=torch.bool, device=points.device)
  occ.scatter_(1, torch.where(idx < 0, total_voxels(grids), idx), True)
  return occ[:, :-1]


##
# Scan pattern.
##

JT128_MANUAL_ELEVATION_DEG = (
  -9.31, -8.28, -7.21, -6.23, -5.21, -4.27, -3.30, -2.39, -1.46, -0.58, 0.32, 1.18, 2.04, 2.89, 3.73, 4.56,
  5.39, 6.18, 7.00, 7.78, 8.59, 9.35, 10.15, 10.90, 11.69, 12.42, 13.21, 13.93, 14.71, 15.43, 16.19, 16.91,
  17.62, 18.34, 19.09, 19.80, 20.54, 21.24, 21.98, 22.68, 23.42, 24.12, 24.84, 25.54, 26.26, 26.96, 27.68, 28.37,
  29.09, 29.78, 30.49, 31.18, 31.89, 32.58, 33.29, 33.98, 34.69, 35.38, 36.09, 36.77, 37.48, 38.17, 38.88, 39.56,
  40.27, 40.97, 41.67, 42.37, 43.07, 43.77, 44.47, 45.17, 45.88, 46.58, 47.29, 47.99, 48.70, 49.41, 50.12, 50.83,
  51.56, 52.27, 52.99, 53.70, 54.43, 55.15, 55.88, 56.60, 57.34, 58.07, 58.81, 59.55, 60.29, 61.04, 61.79, 62.55,
  63.34, 64.00, 64.83, 65.48, 66.34, 66.98, 67.87, 68.48, 69.41, 69.99, 70.97, 71.51, 72.55, 73.04, 74.14, 74.56,
  75.42, 76.12, 77.19, 77.91, 79.01, 79.75, 80.89, 81.67, 82.84, 83.65, 84.87, 85.73, 86.96, 87.89, 88.71, 89.12,
)
"""Design elevation of the 128 firing channels, bottom to top (Hesai JT128 user
manual J01-en-241210, Appendix A, pp. 57-63; channel numbers 2, 4, ..., 256).
Elevation is measured from the plane perpendicular to the spin axis (sensor z),
positive towards the axis (section 3.1.4.1), so the polar angle from the dome
axis is ``90 - elevation``: 0.9 to 99.3 deg. The product page instead gives
360 x 189 deg, 0.4 x 0.74 deg, 1.152 M pts/s (= 128 x 900 x 10 Hz): 128
channels evenly over polar 0-94.5 deg, the ``uniform`` table. Which one the
A2 Pro's units follow is unknown (each unit has its own angle correction file)."""


@dataclass
class DomeLidarPatternCfg:
  """Beams of a dome LiDAR spinning about its own z axis, one sector per policy step.

  JT128 (product page): 128 channels from the axis (polar 0) to 94.5 deg off
  it (360 x 189 deg field of view), 0.4 deg azimuth steps (900 per
  revolution), 10 Hz. The simulation keeps every ``ring_stride``-th channel and
  ``column_stride``-th column, offset at random each revolution (on the robot,
  the same subset of the real cloud is kept: ``subsample_mask`` /
  ``AngleSubsampler``), so that the grids have the same density in simulation
  and on the robot. ``sectors`` policy steps make one grid (100 ms); with
  ``PatternRandomizationCfg`` the channel table and the spin rate vary per
  episode, the ray count does not.
  """

  polar_max_deg: float = 94.5
  channels: int = 128
  columns: int = 900
  ring_stride: int = 3
  column_stride: int = 6
  sectors: int = 5

  @property
  def sim_rings(self) -> int:
    return self.channels // self.ring_stride

  @property
  def sim_columns(self) -> int:
    return self.columns // self.column_stride

  @property
  def channel_step(self) -> float:
    return math.radians(self.polar_max_deg) / self.channels

  @property
  def column_step(self) -> float:
    return 2 * math.pi / self.sim_columns

  def channel_polar(self, table: str = "uniform") -> torch.Tensor:
    """``[channels]`` polar angle (rad) from the dome axis of each channel, nearest the axis first.

    Simulation channel ``i`` is the manual's channel number ``256 - 2 i``
    (Appendix A counts from the bottom, i.e. farthest from the axis)."""
    if table == "uniform":
      return (torch.arange(self.channels, dtype=torch.float32) + 0.5) * self.channel_step
    if table == "manual":
      assert self.channels == len(JT128_MANUAL_ELEVATION_DEG)
      return torch.deg2rad(90.0 - torch.tensor(JT128_MANUAL_ELEVATION_DEG, dtype=torch.float32)).flip(0)
    raise ValueError(f"unknown channel table {table!r}")

  def angles(self, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Polar and azimuth (rad) of the sector-0 rays, before the per-revolution offset."""
    assert self.sim_columns % self.sectors == 0, "columns per revolution must split into sectors"
    cols = self.sim_columns // self.sectors
    az = torch.arange(cols, device=device, dtype=torch.float32) * self.column_step
    polar = (torch.arange(self.sim_rings, device=device, dtype=torch.float32) * self.ring_stride + 0.5) * self.channel_step
    p, a = torch.meshgrid(polar, az, indexing="ij")
    return p.reshape(-1), a.reshape(-1)

  def generate_rays(self, mj_model, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    del mj_model
    p, a = self.angles(device)
    dirs = torch.stack((torch.sin(p) * torch.cos(a), torch.sin(p) * torch.sin(a), torch.cos(p)), dim=-1)
    return torch.zeros_like(dirs), dirs


@dataclass
class PatternRandomizationCfg:
  """Per episode and LiDAR: what is not known about the real JT128 scan (``LidarVoxelSensorCfg.pattern_dr``).

  - **Channel table**: the product page's (128 even over polar 0-94.5 deg) or
    the user manual's (Appendix A: uneven, polar 0.9-99.3 deg), plus a
    per-channel elevation error (each unit's angle correction file).
  - **Spin rate**: 10 Hz (product page, Gallant) or 20 Hz (the only rate in the
    manual, section 4.2). At 20 Hz a policy step sweeps 2/5 of a revolution,
    with every 2nd column; the second revolution of each 100 ms grid is offset
    by one column (and draws its own channel subset), so the 100 ms grid is the
    union of two revolutions at the same density, as ``AngleSubsampler`` builds
    it on the robot.
  - **Azimuth jitter** per ray, uniform +- ``azimuth_jitter_deg``: the robot
    keeps the native point nearest each simulated column (0.2-0.45 deg apart).
  - **Minimum range** (degraded only): returns closer than r_min dropped; the
    manual gives 0-25 m instrumented range and no blind zone, the driver may
    filter, the robot filters at ``deploy.MIN_RANGE`` (inside this range).
  - **Return dropout** (degraded only): per-episode rate instead of the fixed
    ``point_dropout`` (dark, wet or grazing surfaces, Strongest vs First return).

  Probabilities 0 or 1 pin a variant (evaluation, visual checks).
  """

  manual_table_prob: float = 0.5
  rate_20hz_prob: float = 0.5
  channel_jitter_deg: float = 0.15
  azimuth_jitter_deg: float = 0.2
  min_range: tuple[float, float] = (0.05, 0.3)
  point_dropout: tuple[float, float] = (0.0, 0.08)


PATTERN_PRESETS: dict[str, PatternRandomizationCfg | None] = {
  "off": None,
  "dr": PatternRandomizationCfg(),
  # One variant each, the other randomization at the old fixed values.
  **{
    f"{t}-{hz}": PatternRandomizationCfg(
      manual_table_prob=float(t == "manual"), rate_20hz_prob=float(hz == 20), channel_jitter_deg=0.0,
      azimuth_jitter_deg=0.0, min_range=(0.05, 0.05), point_dropout=(0.02, 0.02),
    )
    for t in ("uniform", "manual")
    for hz in (10, 20)
  },
}
"""``--lidar-pattern`` choices of the student scripts: ``off`` = the pre-2026-11-30 sensor."""


def subsample_mask(channel: torch.Tensor, column: torch.Tensor, pattern: DomeLidarPatternCfg, generator=None) -> torch.Tensor:
  """On the robot: keep the real points the simulation would have cast this revolution.

  ``channel`` (0-127) and ``column`` (0-899) index each point of one JT128
  revolution at 10 Hz / 0.4 deg; one random offset per revolution, as in
  simulation. Other spin rates or resolutions: ``AngleSubsampler``.
  """
  r0 = int(torch.randint(pattern.ring_stride, (1,), generator=generator))
  c0 = int(torch.randint(pattern.column_stride, (1,), generator=generator))
  return (channel % pattern.ring_stride == r0) & (column % pattern.column_stride == c0)


class AngleSubsampler:
  """On the robot, any spin rate / resolution: keep the points the simulation casts, by azimuth angle.

  Per 100 ms grid, one azimuth offset ``u``. At 10 Hz the single revolution
  keeps, per kept channel, the point nearest each azimuth ``u + k * step``
  (``step`` = 2.4 deg). At 20 Hz the first revolution keeps ``u + 2k * step``,
  the second ``u + (2k + 1) * step``, each with its own channel offset: the
  union is the 10 Hz subset, as ``LidarVoxelSensor`` casts it with
  ``pattern_dr``. Points are kept within half the native azimuth resolution of
  the lattice, i.e. about one point per lattice column and channel.
  """

  def __init__(self, pattern: DomeLidarPatternCfg, rate_hz: float = 10.0, native_res_deg: float = 0.4, generator=None):
    assert rate_hz in (10.0, 20.0), "the 100 ms grid is one 10 Hz or two 20 Hz revolutions"
    self.pattern, self.revs, self.gen = pattern, int(round(rate_hz / 10.0)), generator
    self.half = math.radians(native_res_deg) / 2
    self.rev = 0
    self.new_grid()

  def new_grid(self) -> None:
    self.u = float(torch.rand((), generator=self.gen)) * self.pattern.column_step
    self.rev = 0

  def mask(self, channel: torch.Tensor, azimuth: torch.Tensor) -> torch.Tensor:
    """Keep mask of one revolution's points: ``channel`` in the simulation's
    numbering (0 = nearest the dome axis, see ``DomeLidarPatternCfg.channel_polar``)
    and ``azimuth`` (rad, the driver's corrected azimuth of each point).

    Call once per revolution, in order; afterwards ``self.done`` is True when
    this revolution completes a 100 ms grid (voxelize the union of its revolutions)."""
    pat, k = self.pattern, self.revs
    r0 = int(torch.randint(pat.ring_stride, (1,), generator=self.gen))
    period = k * pat.column_step
    phase = torch.remainder(azimuth - self.u - self.rev * pat.column_step + self.half, period)
    keep = (channel % pat.ring_stride == r0) & (channel < pat.sim_rings * pat.ring_stride) & (phase < 2 * self.half)
    self.rev += 1
    self.done = self.rev == k
    if self.done:
      self.new_grid()
    return keep


