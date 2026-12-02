"""Student policy: voxel CNN (z as channels) + proprioception -> LSTM -> joint targets.

Architecture (docs/student.md):

  near grid 40x32x40 (5 cm) -> 2D CNN over (x, y), the 40 z slices as channels -> 256
  far grid 12x16x20 (10 cm)  -> small 2D CNN                                    -> 64
  proprioception + command + LiDAR ages (normalized)                           -> MLP 128
  -> LSTM 2 x 256 -> MLP 256-128 -> 12 actions (same action space as the experts)
                  -> auxiliary heads: base linear velocity (3), floor heightscan (187)

Z as channels (Gallant): occupancy is sparse along z and dense in (x, y);
dense 2D convolutions are cheaper than 3D and did better in their ablation.
"""

from __future__ import annotations

import torch
from torch import nn

from a2deploy.grid import GRIDS, grid_offsets, unpack_bits


class RunningNorm(nn.Module):
  """Mean/std normalizer updated from training batches, frozen in eval/export."""

  def __init__(self, n: int, eps: float = 1e-2):
    super().__init__()
    self.register_buffer("mean", torch.zeros(n))
    self.register_buffer("var", torch.ones(n))
    self.register_buffer("count", torch.tensor(1e-4))
    self.eps = eps

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    x = x.reshape(-1, x.shape[-1])
    n = x.shape[0]
    m, v = x.mean(0), x.var(0, unbiased=False)
    tot = self.count + n
    delta = m - self.mean
    self.mean += delta * n / tot
    self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
    self.count = tot

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / (self.var.sqrt() + self.eps)


def _conv(cin: int, cout: int, stride: int) -> nn.Sequential:
  return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.ELU())


class VoxelEncoder(nn.Module):
  def __init__(self):
    super().__init__()
    near, far = GRIDS
    nx, ny, nz = near.shape
    self.near = nn.Sequential(_conv(nz, 64, 2), _conv(64, 96, 2), _conv(96, 128, 2), nn.Flatten())
    fx, fy, fz = far.shape
    self.far = nn.Sequential(_conv(fz, 32, 1), _conv(32, 64, 2), _conv(64, 64, 2), nn.Flatten())
    with torch.no_grad():
      n_near = self.near(torch.zeros(1, nz, nx, ny)).shape[-1]
      n_far = self.far(torch.zeros(1, fz, fx, fy)).shape[-1]
    self.near_out = nn.Sequential(nn.Linear(n_near, 256), nn.ELU())
    self.far_out = nn.Sequential(nn.Linear(n_far, 64), nn.ELU())
    self.out_dim = 256 + 64

  def forward(self, packed: torch.Tensor) -> torch.Tensor:
    """``packed``: ``[B, V/8]`` uint8."""
    occ = unpack_bits(packed, torch.bfloat16 if torch.is_autocast_enabled() else torch.float32)
    feats = []
    for g, base, conv, out in zip(GRIDS, grid_offsets(), (self.near, self.far), (self.near_out, self.far_out)):
      nx, ny, nz = g.shape
      vox = occ[:, base : base + g.num_voxels].view(-1, nx, ny, nz).permute(0, 3, 1, 2)
      feats.append(out(conv(vox)))
    return torch.cat(feats, -1)


class StudentPolicy(nn.Module):
  def __init__(self, num_proprio: int, num_actions: int = 12, hidden: int = 256, layers: int = 2, num_aux: int = 190):
    super().__init__()
    self.num_proprio = num_proprio
    self.norm = RunningNorm(num_proprio)
    self.vox = VoxelEncoder()
    self.proprio = nn.Sequential(nn.Linear(num_proprio, 128), nn.ELU())
    self.rnn = nn.LSTM(self.vox.out_dim + 128, hidden, num_layers=layers)
    self.head = nn.Sequential(nn.Linear(hidden + 128, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, num_actions))
    self.aux = nn.Sequential(nn.Linear(hidden, 256), nn.ELU(), nn.Linear(256, num_aux))
    self.hidden, self.layers = hidden, layers

  def initial_state(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    z = torch.zeros(self.layers, batch, self.hidden, device=device)
    return z, z.clone()

  def encode(self, proprio: torch.Tensor, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = self.proprio(self.norm(proprio))
    return torch.cat((self.vox(packed), p), -1), p

  def step(self, proprio, packed, state):
    """One control step for ``B`` robots: returns (action, aux, new state)."""
    x, p = self.encode(proprio, packed)
    out, state = self.rnn(x.unsqueeze(0), state)
    out = out.squeeze(0)
    return self.head(torch.cat((out, p), -1)), self.aux(out), state

  def sequence(self, proprio, packed, state, dones):
    """``[T, B, ...]`` inputs, ``dones[t]`` = episode ended after step t (hidden reset before t+1).

    Returns actions ``[T, B, A]`` and aux ``[T, B, K]``.
    """
    t_len, b = proprio.shape[:2]
    x, p = self.encode(proprio.flatten(0, 1), packed.flatten(0, 1))
    x, p = x.view(t_len, b, -1), p.view(t_len, b, -1)
    h, c = state
    outs = []
    x = x.float()
    with torch.autocast("cuda", enabled=False):  # cuDNN LSTM in fp32
      for t in range(t_len):
        o, (h, c) = self.rnn(x[t : t + 1], (h, c))
        outs.append(o[0])
        keep = (~dones[t]).float().view(1, b, 1)
        h, c = h * keep, c * keep
    out = torch.stack(outs)
    return self.head(torch.cat((out, p.to(out.dtype)), -1)), self.aux(out)
