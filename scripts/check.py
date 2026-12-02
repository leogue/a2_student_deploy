"""Check this kit before going to the robot (no robot needed).

  uv run python scripts/check.py

1. CRC of the motor commands = Unitree's (unitree_sdk2py's packing + bit-by-bit crc32_core);
2. joint maps, remote parsing, gravity;
3. recorder round trip;
4. LiDAR grid and policy actions = those of the training repo on the same inputs
   (``tests/reference.npz``, written by Romulus-Adopt-AI with its own code).
"""

from __future__ import annotations

import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from a2deploy import a2

ROOT = Path(__file__).resolve().parents[1]
ok = True


def check(name: str, cond, detail: str = "") -> None:
  global ok
  ok &= bool(cond)
  print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")


def main() -> None:
  from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
  from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
  from unitree_sdk2py.utils.crc import CRC

  # 1. CRC.
  sdk, rng, same = CRC(), np.random.default_rng(0), True
  for k in range(5):
    m = unitree_hg_msg_dds__LowCmd_()
    m.mode_pr, m.mode_machine = k % 2, 1
    for i in range(35):
      c = m.motor_cmd[i]
      c.mode = int(i < 12)
      c.q, c.dq, c.tau, c.kp, c.kd = (float(v) for v in rng.normal(size=5))
    same &= sdk._crc_py(sdk._CRC__PackHGLowCmd(m)) == a2.lowcmd_crc(m)
  check("motor command CRC = Unitree's", same)

  # 2. Maps, remote, gravity.
  check("joint map", all(a2.SDK_JOINTS[a2.JOINT_IDS_MAP[i]] == a2.POLICY_JOINTS[i] for i in range(12)))
  x = np.arange(12, dtype=np.float32)
  check("sdk <-> policy order", np.array_equal(a2.sdk_to_policy(a2.policy_to_sdk(x)), x))
  raw = struct.pack("<2sH5f16s", b"\0\0", (1 << 5) | (1 << 9), 0.1, 0.2, 0.3, 0.0, 0.5, b"\0" * 16)
  r = a2.parse_remote(list(raw))
  check("remote L2 + B, sticks", r["L2"] and r["B"] and not r["A"] and math.isclose(r["ly"], 0.5, rel_tol=1e-6))
  c, s = math.cos(0.1), math.sin(0.1)  # 0.2 rad nose-down pitch: gravity seen forward (+x), as mjlab
  check("projected gravity", np.allclose(a2.projected_gravity([c, 0, s, 0]), [math.sin(0.2), 0, -math.cos(0.2)], atol=1e-5))

  # 3. Recorder.
  from a2deploy.recorder import Recorder, load

  with tempfile.TemporaryDirectory() as d:
    rec = Recorder(d)
    st = unitree_hg_msg_dds__LowState_()
    st.motor_state[3].q = 1.25
    rec.write("lowstate", st.serialize(), 1.0)
    rec.close()
    ((t, p),) = load(Path(d) / "lowstate.bin")
    check("recorder round trip", t == 1.0 and LowState_.deserialize(p).motor_state[3].q == 1.25)

  # 4. Same grid and actions as the training repo.
  from a2deploy.control import StudentRunner
  from a2deploy.lidar import LidarGridBuilder, cloud_points

  ref = np.load(ROOT / "tests/reference.npz")
  grids = []
  for lidar, name in ((0, "front"), (1, "rear")):
    b = LidarGridBuilder(lidar, rate="10", log=lambda *_: None)
    torch.manual_seed(lidar)
    grids.append(b.process(*cloud_points(ref[f"cloud_{name}"]), [0.9997, 0.0, 0.025, 0.0], 0.0)[0].numpy())
    check(f"{name} LiDAR grid = training repo", np.array_equal(grids[-1], ref[f"grid_{name}"]), f"({int(np.unpackbits(grids[-1]).sum())} voxels)")
  vox = torch.from_numpy(grids[0] | grids[1])[None]
  for path in ("models/a2_student_ft6_6700.pt", "models/a2_student_ft6_6700.onnx"):
    try:
      pol = StudentRunner(str(ROOT / path))
    except ImportError:
      print(f"[skip] {path}: onnxruntime not installed (optional)")
      continue
    acts = np.stack([pol(ref["proprio"][i], vox) for i in range(5)])
    err = float(np.abs(acts - ref["actions"]).max())
    check(f"policy actions = training repo ({Path(path).suffix})", err < 1e-4, f"(max diff {err:.1e} over 5 recurrent steps)")

  print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
