"""Summarize and export a recording of ``run_a2.py`` / ``record.py``.

  uv run python scripts/inspect_recording.py recordings/<date>              # summary
  uv run python scripts/inspect_recording.py recordings/<date> --export     # -> recordings/<date>/export/

Summary: per stream, records, rate, duration, size. Export:
- ``lowstate.npz``: t, q / dq / ddq / tau_est / temperature / voltage / motor errors
  (12 joints, policy order FL FR RL RR), IMU quat / gyro / acc / rpy, remote bytes, tick;
- ``lowcmd.npz``: t, q / dq / tau / kp / kd (policy order), mode;
- ``<sport state>.npz``: every numeric field of SportModeState (position, velocity, yaw speed, foot forces ...);
- ``policy.npz``: per 50 Hz step: t, mode, proprio (49), action, q_target, command,
  voxels (bit-packed, ``perception.lidar.unpack_bits``), ages, vel_est, loop_ms;
- ``<camera>/<t>.jpg``; ``<cloud>/<t>.npy`` (structured points, every ``--cloud-every``-th cloud).
"""

from __future__ import annotations

import argparse
import importlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from a2deploy import a2
from a2deploy.recorder import load, unpack_cloud


def idl_class(path: str):
  mod, name = path.rsplit(".", 1)
  return getattr(importlib.import_module(mod), name)


def numeric_fields(msg, prefix: str = "") -> dict:
  """Flatten an IDL message into {name: number | list of numbers}."""
  out = {}
  for k in msg.__annotations__:
    v = getattr(msg, k)
    if isinstance(v, (int, float, bool)):
      out[prefix + k] = v
    elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (int, float)):
      out[prefix + k] = list(v)
    elif hasattr(v, "__annotations__"):
      out.update(numeric_fields(v, prefix + k + "."))
  return out


def export_lowstate(recs, cls, path: Path) -> None:
  cols: dict[str, list] = {k: [] for k in ("t", "tick", "q", "dq", "ddq", "tau_est", "temperature", "vol", "motorstate", "quat", "gyro", "acc", "rpy", "imu_temp", "remote")}
  for t, p in recs:
    m = cls.deserialize(p)
    ms = m.motor_state
    cols["t"].append(t)
    cols["tick"].append(m.tick)
    for k in ("q", "dq", "ddq", "tau_est", "vol", "motorstate"):
      cols[k].append(a2.sdk_to_policy([getattr(ms[i], k) for i in range(12)]))
    cols["temperature"].append(a2.sdk_to_policy([max(ms[i].temperature) for i in range(12)]))
    imu = m.imu_state
    cols["quat"].append(imu.quaternion)
    cols["gyro"].append(imu.gyroscope)
    cols["acc"].append(imu.accelerometer)
    cols["rpy"].append(imu.rpy)
    cols["imu_temp"].append(imu.temperature)
    cols["remote"].append(np.array(bytearray(m.wireless_remote), np.uint8))
  np.savez_compressed(path, **{k: np.array(v) for k, v in cols.items()}, joints=np.array(a2.POLICY_JOINTS))


def export_lowcmd(recs, cls, path: Path) -> None:
  cols: dict[str, list] = {k: [] for k in ("t", "q", "dq", "tau", "kp", "kd", "mode")}
  for t, p in recs:
    m = cls.deserialize(p)
    cols["t"].append(t)
    for k in ("q", "dq", "tau", "kp", "kd", "mode"):
      cols[k].append(a2.sdk_to_policy([getattr(m.motor_cmd[i], k) for i in range(12)]))
  np.savez_compressed(path, **{k: np.array(v) for k, v in cols.items()}, joints=np.array(a2.POLICY_JOINTS))


def export_generic(recs, cls, path: Path) -> None:
  rows = [dict(t=t, **numeric_fields(cls.deserialize(p))) for t, p in recs]
  keys = rows[0].keys() if rows else []
  np.savez_compressed(path, **{k.replace(".", "_"): np.array([r.get(k) for r in rows]) for k in keys})


def export_policy(recs, path: Path) -> None:
  rows = [pickle.loads(p) for _, p in recs]
  out = {}
  for k in rows[0]:
    vals = [r[k] for r in rows]
    ref = next((v for v in vals if v is not None), None)
    if isinstance(ref, np.ndarray):
      vals = [v if v is not None else np.full_like(ref, np.nan if ref.dtype.kind == "f" else 0) for v in vals]
    out[k] = np.array(vals)
  np.savez_compressed(path, **out)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("session")
  ap.add_argument("--export", action="store_true")
  ap.add_argument("--cloud-every", type=int, default=10, help="export every n-th cloud (raw clouds are big)")
  a = ap.parse_args()
  d = Path(a.session)
  if not d.is_dir():
    sys.exit(f"no session at {d}")
  if (d / "session.json").exists():
    s = json.loads((d / "session.json").read_text())
    print(f"session {d}: {s.get('script')} git {str(s.get('git'))[:8]} args {s.get('args')}")
  print(f"{'stream':28s} {'kind':7s} {'records':>8s} {'Hz':>7s} {'s':>7s} {'MB':>8s}")
  ex = d / "export"
  for meta in sorted(d.glob("*.json")):
    if meta.name == "session.json":
      continue
    name, info = meta.stem, json.loads(meta.read_text())
    binf = d / f"{name}.bin"
    if not binf.exists():
      continue
    ts = [t for t, _ in load(binf)]
    dur = ts[-1] - ts[0] if len(ts) > 1 else 0.0
    print(f"{name:28s} {info['kind']:7s} {len(ts):8d} {(len(ts) - 1) / dur if dur else 0:7.1f} {dur:7.1f} {binf.stat().st_size / 1e6:8.1f}")
    if not a.export or not ts:
      continue
    ex.mkdir(exist_ok=True)
    kind = info["kind"]
    if kind == "dds":
      cls = idl_class(info["idl"])
      recs = load(binf)
      if cls.__name__ == "LowState_":
        export_lowstate(recs, cls, ex / f"{name}.npz")
      elif cls.__name__ == "LowCmd_":
        export_lowcmd(recs, cls, ex / f"{name}.npz")
      elif "Image" in cls.__name__:
        (ex / name).mkdir(exist_ok=True)
        for t, p in recs:
          m = cls.deserialize(p)
          data = np.array(m.data, np.uint8)
          if hasattr(m, "format"):
            (ex / name / f"{t:.3f}.{'png' if 'png' in m.format else 'jpg'}").write_bytes(data.tobytes())
          else:
            np.save(ex / name / f"{t:.3f}_{m.encoding}_{m.height}x{m.width}.npy", data)
      else:
        export_generic(recs, cls, ex / f"{name}.npz")
    elif kind == "jpeg":
      (ex / name).mkdir(exist_ok=True)
      for t, p in load(binf):
        (ex / name / f"{t:.3f}.jpg").write_bytes(p)
    elif kind == "cloud":
      (ex / name).mkdir(exist_ok=True)
      for i, (t, p) in enumerate(load(binf)):
        if i % a.cloud_every == 0:
          _, pts = unpack_cloud(p)
          np.save(ex / name / f"{t:.3f}.npy", pts)
    elif kind == "pickle" and name == "policy":
      export_policy(load(binf), ex / "policy.npz")
  if a.export:
    print(f"exported to {ex}")


if __name__ == "__main__":
  main()
