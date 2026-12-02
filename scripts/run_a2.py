"""The LiDAR student on the real A2, from the laptop (official SDK, nothing runs on the robot); records everything.

  uv run python scripts/run_a2.py --iface en7 --front rt/<front cloud> --rear rt/<rear cloud> --dry-run
  uv run python scripts/run_a2.py --iface en7 --front ... --rear ...
  (``discover.py`` prints the exact command for your robot)

States (keys + Enter in this terminal; remote buttons once Unitree's controller is released):

  LISTEN   Unitree's own controller drives the robot (walk it with the remote); we only
           listen, record and, in --dry-run, run the policy "in its head".
  's'      -> STAND: releases Unitree's controller (lay the robot down first!), then 2 s to
           the lying pose and 2 s to the default pose (Kp 200, Kd 5).    remote: L2+Up
  'p'      -> POLICY (from STAND): the student, Kp 100/100/150, Kd 4/4/6; left stick
           vx / vy, right stick yaw (or --cmd).                            remote: R2+A
  'd'      -> DAMP: Kp 0, Kd 10, the robot sinks slowly.                   remote: L2+B
  'q' / Ctrl-C: DAMP 0.5 s, stop, save.

Automatic DAMP: tilt > 1 rad, no robot state for 0.1 s, LiDAR grid older than
0.5 s in POLICY; the 500 Hz command thread damps on its own if this loop stalls 0.1 s.
``--dry-run``: nothing is ever published on ``rt/lowcmd`` and Unitree's controller stays on.

Recorded in ``recordings/<date>/`` (``inspect_recording.py`` to summarize / export):
rt/lowstate (joints q, dq, ddq, estimated torque, temperature, voltage, motor
errors, IMU, remote), rt/lowcmd (every motor command on the bus, ours
included), sport-mode states, every LiDAR cloud (raw), camera images, image
topics, and per policy step: observation, action, targets, command, voxel grid,
LiDAR ages, estimated velocity, loop timing.
"""

from __future__ import annotations

import argparse
import json
import signal
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from a2deploy import a2
from a2deploy.lidar import union


def keyboard(q: queue.Queue) -> None:
  for line in sys.stdin:
    q.put(line.strip().lower())


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--iface", required=True, help="laptop interface on 192.168.123.x (lo0 for mock_robot.py)")
  ap.add_argument("--front", default=None, help="DDS topic of the front LiDAR cloud")
  ap.add_argument("--rear", default=None, help="DDS topic of the rear LiDAR cloud")
  ap.add_argument("--lidar-frame", choices=("sensor", "base"), default="sensor")
  ap.add_argument("--lidar-rate", choices=("auto", "10", "20"), default="auto")
  ap.add_argument("--policy", default="models/a2_student_ft6_6700.pt")
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--no-release", action="store_true", help="do not call the motion switcher (mock robot)")
  ap.add_argument("--vx-max", type=float, default=0.5)
  ap.add_argument("--vy-max", type=float, default=0.3)
  ap.add_argument("--wz-max", type=float, default=0.6)
  ap.add_argument("--cmd", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"))
  ap.add_argument("--stand-time", type=float, default=2.0)
  ap.add_argument("--max-tilt", type=float, default=1.0)
  ap.add_argument("--out", default=None, help="session folder (default recordings/<date>)")
  ap.add_argument("--camera-hz", type=float, default=10.0, help="0: no camera polling")
  ap.add_argument("--lidar-record", choices=("raw", "off"), default="raw")
  a = ap.parse_args()
  signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))  # kill = Ctrl-C: damp, save

  session = Path(a.out or f"recordings/{time.strftime('%Y%m%d-%H%M%S')}")
  session.mkdir(parents=True, exist_ok=True)
  a2.init_dds(a.iface)
  topics = a2.list_publications(2.0)
  commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  (session / "session.json").write_text(json.dumps({"script": "run_a2.py", "args": vars(a), "git": commit, "topics": topics, "start": time.time()}, indent=1))

  from a2deploy.control import A2Robot, ObsBuilder, StudentRunner
  from a2deploy.recorder import Recorder
  from a2deploy.sensors import Sensors

  for t in (a.front, a.rear):
    if t and t not in topics:
      print(f"[run] warning: {t} not published (yet?)", flush=True)
  sensors = Sensors(a.iface, session, topics, a.front, a.rear, a.camera_hz, a.lidar_record, a.lidar_rate, a.lidar_frame)
  rec = Recorder(session)
  rec.add_stream("policy", "pickle", fields="t mode proprio action q_target command voxels ages vel_est loop_ms")
  robot = A2Robot()
  policy = StudentRunner(a.policy)
  obs = ObsBuilder()
  use_lidar = a.front is not None or a.rear is not None
  keys: queue.Queue = queue.Queue()
  threading.Thread(target=keyboard, args=(keys,), daemon=True).start()

  print(f"[run] session {session} | policy {a.policy} | {'DRY RUN' if a.dry_run else 'LIVE'}", flush=True)
  if robot.wait_state() is None:
    sensors.close()
    sys.exit("[run] no rt/lowstate: run discover.py")
  print(f"[run] robot state ok (mode_machine {robot.latest()[0].mode_machine}); keys: s p d q + Enter", flush=True)

  mode, t_mode, stand_from, released = "LISTEN", time.monotonic(), None, a.no_release
  prev: dict = {}
  action = np.zeros(12, np.float32)
  next_t, last_print, t_loop = time.perf_counter(), 0.0, time.perf_counter()

  def enter(m: str) -> None:
    nonlocal mode, t_mode, stand_from, released
    if m == mode:
      return
    if m == "STAND" and not released:
      if a.dry_run:
        print("[run] dry run: Unitree's controller stays on (no STAND)", flush=True)
        return
      print("[run] releasing Unitree's controller ...", flush=True)
      a2.release_motion_service(lambda s: print(f"[run] {s}", flush=True))
      released = True
    print(f"[run] {mode} -> {m}", flush=True)
    mode, t_mode = m, time.monotonic()
    if m == "STAND":
      stand_from = a2.sdk_to_policy([robot.latest()[0].motor_state[i].q for i in range(12)])
    if m == "POLICY":
      policy.reset()
      obs.reset(sensors.poll().version)
    if m == "DAMP" and not a.dry_run and released:
      robot.damp()

  try:
    while True:
      st, age = robot.latest()
      grids = sensors.poll()
      # Inputs.
      rem = a2.parse_remote(st.wireless_remote)
      pressed = {k for k in ("A", "B", "up") if rem[k] and not prev.get(k)}
      prev = rem
      key = None
      while not keys.empty():
        key = keys.get()
      if key == "q":
        break
      if key == "d" or (released and rem["L2"] and "B" in pressed):
        enter("DAMP")
      elif (key == "s" or (released and rem["L2"] and "up" in pressed)) and mode in ("LISTEN", "DAMP"):
        enter("STAND")
      elif (key == "p" or (released and rem["R2"] and "A" in pressed)) and mode == "STAND":
        if use_lidar and not all(grids.version[i] > 0 for i in range(2) if (a.front, a.rear)[i]):
          print("[run] POLICY refused: no LiDAR grid yet", flush=True)
        else:
          enter("POLICY")
      # Safety.
      grav = a2.projected_gravity(st.imu_state.quaternion)
      tilt = float(np.arccos(np.clip(-grav[2], -1.0, 1.0)))
      if mode in ("STAND", "POLICY"):
        if age > 0.1:
          print(f"[run] robot state lost ({age * 1000:.0f} ms)", flush=True)
          enter("DAMP")
        elif mode == "POLICY" and tilt > a.max_tilt:
          print(f"[run] tilt {np.degrees(tilt):.0f} deg", flush=True)
          enter("DAMP")
        elif mode == "POLICY" and use_lidar and time.time() - min(grids.t[i] for i in range(2) if (a.front, a.rear)[i]) > 0.5:
          print("[run] LiDAR grid older than 0.5 s", flush=True)
          enter("DAMP")
      # Command.
      if a.cmd is not None:
        command = np.array(a.cmd, np.float32)
      else:
        dz = lambda v: 0.0 if abs(v) < 0.05 else v  # noqa: E731
        command = np.array([dz(rem["ly"]) * a.vx_max, -dz(rem["lx"]) * a.vy_max, -dz(rem["rx"]) * a.wz_max], np.float32)
      # Policy: in POLICY, and every step of a dry run ("in its head").
      vox = union(grids.packed)
      proprio, q_t = None, None
      if mode == "POLICY" or a.dry_run:
        proprio = obs.proprio(st, command, grids.version)
        action = policy(proprio, vox)
        obs.last_action = action.astype(np.float32)
        obs.step += 1
      # Output.
      if mode == "STAND":
        t = time.monotonic() - t_mode
        r1, r2 = min(1.0, t / a.stand_time), min(1.0, max(0.0, t / a.stand_time - 1.0))
        q_t = (1 - r1) * stand_from + r1 * a2.LIE_POS if r2 <= 0 else (1 - r2) * a2.LIE_POS + r2 * a2.DEFAULT_POS
        if not a.dry_run:
          robot.pd(q_t, a2.STAND_KP, a2.STAND_KD)
      elif mode == "POLICY":
        q_t = a2.DEFAULT_POS + a2.ACTION_SCALE * action
        if not a.dry_run:
          robot.pd(q_t, a2.KP, a2.KD)
      # Record.
      now = time.perf_counter()
      rec.write_pickle("policy", {
        "t": time.time(), "mode": mode, "proprio": proprio, "action": action.copy() if proprio is not None else None,
        "q_target": q_t, "command": command, "voxels": vox[0].numpy() if use_lidar else None,
        "ages": None if proprio is None else proprio[-2:].copy(), "vel_est": policy.aux.copy(), "loop_ms": (now - t_loop) * 1000,
      })
      t_loop = now
      if time.monotonic() - last_print > 1.0:
        last_print = time.monotonic()
        nv = int(np.unpackbits(vox.numpy()).sum())
        print(f"[{mode:6s}] state {age * 1000:3.0f} ms tilt {np.degrees(tilt):4.1f} cmd {command.round(2)} voxels {nv:5d} grids {grids.version} "
              f"|a| {np.abs(action).max():.2f} v_est {policy.aux.round(2)} | rec {rec.bytes / 1e6:.0f} MB", flush=True)
      # 50 Hz.
      next_t += a2.STEP_DT
      dt = next_t - time.perf_counter()
      if dt > 0:
        time.sleep(dt)
      else:
        next_t = time.perf_counter()
  except KeyboardInterrupt:
    pass
  finally:
    print("[run] stopping (damping if we were driving the motors)", flush=True)
    robot.close()
    rec.close()
    sensors.close()
    print(f"[run] saved {session}", flush=True)


if __name__ == "__main__":
  main()
