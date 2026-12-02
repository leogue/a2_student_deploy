"""First thing to run on the real A2: what can the laptop see? Read-only, never commands anything.

  uv run python scripts/discover.py                 # finds the 192.168.123.x interface itself
  uv run python scripts/discover.py --iface en7
  uv run python scripts/discover.py --iface lo0     # against scripts/mock_robot.py

Setup: cable on the robot's "Ethernet 1" port (PC1 switch, control network);
laptop address 192.168.123.222/24, e.g. on macOS:
  sudo ifconfig en7 inet 192.168.123.222 netmask 255.255.255.0
  (or System Settings > Network > the USB/Thunderbolt Ethernet > Manual)

Checks, in order: interface; ping PC1 (.161, motors) and PC2 (.162);
every DDS topic published (name, type); ``rt/lowstate``: rate,
``mode_machine``, the 12 joints (policy names: move a leg by hand and see
which line changes), IMU, motor temperatures / errors, remote; locomotion
service state; each PointCloud2 topic: rate, points, fields, frame, and the
floor seen through the front and the rear LiDAR mount (the right mount gives
a flat floor: -0.33 m standing, about -0.15 m lying); cameras (Unitree video
services). Writes a report, images and the suggested ``run_a2.py`` command to
``outputs/real/discover/<date>/``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from a2deploy import a2

LINES: list[str] = []


def say(s: str = "") -> None:
  print(s, flush=True)
  LINES.append(s)


def find_iface() -> str | None:
  out = subprocess.run(["ifconfig"], capture_output=True, text=True).stdout
  iface = None
  for line in out.splitlines():
    m = re.match(r"^(\S+):", line)
    if m:
      iface = m.group(1)
    if "inet 192.168.123." in line:
      return iface
  return None


def ping(ip: str) -> bool:
  return subprocess.run(["ping", "-c", "2", "-t", "2", ip], capture_output=True).returncode == 0


def rate_of(ts: list[float]) -> float:
  return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--iface", default=None)
  ap.add_argument("--seconds", type=float, default=4.0, help="listening time per check")
  ap.add_argument("--out", default=None)
  ap.add_argument("--box-ahead", action="store_true", help="a box stands ~1 m in front of the robot: tells the front LiDAR from the rear one")
  a = ap.parse_args()
  out = Path(a.out or f"outputs/real/discover/{time.strftime('%Y%m%d-%H%M%S')}")
  out.mkdir(parents=True, exist_ok=True)

  # 1. Network.
  say("== network")
  iface = a.iface or find_iface()
  if iface is None:
    say("no interface with a 192.168.123.x address. Cable on the robot's Ethernet 1 port, then e.g.:")
    say("  sudo ifconfig en7 inet 192.168.123.222 netmask 255.255.255.0   (en7: your Ethernet adapter, see ifconfig)")
    sys.exit(1)
  say(f"interface {iface}")
  if iface not in ("lo0", "lo"):
    for name, ip in (("PC1 (motors)", a2.PC1_IP), ("PC2 (development)", a2.PC2_IP)):
      say(f"ping {name} {ip}: {'ok' if ping(ip) else 'NO ANSWER'}")

  # 2. DDS topics.
  a2.init_dds(iface)
  say(f"\n== DDS topics ({a.seconds:.0f} s)")
  topics = a2.list_publications(a.seconds)
  for name in sorted(topics):
    say(f"  {name:45s} {topics[name]}")
  if not topics:
    say("  nothing: wrong interface, or the laptop is on the wrong network / port")
  (out / "topics.json").write_text(json.dumps(topics, indent=1))

  # 3. Low state.
  from unitree_sdk2py.core.channel import ChannelSubscriber
  from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

  say("\n== rt/lowstate")
  got: list = []
  sub = ChannelSubscriber("rt/lowstate", LowState_)
  sub.Init(lambda m: got.append((time.time(), m)), 0)
  time.sleep(min(a.seconds, 2.0))
  if not got:
    say("  no rt/lowstate (unitree_hg): no low-level access from here. "
        f"Low-state-like topics seen: {[t for t in topics if 'low' in t.lower()]}")
  else:
    st = got[-1][1]
    say(f"  {rate_of([t for t, _ in got]):.0f} Hz, mode_machine {st.mode_machine} (A2: 1), tick {st.tick}")
    q = a2.sdk_to_policy([st.motor_state[i].q for i in range(12)])
    tau = a2.sdk_to_policy([st.motor_state[i].tau_est for i in range(12)])
    temp = a2.sdk_to_policy([max(st.motor_state[i].temperature) for i in range(12)])
    err = a2.sdk_to_policy([st.motor_state[i].motorstate for i in range(12)])
    vol = a2.sdk_to_policy([st.motor_state[i].vol for i in range(12)])
    say(f"  {'joint (policy order)':18s} {'q':>7s} {'default':>7s} {'tau':>7s} {'temp':>5s} {'volt':>5s} {'err':>4s}")
    for i, n in enumerate(a2.POLICY_JOINTS):
      say(f"  {n:18s} {q[i]:7.3f} {a2.DEFAULT_POS[i]:7.2f} {tau[i]:7.2f} {temp[i]:5.0f} {vol[i]:5.1f} {int(err[i]):4d}")
    imu = st.imu_state
    say(f"  IMU quat {np.round(imu.quaternion, 3)} rpy (deg) {np.round(np.degrees(imu.rpy), 1)} gyro {np.round(imu.gyroscope, 3)} acc {np.round(imu.accelerometer, 2)}")
    say(f"  projected gravity {np.round(a2.projected_gravity(imu.quaternion), 3)} (flat: 0 0 -1)")
    r = a2.parse_remote(st.wireless_remote)
    say(f"  remote: {'active' if any(st.wireless_remote) else 'silent'}, buttons {[k for k, v in r.items() if v is True]}")
    np.savez(out / "lowstate_sample.npz", q=q, tau=tau, temp=temp, quat=np.array(imu.quaternion))

  # 4. Locomotion service (read-only request).
  say("\n== locomotion service")
  try:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    msc = MotionSwitcherClient()
    msc.SetTimeout(2.0)
    msc.Init()
    status, result = msc.CheckMode()
    if status != 0:
      say(f"  no answer (status {status})")
    else:
      say(f"  CheckMode: {result} ({'active: run_a2.py releases it' if result and result.get('name') else 'released'})")
  except Exception as e:  # noqa: BLE001
    say(f"  no answer ({e})")

  # 5. LiDAR clouds.
  from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

  from a2deploy.lidar import LIDAR_NAMES, LidarGridBuilder, cloud_points, floor_report
  from a2deploy.recorder import cloud_dtype, cloud_info

  clouds = [t for t, ty in topics.items() if "PointCloud2" in ty]
  say(f"\n== LiDAR clouds: {clouds or 'no PointCloud2 topic'}")
  quat = got[-1][1].imu_state.quaternion if got else [1.0, 0.0, 0.0, 0.0]
  guess, box_ahead = {}, {}
  for topic in clouds:
    msgs: list = []
    lock = threading.Lock()

    def on_cloud(m, msgs=msgs):
      with lock:
        msgs.append((time.time(), m))
        del msgs[:-3]  # keep the last ones only

    times: list = []
    s = ChannelSubscriber(topic, PointCloud2_)
    s.Init(lambda m, msgs=msgs, times=times: (times.append(time.time()), on_cloud(m)), 0)
    time.sleep(a.seconds)
    s.Close()
    if not msgs:
      say(f"  {topic}: no message in {a.seconds:.0f} s")
      continue
    m = msgs[-1][1]
    info = cloud_info(m)
    pts = np.frombuffer(bytes(m.data), dtype=cloud_dtype(info["fields"], info["point_step"], info["big_endian"]), count=info["width"] * info["height"])
    xyz, ring = cloud_points(pts)
    say(f"  {topic}: {rate_of(times):.1f} Hz, {len(pts)} points ({len(xyz)} valid), frame '{info['frame_id']}', fields {[f[0] for f in info['fields']]}")
    say(f"    xyz range min {np.round(xyz.min(0), 2)} max {np.round(xyz.max(0), 2)}, ring {'field: ' + str((ring.min(), ring.max())) if ring is not None else 'NONE'}")
    # Frame (sensor / base): the one giving a flat floor. Front / rear: the floor cannot tell (both domes
    # face outwards, symmetric); names first, else a box ~1 m in front of the robot (--box-ahead).
    best, ahead = None, {}
    for lidar in (0, 1):
      for frame in ("sensor", "base"):
        b = LidarGridBuilder(lidar, rate="10", frame=frame, log=lambda *_: None)
        b.process(xyz, ring, quat, 0.0)
        g = b.last_points.numpy() if b.version else np.zeros((0, 3))
        rep = floor_report(g) if len(g) else "no grid"
        zfloor = np.percentile(g[:, 2], 5) if len(g) else 0.0
        box = int(((g[:, 0] > 0.5) & (g[:, 0] < 2.0) & (np.abs(g[:, 1]) < 0.6) & (g[:, 2] > zfloor + 0.08)).sum()) if len(g) else 0
        ahead[(lidar, frame)] = box
        say(f"    as {LIDAR_NAMES[lidar]:11s} points in {frame:6s} frame: {rep}; {box} points above the floor 0.5-2 m ahead")
        mt = re.search(r"slope x (-?[\d.]+) deg, y (-?[\d.]+)", rep)
        if mt:
          score = abs(float(mt.group(1))) + abs(float(mt.group(2)))
          if best is None or score < best[0]:
            best = (score, lidar, frame)
    if best is not None:
      frame = best[2]
      label = f"{topic} {info['frame_id']}".lower()
      if "front" in label and not ("rear" in label or "back" in label):
        lidar, why = 0, "name"
      elif "rear" in label or "back" in label:
        lidar, why = 1, "name"
      else:
        lidar, why = None, "unknown"
      guess[topic] = (best[0], lidar, frame)
      box_ahead[topic] = ahead[(0, frame)]  # box points ahead if this cloud is the front one
      who = LIDAR_NAMES[lidar] if lidar is not None else "front or rear: from the names, unknown"
      say(f"    -> points in the {frame} frame (flattest floor); {who}" + (f" (from the {why})" if lidar is not None else ""))
    with open(out / f"cloud_{topic.replace('/', '_')}.npy", "wb") as f:
      np.save(f, pts)

  # Front / rear from the box: the front cloud, read through the front mount, has the box ahead; the
  # rear one, read through the front mount, has it behind (nothing ahead). Compared across the clouds.
  unknown = [t for t, g in guess.items() if g[1] is None]
  if unknown and a.box_ahead and len(box_ahead) == 2:
    (t_hi, n_hi), (t_lo, n_lo) = sorted(box_ahead.items(), key=lambda kv: -kv[1])
    if n_hi >= 30 and n_hi > 4 * n_lo:
      guess[t_hi] = (guess[t_hi][0], 0, guess[t_hi][2])
      guess[t_lo] = (guess[t_lo][0], 1, guess[t_lo][2])
      say(f"  box ahead: {t_hi} is the front LiDAR ({n_hi} points vs {n_lo})")
    else:
      say(f"  box ahead: not conclusive ({dict(box_ahead)}); move the box to ~1 m, in the middle")
  elif unknown:
    say("  front / rear not in the names: put a box (>= 20 cm) ~1 m in front of the robot, rerun with --box-ahead")

  # 6. Cameras.
  say("\n== cameras (Unitree video services)")
  from a2deploy.sensors import VIDEO_CLIENTS, _cls

  for name, (module, cls_name) in VIDEO_CLIENTS.items():
    try:
      c = _cls(module, cls_name)()
      c.SetTimeout(2.0)
      c.Init()
      code, data = c.GetImageSample()
    except Exception as e:  # noqa: BLE001
      code, data = -1, str(e)
    if code == 0 and data:
      (out / f"{name}.jpg").write_bytes(bytes(bytearray(data)))
      say(f"  {name} ({cls_name}): image saved ({len(data)} bytes)")
    else:
      say(f"  {name} ({cls_name}): no image (code {code})")
  images = [t for t, ty in topics.items() if "Image" in ty]
  say(f"  image topics on DDS: {images or 'none'}")

  # 7. Summary.
  say("\n== summary")
  front = next((t for t, g in guess.items() if g[1] == 0), None)
  rear = next((t for t, g in guess.items() if g[1] == 1 and t != front), None)
  if len(clouds) == 2 and (front is None) != (rear is None):  # one identified: the other is the other
    other = next(t for t in clouds if t not in (front, rear))
    front, rear = (front, other) if front else (other, rear)
  frames = {g[2] for g in guess.values()}
  cmd = f"uv run python scripts/run_a2.py --iface {iface}"
  if front:
    cmd += f" --front {front}"
  if rear:
    cmd += f" --rear {rear}"
  if frames == {"base"}:
    cmd += " --lidar-frame base"
  say(f"motors: {'OK, low-level access from the laptop' if got else 'NOT reachable'}")
  say(f"LiDARs: front {front}, rear {rear}" + ("" if front and rear else "  (check the floor lines above; set --front / --rear by hand)"))
  say(f"next: {cmd} --dry-run")
  (out / "report.txt").write_text("\n".join(LINES) + "\n")
  say(f"report: {out}/report.txt")


if __name__ == "__main__":
  main()
