"""Record everything the A2 publishes, without controlling it (Unitree's controller and remote drive it).

  uv run python scripts/record.py --iface en7 [--seconds 120] [--camera-hz 10] [--lidar-record raw|off]

Same recording as ``run_a2.py`` (``recordings/<date>/``): rt/lowstate (joints,
torques, temperatures, IMU, remote), rt/lowcmd, sport-mode state (Unitree's
own state estimate: position, velocity), every PointCloud2 topic (raw), camera
images, image topics. Ctrl-C to stop. ``inspect_recording.py`` to look at it.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import time
from pathlib import Path

from a2deploy import a2


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--iface", required=True)
  ap.add_argument("--seconds", type=float, default=0.0, help="0: until Ctrl-C")
  ap.add_argument("--out", default=None)
  ap.add_argument("--camera-hz", type=float, default=10.0)
  ap.add_argument("--lidar-record", choices=("raw", "off"), default="raw")
  a = ap.parse_args()
  signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))  # kill = Ctrl-C: damp, save

  from a2deploy.sensors import Sensors

  session = Path(a.out or f"recordings/{time.strftime('%Y%m%d-%H%M%S')}")
  session.mkdir(parents=True, exist_ok=True)
  a2.init_dds(a.iface)
  topics = a2.list_publications(2.0)
  commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  (session / "session.json").write_text(json.dumps({"script": "record.py", "args": vars(a), "git": commit, "topics": topics, "start": time.time()}, indent=1))
  print(f"[record] {len(topics)} topics, session {session}; Ctrl-C to stop", flush=True)
  sensors = Sensors(a.iface, session, topics, None, None, a.camera_hz, a.lidar_record)
  t0 = time.time()
  try:
    while a.seconds <= 0 or time.time() - t0 < a.seconds:
      time.sleep(0.5)
  except KeyboardInterrupt:
    pass
  finally:
    sensors.close()
    size = sum(f.stat().st_size for f in session.glob("*.bin")) / 1e6
    print(f"[record] saved {session} ({size:.0f} MB, {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
  main()
