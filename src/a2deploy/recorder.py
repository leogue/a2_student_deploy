"""Recording of a real-robot session: one file per stream, written by a background thread.

  recordings/<date>/
    session.json         session info (written by the script that started it)
    <stream>.json        the stream's kind, DDS topic / type
    <stream>.bin         records: [float64 receive time][uint32 length][payload]

Payload by kind:
- ``dds``: the message's CDR bytes (``msg.serialize()``); decode with the IDL
  class named in ``<stream>.json`` (``Type.deserialize(payload)``);
- ``cloud``: a PointCloud2 without its CDR wrapper (``pack_cloud``): fast to write,
  decoded by ``unpack_cloud`` into a numpy structured array;
- ``jpeg``: one image;
- ``pickle``: a dict of numpy arrays (policy steps, LiDAR grids).

``load(stream_path)`` iterates over ``(t, payload)``; ``scripts/real/inspect_recording.py``
summarizes and exports a session.
"""

from __future__ import annotations

import json
import pickle
import queue
import struct
import threading
import time
from pathlib import Path

import numpy as np

_REC = struct.Struct("<dI")


class Recorder:
  """Thread-safe, non-blocking: ``write`` only queues; if the disk cannot keep up, records are dropped and counted."""

  def __init__(self, session: str | Path, max_queue_mb: float = 512.0):
    self.dir = Path(session)
    self.dir.mkdir(parents=True, exist_ok=True)
    self.q: queue.Queue = queue.Queue()
    self.files: dict = {}
    self.max_bytes = int(max_queue_mb * 1e6)
    self.queued = 0
    self.written = self.dropped = 0
    self.bytes = 0
    self._stop = False
    self.thread = threading.Thread(target=self._run, daemon=True)
    self.thread.start()

  def add_stream(self, name: str, kind: str, **info) -> None:
    (self.dir / f"{name}.json").write_text(json.dumps({"kind": kind, **info}, indent=1))

  def write(self, name: str, payload: bytes, t: float | None = None) -> None:
    if self.queued + len(payload) > self.max_bytes:
      self.dropped += 1
      return
    self.queued += len(payload)
    self.q.put((name, time.time() if t is None else t, payload))

  def write_pickle(self, name: str, obj, t: float | None = None) -> None:
    self.write(name, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL), t)

  def _run(self) -> None:
    while not (self._stop and self.q.empty()):
      try:
        name, t, payload = self.q.get(timeout=0.2)
      except queue.Empty:
        continue
      f = self.files.get(name)
      if f is None:
        f = self.files[name] = open(self.dir / f"{name}.bin", "ab", buffering=1 << 20)
      f.write(_REC.pack(t, len(payload)))
      f.write(payload)
      self.queued -= len(payload)
      self.written += 1
      self.bytes += len(payload) + _REC.size

  def close(self) -> None:
    self._stop = True
    self.thread.join(timeout=30)
    for f in self.files.values():
      f.close()


def load(path: str | Path):
  """Iterate ``(t, payload)`` over a ``<stream>.bin`` file."""
  with open(path, "rb") as f:
    while True:
      hdr = f.read(_REC.size)
      if len(hdr) < _REC.size:
        return
      t, n = _REC.unpack(hdr)
      payload = f.read(n)
      if len(payload) < n:
        return
      yield t, payload


##
# PointCloud2 <-> compact record.
##

_PF_DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def cloud_dtype(fields, point_step: int, big_endian: bool = False) -> np.dtype:
  """numpy structured dtype of a PointCloud2's points (``fields``: [(name, offset, datatype, count)])."""
  e = ">" if big_endian else "<"
  names, formats, offsets = [], [], []
  for name, off, dt, cnt in fields:
    if dt not in _PF_DTYPES or not name:
      continue
    names.append(name)
    formats.append((e + _PF_DTYPES[dt], (cnt,)) if cnt > 1 else e + _PF_DTYPES[dt])
    offsets.append(off)
  return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})


def cloud_info(msg) -> dict:
  st = msg.header.stamp
  return {
    "frame_id": msg.header.frame_id,
    "stamp": st.sec + st.nanosec * 1e-9,
    "width": msg.width,
    "height": msg.height,
    "point_step": msg.point_step,
    "big_endian": bool(msg.is_bigendian),
    "fields": [(f.name, f.offset, f.datatype, f.count) for f in msg.fields],
  }


def pack_cloud(info: dict, data: bytes) -> bytes:
  h = json.dumps(info).encode()
  return struct.pack("<I", len(h)) + h + data


def unpack_cloud(payload: bytes) -> tuple[dict, np.ndarray]:
  (n,) = struct.unpack_from("<I", payload)
  info = json.loads(payload[4 : 4 + n])
  dt = cloud_dtype(info["fields"], info["point_step"], info["big_endian"])
  pts = np.frombuffer(payload, dtype=dt, offset=4 + n, count=info["width"] * info["height"])
  return info, pts
