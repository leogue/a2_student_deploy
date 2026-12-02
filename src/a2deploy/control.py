"""Control process: low state in, low command out (official SDK), student policy.

``A2Robot``: subscribes ``rt/lowstate``, publishes ``rt/lowcmd`` at 500 Hz from
a thread (the last target set by the 50 Hz loop; damping when the loop stops
setting targets for ``hold_timeout``). Nothing is published before the first
``damp()`` / ``pd()`` call.

``ObsBuilder``: the 49 inputs of the ``student`` observation group (``student/env.py``):
gyro (3) | projected gravity (3) | joint pos - default (12) | joint vel (12) |
last action (12) | command vx vy wz (3) | gait phase sin cos (2, zero when
|command| < 0.1) | LiDAR grid ages / 10 (2).
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch

from a2deploy import a2


class A2Robot:
  def __init__(self, rate_hz: float = 500.0, hold_timeout: float = 0.1):
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

    self.lock = threading.Lock()
    self.state = None
    self.t_state = 0.0
    self.n_state = 0
    self.msg = unitree_hg_msg_dds__LowCmd_()
    self.target: tuple | None = None  # ("pd", q, kp, kd) | ("damp",), policy order
    self.t_target = 0.0
    self.publishing = False
    self.n_pub = 0
    self.n_hold_timeouts = 0
    self.period, self.hold_timeout = 1.0 / rate_hz, hold_timeout
    self.lo, self.hi = a2.policy_to_sdk(a2.Q_LOW + 0.02), a2.policy_to_sdk(a2.Q_HIGH - 0.02)
    self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    self.pub.Init()
    self.sub = ChannelSubscriber("rt/lowstate", LowState_)
    self.sub.Init(self._on_state, 0)
    self._stop = False
    self.thread = threading.Thread(target=self._loop, daemon=True)
    self.thread.start()

  # State.
  def _on_state(self, msg) -> None:
    with self.lock:
      self.state, self.t_state = msg, time.monotonic()
      self.n_state += 1

  def latest(self):
    """(LowState_ or None, age in s)."""
    with self.lock:
      return self.state, time.monotonic() - self.t_state

  def wait_state(self, timeout: float = 5.0):
    t0 = time.time()
    while self.latest()[0] is None:
      if time.time() - t0 > timeout:
        return None
      time.sleep(0.02)
    return self.latest()[0]

  # Commands (policy order).
  def pd(self, q, kp, kd) -> None:
    with self.lock:
      self.target, self.t_target, self.publishing = ("pd", np.asarray(q, np.float32), np.broadcast_to(kp, 12), np.broadcast_to(kd, 12)), time.monotonic(), True

  def damp(self) -> None:
    with self.lock:
      self.target, self.t_target, self.publishing = ("damp",), time.monotonic(), True

  def _write(self, target, st) -> None:
    m = self.msg
    m.mode_pr = 0
    m.mode_machine = st.mode_machine if st is not None else 1
    if target[0] == "pd":
      q = np.clip(a2.policy_to_sdk(target[1]), self.lo, self.hi)
      kp, kd = a2.policy_to_sdk(target[2]), a2.policy_to_sdk(target[3])
    for i in range(a2.NUM_JOINTS):
      c = m.motor_cmd[i]
      c.mode, c.dq, c.tau = 1, 0.0, 0.0
      if target[0] == "pd":
        c.q, c.kp, c.kd = float(q[i]), float(kp[i]), float(kd[i])
      else:
        c.q, c.kp, c.kd = (float(st.motor_state[i].q) if st is not None else 0.0), 0.0, a2.DAMP_KD
    m.crc = a2.lowcmd_crc(m)
    self.pub.Write(m)
    self.n_pub += 1

  def _loop(self) -> None:
    nxt = time.perf_counter()
    while not self._stop:
      with self.lock:
        target, t_target, publishing, st = self.target, self.t_target, self.publishing, self.state
      if publishing:
        if target[0] == "pd" and time.monotonic() - t_target > self.hold_timeout:
          self.n_hold_timeouts += 1
          with self.lock:
            self.target = ("damp",)
          target = ("damp",)
        self._write(target, st)
      nxt += self.period
      dt = nxt - time.perf_counter()
      if dt > 0:
        time.sleep(dt)
      else:
        nxt = time.perf_counter()

  def close(self, damp_seconds: float = 0.5) -> None:
    if self.publishing:
      self.damp()
      time.sleep(damp_seconds)
    self._stop = True
    self.thread.join(timeout=1)


class StudentRunner:
  """Recurrent student (``.pt`` torch or ``.onnx`` onnxruntime), batch 1, CPU."""

  def __init__(self, path: str):
    self.onnx = path.endswith(".onnx")
    if self.onnx:
      import onnxruntime as ort

      self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
      self.num_proprio = self.sess.get_inputs()[0].shape[1]
    else:
      from a2deploy.policy import StudentPolicy

      torch.set_num_threads(2)
      ck = torch.load(path, map_location="cpu", weights_only=False)
      self.net = StudentPolicy(ck["num_proprio"], num_aux=ck["num_aux"]).eval()
      self.net.load_state_dict(ck["model"])
      self.num_proprio = ck["num_proprio"]
    # Warm-up: the first inference allocates (tens of ms); never let it land on the first POLICY step.
    from a2deploy.lidar import empty_grid

    self.reset()
    for _ in range(3):
      self(np.zeros(self.num_proprio, np.float32), torch.from_numpy(empty_grid())[None])
    self.reset()

  def reset(self) -> None:
    self.aux = np.zeros(3, np.float32)
    if self.onnx:
      self.state = (np.zeros((2, 1, 256), np.float32), np.zeros((2, 1, 256), np.float32))
    else:
      self.state = self.net.initial_state(1, "cpu")

  @torch.no_grad()
  def __call__(self, proprio: np.ndarray, voxels: torch.Tensor) -> np.ndarray:
    if self.onnx:
      a, h, c = self.sess.run(None, {"proprio": proprio[None], "voxels": voxels.numpy(), "h": self.state[0], "c": self.state[1]})
      self.state = (h, c)
      return a[0]
    act, aux, self.state = self.net.step(torch.from_numpy(proprio[None]), voxels, self.state)
    self.aux = aux[0, :3].numpy()  # estimated base velocity (auxiliary head)
    return act[0].numpy()


class ObsBuilder:
  def __init__(self, phase_period: float = 0.6):
    self.phase_period = phase_period
    self.reset([0, 0])

  def reset(self, versions) -> None:
    self.step = 0
    self.last_action = np.zeros(a2.NUM_JOINTS, np.float32)
    self.age = np.zeros(2, np.float32)
    self.seen = list(versions)

  def proprio(self, st, command: np.ndarray, versions) -> np.ndarray:
    # LiDAR ages: policy steps since each grid was delivered (``LidarVoxelSensor.age``, 0 on delivery).
    for i in range(2):
      if versions[i] != self.seen[i]:
        self.age[i], self.seen[i] = 0.0, versions[i]
      else:
        self.age[i] += 1.0
    q = np.array([st.motor_state[i].q for i in range(a2.NUM_JOINTS)], np.float32)
    dq = np.array([st.motor_state[i].dq for i in range(a2.NUM_JOINTS)], np.float32)
    cmd = np.asarray(command, np.float32)
    ph = (self.step * a2.STEP_DT % self.phase_period) / self.phase_period
    phase = np.array([np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)], np.float32) * (np.linalg.norm(cmd) >= 0.1)
    return np.concatenate([
      np.asarray(st.imu_state.gyroscope, np.float32),
      a2.projected_gravity(st.imu_state.quaternion),
      a2.sdk_to_policy(q) - a2.DEFAULT_POS,
      a2.sdk_to_policy(dq),
      self.last_action,
      cmd,
      phase,
      self.age * 0.1,
    ]).astype(np.float32)
