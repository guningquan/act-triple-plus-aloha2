#!/usr/bin/env python3
"""Check a TacPAC server and the robot-side loop WITHOUT the robot: replay a recorded key_insertion episode.

Runs tacpac_runtime.run_episode - the loop run_tacpac.py runs on the robot - with the observations of a raw HDF5 episode
(record_episodes_aloha2.py layout, e.g. /mnt/ssd2/guningquan/Dataset/key_insertion_correction/episode_<n>.hdf5) taken
at the training rate (every 2nd frame of the 50 Hz recording = 25 Hz) and decoded as the dataset conversion decodes
them (cameras as stored, Xense rectify BGR -> RGB). The commanded rows only advance the replay cursor (open loop: the
observation is the recording's whatever the policy commands). Real time, so the asynchronous refine path sees real
round trips. Prints the protocol / timing summary and |commanded - demo action|.

    # server: TacPAC-dev, CKPT=... PORT=5560 GPU=3 bash deployment/local_infer_key_insertion.sh
    python aloha_scripts/tacpac_replay_check.py --host 127.0.0.1 --port 5560 \\
        --episode /mnt/ssd2/guningquan/Dataset/key_insertion_correction/episode_1.hdf5 --steps 300 [--refine]
Needs h5py, numpy, cv2, PIL, msgpack, pyzmq (no ROS).
"""

import argparse
import json
import time
import types

import cv2
import h5py
import numpy as np

from tacpac_runtime import run_episode
from tacpac_zmq_client import WARMUP_FRAMES, TacpacClient

CAMS = {"cam_high": "cam_high", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
PADS = {"left_wrist_left_tactile": "left_gripper_outer", "left_wrist_right_tactile": "left_gripper_inner",
        "right_wrist_left_tactile": "right_gripper_inner", "right_wrist_right_tactile": "right_gripper_outer"}
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]


class Replay:
    """Frames of one raw episode at stride ``stride``; ``cursor`` = rows commanded so far."""

    def __init__(self, path, stride=2):
        self.f = h5py.File(path, "r")
        self.stride = int(stride)
        self.T = int(self.f["action"].shape[0])
        self.state = np.asarray(self.f["observations/qpos"][:], dtype=np.float64)
        self.action = np.asarray(self.f["action"][:], dtype=np.float64)
        entries = [e.decode() if isinstance(e, bytes) else str(e)
                   for e in self.f["observations/tactile/compress_len"].attrs["entries"]]
        self.tac_len = {pad: np.asarray(self.f["observations/tactile/compress_len"][entries.index(pad + "/rectify")])
                        for pad in PADS.values()}
        self.cursor = 0
        self.warm_index = 0
        self.commanded = []

    def n_steps(self):
        return (self.T + self.stride - 1) // self.stride

    def raw(self, step):
        return min(int(step) * self.stride, self.T - 1)

    def _decode(self, buf):
        img = cv2.imdecode(np.asarray(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("cv2.imdecode failed")
        return img

    def frames(self, step, with_cams):
        i = self.raw(step)
        tacs = {}
        for view, pad in PADS.items():
            buf = self.f["observations/tactile/{}/rectify".format(pad)][i][: int(self.tac_len[pad][i])]
            tacs[view] = cv2.cvtColor(self._decode(buf), cv2.COLOR_BGR2RGB)      # as the conversion: BGR -> RGB
        cams = None
        if with_cams:                                                            # stored RGB-ordered, as converted
            cams = {k: self._decode(self.f["observations/images/{}".format(c)][i]) for k, c in CAMS.items()}
        return self.state[i], cams, tacs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5560)
    p.add_argument("--episode", required=True)
    p.add_argument("--steps", type=int, default=300, help="control steps to replay (25 Hz)")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--refine-blend", dest="refine_blend", type=int, default=1)
    p.add_argument("--prompt", default="insert the key into the padlock")
    p.add_argument("--log", default=None, help="JSONL log path (default: next to nothing, printed summary only)")
    a = p.parse_args()

    rp = Replay(a.episode)
    warm_steps = list(range(WARMUP_FRAMES))

    def observe(with_cams):
        if rp.warm_index < len(warm_steps):            # the warm-up: the episode's first 15 frames (robot still)
            state, cams, tacs = rp.frames(warm_steps[rp.warm_index], with_cams)
            if not with_cams:
                rp.warm_index += 1
            return state, cams, tacs
        return rp.frames(rp.cursor, with_cams)

    def command(row):
        rp.commanded.append((rp.cursor, np.asarray(row, dtype=np.float64)))
        rp.cursor += 1

    records = []
    out = open(a.log, "w") if a.log else None

    def log(rec):
        rec = dict(rec, t=round(time.time(), 3))
        records.append(rec)
        if out:
            out.write(json.dumps(rec) + "\n")
            out.flush()

    args = types.SimpleNamespace(fps=25.0, prompt=a.prompt, refine=a.refine, action_horizon=48,
                                 max_episode_steps=min(a.steps, rp.n_steps()), warmup_frames=WARMUP_FRAMES,
                                 refine_timeout=2.0, refine_every=1, refine_stop=None, refine_max_delta=0.0,
                                 refine_max_grip_delta=0.0, refine_blend=a.refine_blend)
    client = TacpacClient(a.host, a.port)
    meta = client.check_server(need_stateful=a.refine)
    print("server:", {k: meta.get(k) for k in ("stat_key", "supports_stateful_tactile", "camera_order")})
    t0 = time.time()
    outcome = run_episode(client, observe, command, args, log)
    wall = time.time() - t0
    client.close()
    if out:
        out.close()

    chunks = [r for r in records if r["event"] == "chunk"]
    refines = [r for r in records if r["event"] == "refine"]
    applied = [r for r in refines if "start" in r]
    end = records[-1]
    err_arm, err_grip = [], []
    for step, row in rp.commanded:
        demo = rp.action[rp.raw(step)]
        err_arm.append(np.abs(row[ARM] - demo[ARM]).mean())
        err_grip.append(np.abs(row[GRIP] - demo[GRIP]).mean())
    print("outcome {}: {} steps in {:.1f} s wall ({:.1f} s of motion at 25 Hz), {} chunks".format(
        outcome, end["steps"], wall, end["steps"] / 25.0, len(chunks)))
    print("chunk round trip: median {:.0f} ms, server {:.0f} ms".format(
        np.median([c["rtt_ms"] for c in chunks]), np.median([c["infer_ms"] or np.nan for c in chunks])))
    if a.refine:
        print("refines: {} sent, {} applied, {} errors, skipped {}; round trip median {:.0f} ms, server {:.0f} ms; "
              "d mean {} max {}".format(
                  end.get("refines"), len(applied), end.get("refine_errors"),
                  {s: sum(r.get("skipped") == s for r in refines) for s in {r.get("skipped") for r in refines} if s},
                  np.median([r["rtt_ms"] for r in refines if r.get("rtt_ms") is not None] or [np.nan]),
                  np.median([r["infer_ms"] for r in refines if r.get("infer_ms") is not None] or [np.nan]),
                  end.get("d_mean"), end.get("d_max")))
        if applied:
            print("corrections: |delta| arm max median {:.4f} rad, mean {:.4f}; write-back jump median {:.4f}".format(
                np.median([r["delta_arm_max"] for r in applied]), np.mean([r["delta_arm_mean"] for r in applied]),
                np.median([r["jump"] for r in applied])))
    print("|commanded - demo action| over {} rows: arm {:.4f} rad, gripper {:.4f}; overruns {} (max {} ms)".format(
        len(rp.commanded), float(np.mean(err_arm)), float(np.mean(err_grip)), end["overruns"], end["max_overrun_ms"]))


if __name__ == "__main__":
    main()
