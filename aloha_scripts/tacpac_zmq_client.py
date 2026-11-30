"""ZMQ + msgpack client for TacPAC's InferSystem policy server, real ALOHA side.

Server: TacPAC-dev (branch key_insertion) ``deployment/model_server/server_infersystem.py``,
started with ``deployment/local_infer_key_insertion.sh`` (the key_insertion reproduction: 3 cameras + 4 Xense pads,
14-dim joint actions, 25 Hz, 48-step chunks). Written for this box's Python 3.8; needs numpy, cv2, PIL, msgpack and
pyzmq, like vtla_zmq_client.py (whose PNG encoder it reuses).

Wire protocol (msgpack over a ZMQ REQ socket; the server is one REP socket and serves one request at a time)
-----------------------------------------------------------------------------------------------------------
{"cmd": "metadata"}                    -> {"status": "ok", "metadata": {"camera_order", "supports_stateful_tactile", ..}}
{"cmd": "reset", "tactile_warmup": {<tactile key>: [frame bytes] x N}}                       -> {"status": "ok"}
    clears the server's plan, its request-replay cache and its tactile preprocessor; the N episode-start frames of each
    pad become the stress baseline (median and per-pixel noise floor of the first 15 frames: in training the baseline
    is the first 15 frames of every episode, 0.6 s at 25 Hz, robot still and both grippers open)
{"cmd": "predict", "state": [14], "prompt", <7 camera keys>: bytes}
                                       -> {"status": "ok", "actions": [[14] x 48], "infer_time_ms", "timing", ..}
    one plain chunk: the stage-1 model alone (the paper's "w/o tactile expert"; stage 2 freezes the stage-1 base)
{"cmd": "predict", "request_id", "stateful_tactile": {"op": "prepare", "plan_id": "<id>", "action_offset": 0,
     "tactile_seq": -1}, "state", "prompt", <7 camera keys>}
                                       -> {"status": "ok", "actions": [[14] x 48], "plan": {"plan_id", ..}, ..}
    a chunk that also opens plan <id>; the server replies first and builds the tactile-action KV cache right after
{"cmd": "predict", "request_id", "stateful_tactile": {"op": "refine", "plan_id", "action_offset": m, "tactile_seq"},
     "actions": [[14] x m] (the rows commanded so far), "state", <4 tactile keys>: bytes}
                                       -> {"status": "ok", "actions": [[14] x 48], "plan": {"plan_id", "action_offset"}}
    one tactile tick of plan <id> after m commanded rows: the WHOLE chunk comes back as the original plan + a fresh
    correction of rows >= m (corrections never accumulate). A refine for any other plan is rejected (status "error").
Actions are absolute joint targets [left j1..6, left gripper, right j1..6, right gripper]; the server un-normalizes every
reply of a plan against the state of its prepare. ``request_id`` is unique per request (the server replays the cached
reply of a repeated id instead of running the model twice).

Camera keys are the dataset's video keys, in CAMERA_ORDER (= the server's --camera_order; tactile last). Every view is
fit to 256 x 256 HERE - cameras: aspect-preserving resize + center crop; tactile: stretch the whole sensor image; PIL
bilinear - exactly the geometry and resampler of the training data (N0-VTLA-fuse convert_aloha_hdf5_canonical.py
--video-size 256) and of the server's own pre-resize (--pre_resize_image_size 256,256, a no-op on these frames), and
sent as lossless PNG. Cameras (usb_cam rgb8) and tactile (Xense rectify) frames are TRUE RGB on this side.
The REQ socket is not thread-safe: every call holds ``self.lock``.
"""

import itertools
import threading
import uuid

import msgpack
import numpy as np
from PIL import Image
import zmq

from vtla_zmq_client import encode_image

CAMERA_ORDER = (
    "observation.image.third_view",
    "observation.image.left_wrist_view",
    "observation.image.right_wrist_view",
    "observation.image.left_wrist_left_tactile",
    "observation.image.left_wrist_right_tactile",
    "observation.image.right_wrist_left_tactile",
    "observation.image.right_wrist_right_tactile",
)
CAM_KEYS = {"cam_high": CAMERA_ORDER[0], "cam_left_wrist": CAMERA_ORDER[1], "cam_right_wrist": CAMERA_ORDER[2]}
TAC_VIEWS = ("left_wrist_left_tactile", "left_wrist_right_tactile",
             "right_wrist_left_tactile", "right_wrist_right_tactile")
TAC_KEYS = {view: "observation.image." + view for view in TAC_VIEWS}
VIEW_SIZE = 256          # every view reaches the model at 256 x 256 (tactile then 128 x 128 inside the model's canvas)
STATE_DIM = 14           # AlohaTacDataConfig: state / action = joint columns [0:14]
WARMUP_FRAMES = 15       # tactile_stress.DEFAULT_BASELINE_FRAMES
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def fit_square(img, size=VIEW_SIZE, mode="crop"):
    """RGB (H, W, 3) uint8 -> (size, size, 3), line for line N0-VTLA-fuse convert_aloha_hdf5_canonical._fit_square
    and TacPAC's server (infersystem_protocol.decode_image_bytes with image_fit.resize_crop_geometry):
      crop    - aspect-preserving resize (short side to ``size``) + center crop (cameras);
      stretch - squash the whole frame (tactile: a full sensor readout, cropping would cut away contact surface)."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("expected an HxWx3 uint8 RGB image, got {} {}".format(arr.dtype, arr.shape))
    h, w = arr.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(arr))
    if mode == "crop":
        scale = max(float(size) / h, float(size) / w)
        rh, rw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
        top, left = int(round((rh - size) / 2.0)), int(round((rw - size) / 2.0))
        if (rw, rh) != (w, h):
            im = im.resize((rw, rh), _BILINEAR)
        im = im.crop((left, top, left + size, top + size))
    elif mode == "stretch":
        if (w, h) != (size, size):
            im = im.resize((size, size), _BILINEAR)
    else:
        raise ValueError("unknown fit mode {!r}".format(mode))
    return np.asarray(im, dtype=np.uint8)


def parse_actions(reply, horizon=None):
    """reply["actions"] [[14] x H] -> (H, 14) float64; raises on a wrong shape or non-finite values."""
    actions = np.asarray(reply.get("actions"), dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] < STATE_DIM or not np.isfinite(actions[:, :STATE_DIM]).all():
        raise RuntimeError("bad actions from the TacPAC server: shape {}".format(actions.shape))
    if horizon is not None and actions.shape[0] != int(horizon):
        raise RuntimeError("TacPAC server returned {} rows, expected {}".format(actions.shape[0], horizon))
    return actions[:, :STATE_DIM]


class TacpacClient:
    """REQ client for server_infersystem.py: check_server() once, reset(warmup) per episode, then per chunk either
    predict() (stage 1 alone) or prepare() followed by refine() ticks (full TacPAC)."""

    def __init__(self, host, port, timeout_s=30.0, view_size=VIEW_SIZE, codec="png"):
        self.addr = "tcp://{}:{}".format(host, int(port))
        self._timeout_ms = max(1, int(timeout_s * 1000))
        self.view_size = int(view_size)
        self.codec = codec
        self._ctx = zmq.Context()
        self._sock = None
        self.lock = threading.Lock()
        self._ids = itertools.count(1)                # next() is atomic in CPython: safe from the refine thread
        self._session = uuid.uuid4().hex[:8]
        self.last_infer_time_ms = None
        self._open()

    # ---- transport -------------------------------------------------------------------------------------------
    def _open(self):
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        sock.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        sock.connect(self.addr)
        self._sock = sock

    def _reopen(self):
        if self._sock is not None:
            self._sock.close(linger=0)
        self._open()

    def _set_timeout(self, timeout_ms):
        self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._sock.setsockopt(zmq.SNDTIMEO, timeout_ms)

    def call(self, msg, timeout_s=None):
        """One request / reply under the lock; a timeout recreates the (then stuck) REQ socket and raises.
        ``timeout_s`` overrides the socket timeout for this call only (refines: a lost reply must not hold the lock,
        and with it the next prepare, for the full default timeout)."""
        timeout_ms = self._timeout_ms if timeout_s is None else max(1, int(timeout_s * 1000))
        what = msg.get("cmd")
        if isinstance(msg.get("stateful_tactile"), dict):
            what = msg["stateful_tactile"].get("op")
        with self.lock:
            try:
                if timeout_ms != self._timeout_ms:
                    self._set_timeout(timeout_ms)
                self._sock.send(msgpack.packb(msg, use_bin_type=True))
                raw = self._sock.recv()
                if timeout_ms != self._timeout_ms:
                    self._set_timeout(self._timeout_ms)
            except zmq.Again:
                self._reopen()
                raise TimeoutError("no reply from {} within {:.1f} s ({})".format(self.addr, timeout_ms / 1000.0, what))
            except zmq.ZMQError:
                self._reopen()
                raise
        reply = msgpack.unpackb(raw, raw=False)
        if not isinstance(reply, dict) or reply.get("status") != "ok":
            message = reply.get("message") if isinstance(reply, dict) else reply
            raise RuntimeError("TacPAC server error ({}): {}".format(what, message))
        return reply

    def _request_id(self):
        return "{}-{}".format(self._session, next(self._ids))

    # ---- encoding --------------------------------------------------------------------------------------------
    def camera_bytes(self, img, codec=None):
        return encode_image(fit_square(img, self.view_size, "crop"), codec or self.codec)

    def tactile_bytes(self, img, codec=None):
        return encode_image(fit_square(img, self.view_size, "stretch"), codec or self.codec)

    @staticmethod
    def _state(state):
        s = np.asarray(state, dtype=np.float64).reshape(-1)
        if s.size < STATE_DIM or not np.isfinite(s[:STATE_DIM]).all():
            raise ValueError("state must hold >= {} finite values, got {}".format(STATE_DIM, s.shape))
        return [float(x) for x in s[:STATE_DIM]]

    def _tactile_fields(self, tacs, codec=None):
        missing = [v for v in TAC_VIEWS if v not in tacs]
        if missing:
            raise ValueError("tactile views missing: {}".format(missing))
        return {TAC_KEYS[v]: self.tactile_bytes(tacs[v], codec) for v in TAC_VIEWS}

    def _observation(self, state, prompt, cams, tacs):
        msg = {"state": self._state(state), "prompt": str(prompt)}
        for cam, key in CAM_KEYS.items():
            if cam not in cams:
                raise ValueError("camera {} missing".format(cam))
            msg[key] = self.camera_bytes(cams[cam])
        msg.update(self._tactile_fields(tacs))
        return msg

    # ---- commands --------------------------------------------------------------------------------------------
    def metadata(self):
        return self.call({"cmd": "metadata"}).get("metadata") or {}

    def check_server(self, need_stateful):
        """Fail before the arms move if the server serves other cameras or (with --refine) has no tactile expert."""
        meta = self.metadata()
        order = tuple(meta.get("camera_order") or ())
        if order != CAMERA_ORDER:
            raise RuntimeError("server camera_order {} != the client's {}: start the server with "
                               "deployment/local_infer_key_insertion.sh".format(list(order), list(CAMERA_ORDER)))
        if need_stateful and not meta.get("supports_stateful_tactile"):
            raise RuntimeError("the server's model has no tactile expert (supports_stateful_tactile false): serve the "
                               "stage-2 checkpoint, or run without --refine")
        return meta

    def reset(self, warmup=None):
        """New episode. warmup: a list of {view: RGB} tactile frames captured at the episode start (robot still,
        grippers open, no contact) -> the server's stress baseline."""
        msg = {"cmd": "reset"}
        if warmup:
            msg["tactile_warmup"] = {TAC_KEYS[v]: [self.tactile_bytes(frames[v]) for frames in warmup]
                                     for v in TAC_VIEWS}
        self.call(msg)

    def predict(self, state, prompt, cams, tacs):
        """One plain chunk -> (H, 14) absolute joint targets."""
        msg = {"cmd": "predict"}
        msg.update(self._observation(state, prompt, cams, tacs))
        reply = self.call(msg)
        self.last_infer_time_ms = reply.get("infer_time_ms")
        return parse_actions(reply)

    def prepare(self, plan_id, state, prompt, cams, tacs):
        """A chunk that opens plan ``plan_id`` (int) for refine() -> (H, 14) absolute joint targets."""
        msg = {"cmd": "predict", "request_id": self._request_id(),
               "stateful_tactile": {"op": "prepare", "plan_id": str(int(plan_id)), "action_offset": 0,
                                    "tactile_seq": -1}}
        msg.update(self._observation(state, prompt, cams, tacs))
        reply = self.call(msg)
        echo = reply.get("plan") or {}
        if str(echo.get("plan_id")) != str(int(plan_id)):
            raise RuntimeError("prepare reply for plan {!r}, expected {}".format(echo.get("plan_id"), plan_id))
        self.last_infer_time_ms = reply.get("infer_time_ms")
        return parse_actions(reply)

    def refine(self, plan_id, m, executed, tacs, hist=None, state=None, codec=None, timeout_s=None,
               tactile_size=None, tactile_seq=-1):
        """One tactile tick of plan ``plan_id`` after m commanded rows -> {"actions": (H, 14) whole corrected chunk,
        "plan": plan id echoed, "m": offset echoed, "infer_time_ms"}. executed: the (m, 14) rows commanded so far.
        (hist / tactile_size: accepted for vtla_fused_runtime.AsyncRefine and ignored: TacPAC reads no history frame,
        and every view is fit to 256 x 256 here.)"""
        rows = np.asarray(executed, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[0] != int(m) or rows.shape[1] < STATE_DIM:
            raise ValueError("executed must be ({}, >= {}) rows, got {}".format(int(m), STATE_DIM, rows.shape))
        msg = {"cmd": "predict", "request_id": self._request_id(),
               "stateful_tactile": {"op": "refine", "plan_id": str(int(plan_id)), "action_offset": int(m),
                                    "tactile_seq": int(tactile_seq)},
               "actions": rows[:, :STATE_DIM].tolist()}
        if state is not None:
            msg["state"] = self._state(state)
        msg.update(self._tactile_fields(tacs, codec))
        reply = self.call(msg, timeout_s=timeout_s)
        echo = reply.get("plan") or {}
        return {"actions": parse_actions(reply), "infer_time_ms": reply.get("infer_time_ms"),
                "plan": int(echo.get("plan_id", plan_id)), "m": int(echo.get("action_offset", m))}

    def close(self):
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
        self._ctx.term()
