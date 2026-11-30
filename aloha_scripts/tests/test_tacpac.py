"""tacpac_zmq_client.py and tacpac_runtime.py without a robot or a policy server."""

import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

import tacpac_zmq_client as tz
from tacpac_runtime import run_episode


class SyncThread:
    """threading.Thread stand-in that runs the target inside start() (deterministic refines, d = 0)."""

    def __init__(self, target, args=(), daemon=None):
        self._target, self._args = target, args

    def start(self):
        self._target(*self._args)

    def is_alive(self):
        return False

    def join(self):
        pass


def decode(buf):
    """What the server does with an image field (PIL, RGB)."""
    return np.asarray(Image.open(io.BytesIO(buf)).convert("RGB"))


# ------------------------------------------------------------------------------------------------- fit_square

def test_fit_square_crops_cameras_and_stretches_tactile():
    cam = np.zeros((480, 640, 3), np.uint8)
    cam[:, :60] = 255                                   # a white band at the left edge (32 px after the resize): cropped away
    out = tz.fit_square(cam, 256, "crop")
    assert out.shape == (256, 256, 3) and out[:, :5].max() == 0
    tac = np.zeros((700, 400, 3), np.uint8)
    tac[:20] = 255                                      # top rows of the sensor: kept by the stretch
    out = tz.fit_square(tac, 256, "stretch")
    assert out.shape == (256, 256, 3) and out[0].min() == 255


# ------------------------------------------------------------------------------------------------ the client

class Recorder(tz.TacpacClient):
    """TacpacClient whose call() records the request and answers like server_infersystem.py."""

    def __init__(self):
        super().__init__("127.0.0.1", 1)                # a REQ socket connects lazily: no server needed
        self.msgs = []

    def call(self, msg, timeout_s=None):
        self.msgs.append(msg)
        st = msg.get("stateful_tactile")
        reply = {"status": "ok", "actions": np.zeros((48, 14)).tolist(), "infer_time_ms": 1.0}
        if st:
            reply["plan"] = {"plan_id": st["plan_id"], "op": st["op"], "action_offset": st["action_offset"]}
        return reply


def frames():
    red = np.zeros((480, 640, 3), np.uint8)
    red[..., 0] = 200
    cams = {k: red for k in tz.CAM_KEYS}
    tacs = {v: np.full((700, 400, 3), 100, np.uint8) for v in tz.TAC_VIEWS}
    return cams, tacs


def test_messages_match_the_infersystem_protocol():
    c = Recorder()
    cams, tacs = frames()
    c.reset([tacs] * 15)
    warm = c.msgs[-1]["tactile_warmup"]
    assert sorted(warm) == sorted(tz.TAC_KEYS.values()) and all(len(v) == 15 for v in warm.values())
    c.predict(np.arange(32.0), "insert the key into the padlock", cams, tacs)
    m = c.msgs[-1]
    assert m["cmd"] == "predict" and "stateful_tactile" not in m and len(m["state"]) == 14
    assert [k for k in tz.CAMERA_ORDER if k in m] == list(tz.CAMERA_ORDER)
    img = decode(m["observation.image.third_view"])
    assert img.shape == (256, 256, 3) and img[..., 0].mean() > 190 and img[..., 2].max() < 10   # still red (RGB)
    c.prepare(3, np.zeros(14), "p", cams, tacs)
    m = c.msgs[-1]
    assert m["stateful_tactile"] == {"op": "prepare", "plan_id": "3", "action_offset": 0, "tactile_seq": -1}
    r = c.refine(3, 5, np.ones((5, 14)), tacs, None, state=np.zeros(14))
    m = c.msgs[-1]
    assert m["stateful_tactile"]["op"] == "refine" and m["stateful_tactile"]["action_offset"] == 5
    assert len(m["actions"]) == 5 and not any(k in m for k in tz.CAM_KEYS.values())   # tactile only
    assert r["plan"] == 3 and r["m"] == 5 and r["actions"].shape == (48, 14)
    ids = [x["request_id"] for x in c.msgs if "request_id" in x]
    assert len(set(ids)) == len(ids)
    c.close()


# ------------------------------------------------------------------------------------------------ the loop

class FakeClient:
    codec = "png"

    def __init__(self):
        self.warmup, self.prepared, self.refined, self.last_infer_time_ms = None, [], [], 1.0

    def reset(self, warmup=None):
        self.warmup = warmup

    def plan(self, chunk):
        return chunk + 0.01 * np.arange(48)[:, None] * np.ones((48, 14))

    def predict(self, state, prompt, cams, tacs):
        self.prepared.append(len(self.prepared))
        return self.plan(len(self.prepared) - 1)

    def prepare(self, plan_id, state, prompt, cams, tacs):
        self.prepared.append(plan_id)
        return self.plan(plan_id)

    def refine(self, plan_id, m, executed, tacs, hist=None, state=None, codec=None, timeout_s=None,
               tactile_size=None):
        self.refined.append((plan_id, m, len(executed)))
        corrected = self.plan(plan_id)
        corrected[m:] += 0.1                            # original plan + a fresh correction of rows >= m
        return {"actions": corrected, "plan": plan_id, "m": m, "infer_time_ms": 1.0}


def args(refine, steps=100):
    return SimpleNamespace(fps=25.0, prompt="p", refine=refine, action_horizon=48, max_episode_steps=steps,
                           warmup_frames=15, refine_timeout=1.0, refine_every=1, refine_stop=2, refine_max_delta=0.0,
                           refine_max_grip_delta=0.0, refine_blend=1)


def run(refine, steps=100, events=()):
    client, rows, logs = FakeClient(), [], []
    _, tacs = frames()
    queue = list(events)
    out = run_episode(client, lambda with_cams: (np.zeros(32), frames()[0] if with_cams else None, tacs),
                      rows.append, args(refine, steps), logs.append,
                      operator_event=lambda: queue.pop(0) if queue else None, sleep=lambda s: None,
                      thread_factory=SyncThread)
    return out, client, np.array(rows), logs


def test_plain_chunks_are_commanded_as_returned():
    out, client, rows, logs = run(refine=False)
    assert out == "done" and len(client.warmup) == 15 and len(rows) == 100 and client.refined == []
    assert np.allclose(rows[:48], client.plan(0)) and np.allclose(rows[48:96], client.plan(1))
    assert [r["event"] for r in logs].count("chunk") == 3


def test_refine_writes_corrections_back_from_m_plus_d():
    out, client, rows, logs = run(refine=True)
    assert out == "done" and client.prepared == [0, 1, 2]
    assert np.allclose(rows[0], client.plan(0)[0])                  # row 0 goes out before any refine
    assert np.allclose(rows[1:48], client.plan(0)[1:] + 0.1)        # every later row: plan + the correction
    sent = [(p, m) for p, m, _ in client.refined]
    assert sent[0] == (0, 1) and all(n == m for _, m, n in client.refined)   # m rows executed, sent with it
    assert max(m for p, m in sent if p == 0) == 48 - 3              # refine_stop = 2: none in the last rows
    applied = [r for r in logs if r["event"] == "refine" and "start" in r]
    assert applied and all(r["d"] == 0 and r["start"] == r["m"] for r in applied)


def test_operator_finish_ends_the_episode():
    out, client, rows, logs = run(refine=True, events=[None] * 10 + ["finish"])
    assert out == "finish" and len(rows) < 48 and logs[-1]["outcome"] == "finish"
