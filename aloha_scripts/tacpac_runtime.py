"""Pure-Python episode loop of run_tacpac.py (no ROS, no robot), shared with tacpac_replay_check.py.

TacPAC on the robot (arXiv 2609.05266, section "asynchronous closed-loop execution"):
  1. warm-up: ``warmup_frames`` frames of the 4 pads at the control rate while the robot is still (homed, grippers
     open, nothing touched) -> reset(): the server's stress baseline (training: the first 15 frames of each episode);
  2. chunks until --max_episode_steps or an operator key: prepare (predict without --refine) on the live observation
     -> 48 absolute joint rows, commanded one per control step at --fps. The arms hold while the next chunk is computed:
     as in the paper, the base model runs again only once the horizon is exhausted;
  3. --refine: after each commanded row a background thread sends ``refine`` (m = rows commanded so far, the live touch,
     the commanded rows, the current state) unless one is still in flight, fewer than --refine-stop rows are left or
     --refine-every rows have not passed. A reply for m is written back when the main thread reads it, from the first
     row not yet commanded (m + d, d = rows commanded while it was in flight), as the ORIGINAL plan + this reply's
     correction (vtla_fused_runtime.ChunkPlan: corrections never accumulate, commanded rows never change; optional
     per-element caps and a blend ramp, both off by default = the paper).
"""

import collections
import logging
import time

import numpy as np

from vtla_fused_runtime import AsyncRefine, ChunkPlan

REFINE_STOP_SECONDS = 0.15     # no new refine this close to the chunk end before any d was measured
CHUNK_START_RETRY_S = 1.0      # a stale frame at a chunk start is retried this long before the episode aborts


def collect_warmup(observe, n, dt, sleep=time.sleep):
    """n tactile frame sets ({view: RGB}) one control step apart, the robot still -> list for client.reset()."""
    frames = []
    for i in range(int(n)):
        _, _, tacs = observe(False)
        frames.append(tacs)
        if i + 1 < n:
            sleep(dt)
    return frames


def _observe_retry(observe, with_cams, clock, sleep, limit_s=CHUNK_START_RETRY_S):
    t0 = clock()
    while True:
        try:
            return observe(with_cams)
        except RuntimeError as exc:
            if clock() - t0 > limit_s:
                raise
            logging.warning("observation not ready (%s); retrying", exc)
            sleep(0.02)


def run_episode(client, observe, command, args, log, operator_event=lambda: None, clock=time.monotonic,
                sleep=time.sleep, thread_factory=None):
    """One episode -> "done" (--max_episode_steps reached), "finish" (operator: done early), "reset" or "quit".

    observe(with_cams) -> (state (>= 14,), {cam_high/cam_left_wrist/cam_right_wrist: RGB} or None, {pad view: RGB});
    raises RuntimeError when a frame is stale. command(row) commands one (14,) absolute joint row.
    args: fps, prompt, refine, action_horizon, max_episode_steps, warmup_frames, refine_timeout, refine_every,
    refine_stop (None = adaptive), refine_max_delta, refine_max_grip_delta, refine_blend."""
    dt = 1.0 / float(args.fps)
    warm = collect_warmup(observe, args.warmup_frames, dt, sleep)
    client.reset(warm)
    log({"event": "reset", "warmup_frames": len(warm)})

    use_refine = bool(args.refine)
    refine = None
    if use_refine:
        kw = {} if thread_factory is None else {"thread_factory": thread_factory}
        refine = AsyncRefine(client, codec=client.codec, timeout_s=args.refine_timeout, clock=clock,
                             tactile_size=None, **kw)
    cp = None
    recent_d = collections.deque(maxlen=10)
    all_d = []
    tot = {"applied": 0, "overruns": 0, "max_overrun_ms": 0.0}

    def refine_stop():
        if args.refine_stop is not None:
            return int(args.refine_stop)
        if recent_d:
            return max(recent_d) + 1
        return max(1, int(round(REFINE_STOP_SECONDS * args.fps)))

    def handle_refines(h, step, apply=True):
        """Apply (before the next command) and log the refine replies received so far."""
        for chunk_id, pid, m, r in refine.drain():
            if "error" in r:
                info = {"skipped": "error", "error": r["error"]}
            elif int(r.get("plan", pid)) != pid or int(r.get("m", m)) != m:
                info = {"skipped": "mismatched reply"}
            elif cp is None or pid != cp.plan_id:
                info = {"skipped": "stale plan"}
            elif not apply:
                info = {"skipped": "chunk ended"}
            else:
                info = cp.apply(pid, m, r.get("actions"))
                if "start" in info:
                    tot["applied"] += 1
            if "d" in info:
                recent_d.append(info["d"])
                all_d.append(info["d"])
            log(dict(info, event="refine", chunk=chunk_id, plan=pid, m=m, h=h, step=step, rtt_ms=r.get("rtt_ms"),
                     infer_ms=r.get("infer_time_ms")))

    step, chunks = 0, 0
    outcome = "done"
    while step < args.max_episode_steps:
        ev = operator_event()
        if ev:
            outcome = ev
            break
        state, cams, tacs = _observe_retry(observe, True, clock, sleep)
        t0 = clock()
        if use_refine:
            actions = client.prepare(chunks, state, args.prompt, cams, tacs)
            rtt_ms = round((clock() - t0) * 1000, 1)
            refine.start_chunk(chunks)
            handle_refines(-1, step, apply=False)               # the previous chunk's last replies: never applied
            cp = ChunkPlan(chunks, actions, min(args.action_horizon, len(actions)), args.refine_max_delta,
                           args.refine_max_grip_delta, blend=args.refine_blend)
            n_exec, sent_before, last_sent_m = cp.n_exec, refine.sent, 0
            log({"event": "chunk", "step": step, "chunk": chunks, "plan": chunks, "rtt_ms": rtt_ms,
                 "infer_ms": client.last_infer_time_ms, "plan_rows": np.round(cp.plan[:n_exec], 4).tolist()})
        else:
            actions = client.predict(state, args.prompt, cams, tacs)
            n_exec = min(args.action_horizon, len(actions))
            log({"event": "chunk", "step": step, "chunk": chunks, "rtt_ms": round((clock() - t0) * 1000, 1),
                 "infer_ms": client.last_infer_time_ms, "plan_rows": np.round(actions[:n_exec], 4).tolist()})
        chunks += 1
        for h in range(n_exec):
            ev = operator_event()
            if ev:
                outcome = ev
                break
            tick = clock()                                      # drain / apply / log below count against dt
            if use_refine:
                handle_refines(h, step)                         # corrections land before row h is commanded
            command(cp.take(h) if use_refine else actions[h])
            step += 1
            if step >= args.max_episode_steps:
                break
            if use_refine:
                m = h + 1                                       # rows commanded; this step's touch comes after them
                if cp.n_exec - m > refine_stop() and m - last_sent_m >= args.refine_every and not refine.busy():
                    try:
                        state, _, tacs = observe(False)
                    except (RuntimeError, ValueError) as exc:
                        logging.warning("step %d: no refine (%s)", step, exc)
                    else:
                        if refine.maybe_refine(m, cp.executed(), tacs, None, state=state):
                            last_sent_m = m
            elapsed = clock() - tick
            if elapsed > dt:
                tot["overruns"] += 1
                tot["max_overrun_ms"] = max(tot["max_overrun_ms"], round((elapsed - dt) * 1000, 1))
            sleep(max(0.0, dt - elapsed))
        if use_refine:
            log({"event": "chunk_end", "chunk": chunks - 1, "plan": cp.plan_id, "executed_steps": cp.cursor,
                 "n_refine": refine.sent - sent_before, "n_applied": cp.n_applied,
                 "d_max": max(cp.ds) if cp.ds else None, "executed_rows": np.round(cp.executed(), 4).tolist()})
        if outcome != "done":
            break
    end = {"event": "end", "outcome": outcome, "steps": step, "chunks": chunks,
           "overruns": tot["overruns"], "max_overrun_ms": tot["max_overrun_ms"]}
    if use_refine:
        refine.finish()
        handle_refines(-1, step, apply=False)                   # in flight at the end: logged, never applied
        end.update(refines=refine.sent, refine_applied=tot["applied"], refine_errors=refine.errors,
                   d_mean=round(float(np.mean(all_d)), 3) if all_d else None,
                   d_max=int(max(all_d)) if all_d else None)
    log(end)
    return outcome
