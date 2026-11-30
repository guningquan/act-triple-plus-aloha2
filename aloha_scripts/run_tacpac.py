#!/usr/bin/env python3
"""Run a TacPAC model (TacPAC-dev key_insertion reproduction) on the real ALOHA robot (client).

Server (GPU box, TacPAC-dev repo, conda env tacpac):
    CKPT=results/Checkpoints/vla/tacpac_key_insertion_stage2/final_model/pytorch_model.pt PORT=5560 GPU=3 \\
        bash deployment/local_infer_key_insertion.sh
    (the stage-2 checkpoint serves both rounds: stage 2 freezes the stage-1 base, so a plain predict IS stage 1)
Client (this box, the robot's ROS env; needs pyzmq + msgpack, as run_vtla_fused.py):
    roslaunch aloha 4arms_tactile_teleop.launch
    python3 aloha_scripts/run_tacpac.py --host 10.240.77.20 --port 5560 \\
        --prompt "insert the key into the padlock" [--refine]

  * without --refine: one plain chunk per ``predict`` (stage 1 alone, the paper's "w/o tactile expert");
    with --refine: full TacPAC - each chunk is a ``prepare`` and, while it runs, a background thread sends ``refine``
    ticks with the live touch (tacpac_runtime.py: write-back from m + d, original plan + correction, never cumulative);
  * the chunk is commanded at --fps (default 25 = the training data's rate) and the arms hold while the next chunk is
    computed (about 2 s on an A6000: TacPAC plans the next chunk only once the horizon is exhausted);
  * episode start: after homing and the start key, --warmup-frames tactile frames are captured with the robot still
    (0.6 s) and sent with ``reset``: the server's stress baseline (training: each episode's first 15 frames). Do not
    touch the pads or move the objects during that time;
  * state = the 14 joints as the training data stores them (gripper entries: normalized FINGER position, the HDF5
    recorders' convention, as run_vtla_fused.py --data hdf5); actions = absolute joint targets, clamped per arm and
    commanded exactly as run_vtla_fused.py;
  * images: every view fit to 256 x 256 here (cameras crop, tactile stretch), lossless PNG (tacpac_zmq_client.py);
  * keys during an episode: RIGHT = finish now (counts as done; ignored in the first second), LEFT / r = abort and
    redo the round, ESC / q = stop and park the arms;
  * one JSONL log per episode in --log-dir: the warm-up, chunk starts (plan rows, round trip, server time), refine
    replies (m, d, write-back stats), chunk ends (commanded rows) and an end record (overruns, refine totals).
Helpers from run_vtla_policy.py / run_vtla_fused.py are imported unchanged (neither file is modified).
"""

import argparse
import logging
import time

from constants import (PUPPET_LEFT_GRIPPER_JOINT_CLOSE, PUPPET_LEFT_GRIPPER_JOINT_OPEN,
                       PUPPET_RIGHT_GRIPPER_JOINT_CLOSE, PUPPET_RIGHT_GRIPPER_JOINT_OPEN)
from one_side_teleop import KeyboardControl
from real_env import make_real_env
from record_episodes_aloha2_vtla import DEFAULT_TACTILE_MAP, TACTILE_SENSORS, video_sources
from run_vtla_fused import FINISH_HOLDOFF_S, EpisodeLog, command, observation_state, poll, split_frames
from run_vtla_policy import STALE_STREAM_S, RGBStreams, home_puppets, park_puppets_on_quit
from tactile_stream import DEFAULT_MAX_TACTILE_AGE_S
from tacpac_runtime import run_episode
from tacpac_zmq_client import WARMUP_FRAMES, TacpacClient


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True, help="policy server host, e.g. 10.240.77.20")
    p.add_argument("--port", type=int, default=5560)
    p.add_argument("--prompt", default="insert the key into the padlock",
                   help="must equal the training task text (the server looks its text embedding up by it)")
    p.add_argument("--fps", type=float, default=25.0, help="execution rate = the training data's frame rate")
    p.add_argument("--state-gripper", "--state_gripper", dest="state_gripper", choices=("finger", "joint"),
                   default="finger", help="gripper entries of the state (finger = the HDF5 recorders, the training data)")
    p.add_argument("--third_camera", choices=("cam_high", "cam_low"), default="cam_high")
    for slot, sensor in DEFAULT_TACTILE_MAP.items():
        p.add_argument("--" + slot, choices=TACTILE_SENSORS, default=sensor)
    p.add_argument("--action_horizon", type=int, default=48, help="rows of each returned chunk commanded at most")
    p.add_argument("--max_episode_steps", type=int, default=1500, help="default 1500 = 60 s at 25 Hz")
    p.add_argument("--num_episodes", type=int, default=1)
    p.add_argument("--warmup-frames", "--warmup_frames", dest="warmup_frames", type=int, default=WARMUP_FRAMES,
                   help="episode-start tactile frames for the server's stress baseline (training: 15)")
    p.add_argument("--gripper_moving_time", type=float, default=None)
    p.add_argument("--stream_timeout", type=float, default=5.0)
    p.add_argument("--max_stream_age", type=float, default=STALE_STREAM_S)
    p.add_argument("--max_tactile_age", type=float, default=DEFAULT_MAX_TACTILE_AGE_S)
    p.add_argument("--refine", action="store_true", help="full TacPAC: prepare + asynchronous refine ticks")
    p.add_argument("--refine-timeout", "--refine_timeout", dest="refine_timeout", type=float, default=2.0,
                   help="reply timeout of one refine (s)")
    p.add_argument("--refine-every", "--refine_every", dest="refine_every", type=int, default=1,
                   help="at least this many rows between refines (1 = as soon as the previous reply is in)")
    p.add_argument("--refine-stop", "--refine_stop", dest="refine_stop", type=int, default=None,
                   help="no new refine in the last N rows of a chunk (default adaptive: max recent d + 1)")
    p.add_argument("--refine-max-delta", "--refine_max_delta", dest="refine_max_delta", type=float, default=0.0,
                   help="cap on |corrected - plan| per arm joint, rad (0 = none, the paper)")
    p.add_argument("--refine-max-grip-delta", "--refine_max_grip_delta", dest="refine_max_grip_delta", type=float,
                   default=0.0, help="cap on |corrected - plan| per gripper action (0 = none, the paper)")
    p.add_argument("--refine-blend", "--refine_blend", dest="refine_blend", type=int, default=1,
                   help="reach each new correction over N rows (1 = replace at once, the paper)")
    p.add_argument("--timeout", type=float, default=30.0, help="reply timeout of reset / predict / prepare (s)")
    p.add_argument("--log-dir", "--log_dir", dest="log_dir", default="logs/tacpac")
    return p


def check_args(args):
    if args.fps <= 0 or args.action_horizon < 1 or args.max_episode_steps < 1:
        raise SystemExit("--fps, --action_horizon and --max_episode_steps must be positive")
    if args.warmup_frames < 1:
        raise SystemExit("--warmup-frames must be >= 1")
    if args.refine_timeout <= 0 or args.refine_every < 1 or args.refine_blend < 1:
        raise SystemExit("--refine-timeout must be > 0, --refine-every and --refine-blend >= 1")
    if args.refine_max_delta < 0 or args.refine_max_grip_delta < 0:
        raise SystemExit("--refine-max-delta / --refine-max-grip-delta must be >= 0")
    if args.refine_stop is not None and args.refine_stop < 0:
        raise SystemExit("--refine-stop must be >= 0")
    return args


def robot_episode(client, env, streams, sources, args, keyboard, log, clock=time.monotonic):
    dt = 1.0 / args.fps
    moving_time = args.gripper_moving_time or dt
    accel_time = min(moving_time / 2.0, dt)
    for bot in (env.puppet_bot_left, env.puppet_bot_right):
        bot.arm.set_trajectory_time(moving_time=moving_time, accel_time=accel_time)
    left_names = env.puppet_bot_left.arm.group_info.joint_names
    right_names = env.puppet_bot_right.arm.group_info.joint_names
    calibration = [(PUPPET_LEFT_GRIPPER_JOINT_CLOSE, PUPPET_LEFT_GRIPPER_JOINT_OPEN),
                   (PUPPET_RIGHT_GRIPPER_JOINT_CLOSE, PUPPET_RIGHT_GRIPPER_JOINT_OPEN)]
    models = (env.puppet_bot_left.arm.robot_des, env.puppet_bot_right.arm.robot_des)

    def observe(with_cams):
        frames = streams.snapshot(args.max_stream_age)
        cams, tacs = split_frames(frames, sources, streams.tactile_names)
        state = observation_state(args.state_gripper, env.puppet_bot_left.dxl.joint_states,
                                  env.puppet_bot_right.dxl.joint_states, left_names, right_names, calibration, models)
        return state, (cams if with_cams else None), tacs

    def do_command(row):
        command(env, row, moving_time, accel_time)

    if hasattr(streams, "wait_fresh_tactile"):
        streams.wait_fresh_tactile(time.time())                 # the warm-up reads frames delivered after homing
    keyboard.drain()
    t_start = clock()
    return run_episode(client, observe, do_command, args, log,
                       operator_event=lambda: poll(keyboard, finish_ok=clock() - t_start >= FINISH_HOLDOFF_S),
                       clock=clock)


def main():
    logging.basicConfig(level=logging.INFO)
    args = check_args(build_arg_parser().parse_args())
    logging.info("TacPAC client: %s, %.1f Hz, horizon %d, gripper state %s, warm-up %d frames", "full TacPAC (--refine)"
                 if args.refine else "stage 1 alone (plain predict)", args.fps, args.action_horizon,
                 args.state_gripper, args.warmup_frames)
    tactile_map = {slot: getattr(args, slot) for slot in DEFAULT_TACTILE_MAP}
    sources = video_sources(args.third_camera, tactile_map)
    client = TacpacClient(args.host, args.port, timeout_s=args.timeout)
    meta = client.check_server(need_stateful=args.refine)   # fail here, before the arms move
    logging.info("TacPAC server %s answered: stat_key %s, stateful tactile %s", client.addr, meta.get("stat_key"),
                 meta.get("supports_stateful_tactile"))
    env = make_real_env(init_node=True, setup_robots=True)
    streams = RGBStreams(sources, tactile_map, max_tactile_age=args.max_tactile_age)
    keyboard = KeyboardControl()
    try:
        logging.info("Waiting for camera/tactile streams...")
        streams.wait_ready(args.stream_timeout, args.max_stream_age)
        episode = 0
        while episode < args.num_episodes:
            logging.info("Homing both puppet arms to START_ARM_POSE...")
            home_puppets(env)
            if not keyboard.enabled:
                logging.info("Homed. No tty on stdin: starting immediately.")
            else:
                print("Homed. Press the RIGHT arrow key to start (ESC to quit).")
                keyboard.drain()
                started = False
                while not started:
                    for event in keyboard.poll():
                        if event == "right":
                            started = True
                        elif event == "esc":
                            park_puppets_on_quit()
                            return
                    time.sleep(0.02)
                print("Capturing the tactile baseline ({:.1f} s, keep still)... then RIGHT = finish this episode "
                      "(counts as done; ignored in its first {:g} s), LEFT or r = abort and re-home, ESC/q = stop."
                      .format(args.warmup_frames / args.fps, FINISH_HOLDOFF_S))
            log = EpisodeLog(args.log_dir, episode)
            try:
                outcome = robot_episode(client, env, streams, sources, args, keyboard, log)
            finally:
                log.close()
            logging.info("Episode %d/%d: %s (log %s).", episode + 1, args.num_episodes,
                         "finished early by the operator" if outcome == "finish" else outcome, log.path)
            if outcome == "quit":
                park_puppets_on_quit()
                break
            if outcome == "reset":
                print("Reset: re-homing and retrying this round...")
                continue
            episode += 1
    finally:
        streams.close()
        keyboard.close()
        client.close()


if __name__ == "__main__":
    main()
