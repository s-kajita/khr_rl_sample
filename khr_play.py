import argparse
import csv
import os
import pickle
import time
from datetime import datetime
from importlib import metadata

import pygame
import torch

try:
    if int(metadata.version("rsl-rl-lib").split(".")[0]) < 5:
        raise ImportError
except (metadata.PackageNotFoundError, ImportError, ValueError) as e:
    raise ImportError("Please install 'rsl-rl-lib>=5.0.0'.") from e
from rsl_rl.runners import OnPolicyRunner

import genesis as gs
from genesis.vis.keybindings import Key, KeyAction, Keybind

from khr_env import KHREnv

env = []

# Joystick axes (same assignment as khrbase_joystick.py). Up/left are negative.
AXIS_LIN_VEL_X = 1  # left stick up/down    -> forward/backward
AXIS_LIN_VEL_Y = 0  # left stick left/right -> sideways
AXIS_ANG_VEL = 3    # right stick left/right -> turn
DEADZONE = 0.05
STICK_GAIN = 1.1    # reach the maximum command slightly before full tilt


# Cursor keys: (command index, direction). Index 0: forward velocity, 2: turn rate
CURSOR_KEYS = {
    Key.UP: (0, 1.0),
    Key.DOWN: (0, -1.0),
    Key.LEFT: (2, 1.0),
    Key.RIGHT: (2, -1.0),
}
KEY_TIMEOUT = 0.3   # [s] treat a key as released when the viewer stops reporting it


def init_joystick():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No joystick found: use the cursor keys.")
        return None
    joy = pygame.joystick.Joystick(0)
    joy.init()
    print("Joystick:", joy.get_name())
    return joy


class CursorKeys:
    """Track which cursor keys are held down in the Genesis viewer window."""

    def __init__(self, viewer):
        self.last_seen = {}
        for key in CURSOR_KEYS:
            viewer.register_keybinds(
                Keybind(f"cmd_{key}_press", key, KeyAction.PRESS, callback=self._press, args=(key,)),
                Keybind(f"cmd_{key}_hold", key, KeyAction.HOLD, callback=self._hold, args=(key,)),
                Keybind(f"cmd_{key}_release", key, KeyAction.RELEASE, callback=self._release, args=(key,)),
            )

    def _press(self, key):
        self.last_seen[key] = time.monotonic()

    def _hold(self, key):
        if key in self.last_seen:
            self.last_seen[key] = time.monotonic()

    def _release(self, key):
        self.last_seen.pop(key, None)

    def read(self):
        """Return [lin_vel_x, lin_vel_y, ang_vel], each within -1..1."""
        values = [0.0, 0.0, 0.0]
        now = time.monotonic()
        for key, (index, direction) in CURSOR_KEYS.items():
            # No release event arrives if the window loses focus, hence the timeout
            if now - self.last_seen.get(key, float("-inf")) < KEY_TIMEOUT:
                values[index] += direction
        return values


class StateLogger:
    """Record robot states between two presses of the L key and save them as CSV."""

    def __init__(self, env, save_dir="logs"):
        self.env = env
        self.save_dir = save_dir
        self.rows = None  # None: not logging
        self.toggle_requested = False
        joints = env.env_cfg["joint_names"]
        self.header = (
            ["time"]  # [s] simulation time from the start of logging
            + [f"base_euler_{axis}" for axis in ("roll", "pitch", "yaw")]  # [deg]
            + [f"dof_pos_{name}" for name in joints]  # [rad]
            + [f"dof_vel_{name}" for name in joints]  # [rad/s]
        )
        viewer = env.scene.viewer
        viewer.remove_keybind("link_frame")  # Genesis uses L to show link frames
        viewer.register_keybinds(Keybind("toggle_logging", Key.L, KeyAction.PRESS, callback=self._request_toggle))

    def _request_toggle(self):
        # Called from the viewer thread: only set a flag, update() does the work
        self.toggle_requested = True

    def update(self):
        """Call once after every env.step()."""
        if self.toggle_requested:
            self.toggle_requested = False
            if self.rows is None:
                self.start()
            else:
                self.stop()
        if self.rows is not None:
            env = self.env
            states = torch.cat((env.base_euler[0], env.dof_pos[0], env.dof_vel[0])).tolist()
            self.rows.append([round(len(self.rows) * env.dt, 6)] + states)

    def start(self):
        self.rows = []
        self.filename = os.path.join(self.save_dir, datetime.now().strftime("log_%Y%m%d_%H%M%S.csv"))
        print("Logging started (press L again to stop and save)")

    def stop(self):
        """Save the CSV file if logging is active."""
        if self.rows is None:
            return
        rows, self.rows = self.rows, None
        with open(self.filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.header)
            writer.writerows(rows)
        print(f"Logging stopped: saved {len(rows)} samples to {self.filename}")


def read_joystick(joy):
    """Return [lin_vel_x, lin_vel_y, ang_vel], each within -1..1."""
    if joy is None:
        return [0.0, 0.0, 0.0]
    pygame.event.pump()
    values = [joy.get_axis(axis) for axis in (AXIS_LIN_VEL_X, AXIS_LIN_VEL_Y, AXIS_ANG_VEL)]
    return [0.0 if abs(v) < DEADZONE else max(-1.0, min(1.0, -v * STICK_GAIN)) for v in values]


def scale_command(value, cmd_range):
    """Map -1..1 to a velocity within the range used for training."""
    low, high = cmd_range
    return value * max(high, 0.0) if value > 0 else value * max(-low, 0.0)


def read_command(joy, keys, command_cfg):
    """Add joystick and cursor key inputs, limited to the training range."""
    ranges = [command_cfg[name] for name in ("lin_vel_x_range", "lin_vel_y_range", "ang_vel_range")]
    return [
        scale_command(max(-1.0, min(1.0, j + k)), cmd_range)
        for j, k, cmd_range in zip(read_joystick(joy), keys.read(), ranges)
    ]


def set_command(env, command):
    command = torch.tensor(command, dtype=gs.tc_float, device=gs.device)
    env.commands[:] = command
    # env.step() resamples commands periodically and on reset. Collapse the
    # sampling range so that resampling also returns the user's command.
    env.commands_limits = (command, command)


def main():
    global env
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="khr-walking")
    parser.add_argument("--ckpt", "-I", "-c", type=int, default=100)
    args = parser.parse_args()

    joy = init_joystick()

    gs.init(backend=gs.cpu,logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    with open(f"logs/{args.exp_name}/cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}
    env_cfg["episode_length_s"] = 3600.0  # avoid timeout resets while driving

    env = KHREnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(os.path.join(log_dir, f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    keys = CursorKeys(env.scene.viewer)
    logger = StateLogger(env)

    set_command(env, [0.0, 0.0, 0.0])
    obs_dict = env.reset()
    try:
        with torch.no_grad():
            while True:
                set_command(env, read_command(joy, keys, command_cfg))
                actions = policy(obs_dict)
                obs_dict, rews, dones, infos = env.step(actions)
                logger.update()
    finally:
        logger.stop()  # keep the data if the program ends while logging


if __name__ == "__main__":
    main()

"""
# evaluation
# joystick   : left stick = walk forward/backward/sideways, right stick = turn
# cursor keys: up/down = walk forward/backward, left/right = turn (click the viewer window first)
# L key      : start logging / stop logging and save logs/log_YYYYMMDD_HHMMSS.csv
python khr_play.py -e khr-walking --ckpt 100
"""
