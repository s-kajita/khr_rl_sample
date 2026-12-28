import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ["#257de0", "#f47230", "#00b894"]  # colorblind-safe
INK = "#666666"
GRID = "#e7e7e7"


def latest_log():
    files = sorted(glob.glob("logs/log_*.csv"))  # the names sort by date and time
    if not files:
        raise SystemExit("No logs/log_*.csv found. Record one with khr_play.py (L key).")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Plot joint position and velocity logged by khr_play.py")
    parser.add_argument("file", nargs="?", help="CSV file (default: the latest logs/log_*.csv)")
    parser.add_argument("-j", "--joint", nargs="+", default=["r_knee_pitch"], help="joint name(s), up to 3")
    parser.add_argument("-s", "--save", metavar="PNG", help="save the figure to this file instead of showing it")
    args = parser.parse_args()

    filename = args.file or latest_log()
    df = pd.read_csv(filename)

    joints = [c.removeprefix("dof_pos_") for c in df.columns if c.startswith("dof_pos_")]
    unknown = [j for j in args.joint if j not in joints]
    if unknown:
        parser.error(f"unknown joint: {', '.join(unknown)}\navailable: {', '.join(joints)}")
    if len(args.joint) > len(COLORS):
        parser.error(f"at most {len(COLORS)} joints can be plotted at once")

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    panels = [("dof_pos_", "Position [deg]"), ("dof_vel_", "Velocity [deg/s]")]
    # The CSV file is in rad and rad/s
    for ax, (prefix, ylabel) in zip(axes, panels):
        for joint, color in zip(args.joint, COLORS):
            ax.plot(df["time"], np.degrees(df[prefix + joint]), color=color, linewidth=1.5, label=joint)
        ax.set_ylabel(ylabel, color=INK)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0)
    axes[1].set_xlabel("Time [s]", color=INK)

    if len(args.joint) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=len(args.joint), frameon=False)
        title = os.path.basename(filename)
    else:
        title = f"{args.joint[0]}  ({os.path.basename(filename)})"
    fig.suptitle(title, x=0.01, ha="left")

    if args.save:
        fig.savefig(args.save, dpi=150)
        print("Saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

"""
python plot_log.py                                    # right knee, latest log
python plot_log.py -j r_knee_pitch l_knee_pitch       # compare joints
python plot_log.py logs/log_20261228_174312.csv -j r_hip_pitch -s hip.png
"""
