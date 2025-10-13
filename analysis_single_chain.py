"""Plotting utilities for single-chain simulation results."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from animation import animate
from utilities import load_system, setup_plot


def plot_pose(ax: plt.Axes, t: Iterable[float], y: np.ndarray) -> None:
    """Plot the planar pose components over time.

    Args:
        ax: Matplotlib axes used for plotting.
        t: Time vector.
        y: State trajectory containing pose and joint angles.
    """
    ax.plot(t, y[:, 0], label="x")
    ax.plot(t, y[:, 1], label="y")
    ax.plot(t, y[:, 2], label="theta")
    ax.set_xlabel("Time")
    ax.set_ylabel("Pose")
    ax.set_title("Pose Trajectory (x, y, theta)")
    ax.legend()


def plot_joint_states(ax: plt.Axes, t: Iterable[float], y: np.ndarray) -> None:
    """Plot the joint angles over time.

    Args:
        ax: Matplotlib axes used for plotting.
        t: Time vector.
        y: State trajectory containing pose and joint angles.
    """
    num_joints = y.shape[1] - 3
    for index in range(num_joints):
        ax.plot(t, y[:, 3 + index], label=f"joint_{index}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Joint State")
    ax.set_title("Joint States Trajectory")
    ax.legend()


def plot_controls(ax: plt.Axes, t: Iterable[float], u: np.ndarray) -> None:
    """Plot the control inputs over time.

    Args:
        ax: Matplotlib axes used for plotting.
        t: Time vector.
        u: Control signal trajectory.
    """
    for index in range(u.shape[1]):
        ax.plot(t, u[:, index], label=f"thruster_{index}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Thrust")
    ax.set_title("Control Input")
    ax.legend()


def analyze_single_chain(
    pickle_path: Path,
    save_directory: Path | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Figure, plt.Figure]:
    """Create diagnostic plots for a single-chain simulation.

    Args:
        pickle_path: Path to the pickle file produced by the simulator.
        save_directory: Optional directory for saving the generated figures.
        show: Whether to display the figures interactively.

    Returns:
        Tuple[plt.Figure, plt.Figure, plt.Figure]: The pose, joint, and control
            figures.
    """
    system = load_system(pickle_path)
    t = np.asarray(system["t"])
    y = np.asarray(system["y"])
    u = np.asarray(system["u"])
    optimized_props = system.get("chain_props", {})

    setup_plot()
    pose_fig, pose_ax = plt.subplots()
    plot_pose(pose_ax, t, y)

    joint_fig, joint_ax = plt.subplots()
    plot_joint_states(joint_ax, t, y)

    control_fig, control_ax = plt.subplots()
    plot_controls(control_ax, t, u)

    if save_directory is not None:
        save_directory.mkdir(parents=True, exist_ok=True)
        base = pickle_path.stem
        pose_fig.savefig(save_directory / f"{base}_pose.svg", format="svg", bbox_inches="tight")
        joint_fig.savefig(save_directory / f"{base}_joint.svg", format="svg", bbox_inches="tight")
        control_fig.savefig(save_directory / f"{base}_control.svg", format="svg", bbox_inches="tight")

    export_basename = pickle_path.stem
    if save_directory is not None or show:
        animate(
            t,
            y,
            u,
            optimized_props,
            output_paths=save_directory,
            show=show,
            export_basename=export_basename,
        )
    if show:
        plt.show()

    return pose_fig, joint_fig, control_fig


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for single-chain analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickle_path", type=Path, help="Path to the simulation pickle file.")
    parser.add_argument(
        "--save-directory",
        type=Path,
        default=None,
        help="Optional directory for saving plots.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the plots interactively.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the single-chain analysis script."""
    args = parse_args()
    analyze_single_chain(args.pickle_path, args.save_directory, show=not args.no_show)


if __name__ == "__main__":
    main()
