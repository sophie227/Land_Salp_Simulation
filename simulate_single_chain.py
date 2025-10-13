"""Entry point for simulating a single chain system."""

from __future__ import annotations

import argparse
import datetime
import os
from pathlib import Path
from typing import Iterable

import jax
import jax.numpy as jnp
import numpy as np

from animation import animate
from chain_system import system_setup
from control import control_optimization
from simulation import simulate
from utilities import linear_transformation, rotational_transformation, save_system

# Enable 64-bit mode in JAX.
os.environ["JAX_ENABLE_X64"] = "True"
jax.config.update("jax_enable_x64", True)


def create_chain_properties(
    num_links: int,
    link_lengths: Iterable[float] | None = None,
    link_drag: Iterable[Iterable[float]] | None = None,
    joint_drag: Iterable[float] | None = None,
    desired_velocity: Iterable[float] | None = None,
    control_frequency: float | None = None,
    control_weight: np.ndarray | None = None,
    state_weight: float | None = None,
    preset: str = "default",
) -> dict:
    """Construct chain properties for a single simulation.

    Args:
        num_links: Number of links in the chain.
        link_lengths: Optional sequence of link lengths. Defaults to 0.1 for each
            link when ``None``.
        link_drag: Optional sequence defining viscous drag for each link. Each
            entry should contain translational and rotational drag coefficients.
        joint_drag: Optional sequence defining viscous drag for each joint.
        desired_velocity: Desired system velocity vector.
        control_frequency: Control frequency in Hertz.
        control_weight: Quadratic control weight matrix.
        state_weight: Scalar weight for the state penalty used in feedback design.
        preset: Named configuration preset. Use ``"landsalp"`` for the LandSalp
            setup or ``"default"`` for the generic configuration.

    Returns:
        dict: Chain properties compatible with :mod:`control` and
            :mod:`simulation`.
    """
    preset_lower = preset.lower()
    if preset_lower == "landsalp" and num_links != 3:
        raise ValueError("The LandSalp setup requires num_links to be 3.")

    if preset_lower == "landsalp":
        link_lengths_array = np.full(num_links, 0.272, dtype=float)
        metric_values = np.array([
            55.9391132123883,
            42.7271292888873,
            0.672610159747101,
            73.6550095135866,
            86.9260000716748,
            0.732163721002381,
            57.7606726799271,
            23.2992071846928,
            0.260241461846964,
            0.0115428947804543,
            0.0136861092419662,
        ], dtype=float)
        link_drag_array = metric_values[: num_links * 3].reshape(num_links, 3)
        joint_drag_array = metric_values[num_links * 3 :]
        desired_velocity_array = (
            np.asarray(desired_velocity, dtype=float)
            if desired_velocity is not None
            else np.concatenate([
                np.array([0.03 / 6, 0.0, 0.0], dtype=float),
                np.zeros(num_links - 1, dtype=float),
            ])
        )
        control_frequency = (
            control_frequency if control_frequency is not None else 1.0 / 6
        )
        control_weight_matrix = (
            np.asarray(control_weight, dtype=float)
            if control_weight is not None
            else np.diag(1.0 / (np.array([32, 14, 32], dtype=float) / 60.0 * 2.0 * np.pi * (0.08255 / 2.0) / 4.0) ** 2) / 6.0**2
        )
        state_weight_value = state_weight if state_weight is not None else 1.0
        thruster_positions_x = np.array([0.0140, 0.0128, 0.0140], dtype=float)
        thruster_positions_y = np.array([0.0091, -0.0107, 0.0091], dtype=float)
        thruster_orientations = np.deg2rad(np.array([-57.0, -130.0, -57.0], dtype=float))
        thruster_relative_pose = []
        for x_pos, y_pos, theta in zip(
            thruster_positions_x, thruster_positions_y, thruster_orientations
        ):
            translation = linear_transformation(np.array([x_pos, y_pos], dtype=float))
            rotation = rotational_transformation(theta)
            thruster_relative_pose.append(translation @ rotation)
        thruster_relative_pose_array = np.stack(thruster_relative_pose)
        link_metric_frames = thruster_relative_pose_array
        thruster_velocity_scale = np.array(
            [55.9391132123883, 73.6550095135866, 57.7606726799271], dtype=float
        )
        return system_setup(
            num_links=num_links,
            num_joints=num_links - 1,
            link_lengths=link_lengths_array,
            link_viscous_drag=link_drag_array,
            joint_viscous_drag=joint_drag_array,
            thruster_relative_pose=thruster_relative_pose_array,
            nominal_joint_angles=np.zeros(num_links - 1),
            desired_velocity=desired_velocity_array,
            control_frequency=control_frequency,
            control_weight=control_weight_matrix,
            state_weight=state_weight_value,
            control_mode="velocity",
            thruster_velocity_scale=thruster_velocity_scale,
            link_metric_frames=link_metric_frames,
        )

    num_joints = num_links - 1
    base_links = 3
    total_chain_length = 0.1 * base_links
    scale = base_links / max(1, num_links)
    link_length_value = total_chain_length / max(1, num_links)
    if link_lengths is not None:
        link_lengths_array = np.asarray(link_lengths, dtype=float)
    else:
        link_lengths_array = np.full(num_links, link_length_value, dtype=float)
    if link_drag is not None:
        link_drag_array = np.asarray(link_drag, dtype=float)
    else:
        base_drag = np.array([0.5, 1.0, 1.0 / 12.0], dtype=float)
        drag_scale = np.array([scale, scale, scale**2], dtype=float)
        link_drag_array = np.tile(base_drag * drag_scale, (num_links, 1))
    joint_drag_array = np.full(num_joints, 0.001, dtype=float)
    desired_velocity_array = np.concatenate(
        [
            np.array([0.05, 0.0, 0.0], dtype=float),
            np.zeros(num_joints, dtype=float),
        ]
    )
    control_weight_matrix = (
        np.asarray(control_weight, dtype=float)
        if control_weight is not None
        else np.eye(num_links)
    )
    control_frequency_value = 0.5
    state_weight_value = 2500.0

    if num_links % 2 == 0:
        thruster_relative_pose = np.array(
            [
                rotational_transformation(3 * np.pi / 4),
                rotational_transformation(-3 * np.pi / 4),
            ]
            * int(num_links / 2)
        )
    else:
        thruster_relative_pose = np.array(
            [
                rotational_transformation(3 * np.pi / 4),
                rotational_transformation(-3 * np.pi / 4),
            ]
            * int(num_links / 2)
            + [rotational_transformation(3 * np.pi / 4)]
        )

    return system_setup(
        num_links=num_links,
        num_joints=num_joints,
        link_lengths=link_lengths_array,
        link_viscous_drag=link_drag_array,
        joint_viscous_drag=joint_drag_array,
        thruster_relative_pose=thruster_relative_pose,
        nominal_joint_angles=np.zeros(num_joints),
        desired_velocity=desired_velocity_array,
        control_frequency=control_frequency_value,
        control_weight=control_weight_matrix,
        state_weight=state_weight_value,
        control_mode="force",
    )


def run_single_chain_simulation(
    chain_props: dict,
    simulation_cycles: int,
    save_directory: Path,
    animate_result: bool = False,
) -> tuple[Path, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Simulate a single chain system and persist the results.

    Args:
        chain_props: Chain properties produced by :func:`create_chain_properties`.
        simulation_cycles: Number of gait cycles to simulate.
        save_directory: Directory in which the results pickle file is stored.
        animate_result: Whether to animate the trajectory during execution.

    Returns:
        Tuple containing the pickle path, time vector, state trajectory, and
        control input.
    """
    optimized_props = control_optimization(chain_props)
    nominal_shape = jnp.asarray(optimized_props["initial_shape"])
    num_joints = int(optimized_props["num_joints"])
    initial_configuration = jnp.concatenate(
        (jnp.zeros((3,)), nominal_shape)
    )
    initial_state = initial_configuration
    control_profile = jnp.asarray(optimized_props["control_profile"])

    t, y, u = simulate(initial_state, control_profile, simulation_cycles, optimized_props)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_directory.mkdir(parents=True, exist_ok=True)
    file_name = f"{optimized_props['num_links']}_{timestamp}.pkl"
    save_path = save_directory / file_name
    save_system({"chain_props": optimized_props, "t": t, "y": y, "u": u}, save_path)

    if animate_result:
        animate(t, y, u, optimized_props)

    return save_path, t, y, u


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the simulation script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-links", type=int, default=3, help="Number of chain links.")
    parser.add_argument(
        "--preset",
        choices=["default", "landsalp"],
        default="landsalp",
        help="Select a predefined configuration preset.",
    )
    parser.add_argument(
        "--simulation-cycles",
        type=int,
        default=10,
        help="Number of cycles to simulate.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("."),
        help="Directory where the pickle file is stored.",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Animate the resulting trajectory.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the single-chain simulation using command-line arguments."""
    args = parse_args()
    chain_props = create_chain_properties(args.num_links, preset=args.preset)
    run_single_chain_simulation(
        chain_props,
        simulation_cycles=args.simulation_cycles,
        save_directory=args.output_directory,
        animate_result=args.animate,
    )


if __name__ == "__main__":
    main()
