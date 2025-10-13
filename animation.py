"""Matplotlib-based animation helpers for salp chain simulations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib.animation as mpl_animation
import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.patches import FancyArrowPatch
import numpy as np

import jax.numpy as jnp
from jax import vmap

from chain_system import forward_kinematics
from utilities import linear_transformation, rotational_transformation

ChainProperties = Mapping[str, Any]


def _select_animation_writer(
    playback_speed: float,
) -> tuple[type[mpl_animation.MovieWriter], str, dict[str, Any]]:
    """Select an available Matplotlib writer and matching file extension."""

    # Target an effective playback rate close to 60 FPS scaled by playback_speed.
    target_fps = max(1, int(np.round(60.0 / playback_speed)))
    writer_preferences = (
        ("ffmpeg", ".mp4", {"fps": target_fps, "bitrate": -1}),
        ("pillow", ".gif", {"fps": target_fps}),
    )
    for writer_name, extension, kwargs in writer_preferences:
        if mpl_animation.writers.is_available(writer_name):
            return mpl_animation.writers[writer_name], extension, kwargs
    available = ", ".join(sorted(mpl_animation.writers.list())) or "none"
    raise RuntimeError(
        "No supported animation writers are available."
        f" Detected writers: {available}."
    )


def _compute_chain_geometry(
    state: jnp.ndarray, chain_props: ChainProperties
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes joint and thruster geometry for a single state."""

    joint_angles = state[3:]
    relative_poses = forward_kinematics(joint_angles, chain_props)
    base_transform = linear_transformation(state[:2]) @ rotational_transformation(state[2])
    link_poses = vmap(lambda pose: base_transform @ pose)(relative_poses)
    link_lengths = jnp.asarray(chain_props["link_lengths"], dtype=jnp.float64)

    def _endpoints(pose: jnp.ndarray, length: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Returns start and end joint positions for ``pose``."""

        start_pose = pose @ linear_transformation(jnp.array([-0.5 * length, 0.0]))
        end_pose = pose @ linear_transformation(jnp.array([0.5 * length, 0.0]))
        return start_pose[:2, 2], end_pose[:2, 2]

    starts, ends = vmap(_endpoints)(link_poses, link_lengths)
    joint_positions = jnp.concatenate([starts[:1], ends], axis=0)

    thruster_relative_pose = jnp.asarray(
        chain_props["thruster_relative_pose"], dtype=jnp.float64
    )
    thruster_poses = vmap(lambda pose, offset: pose @ offset)(
        link_poses, thruster_relative_pose
    )
    thruster_positions = thruster_poses[:, :2, 2]
    thruster_axes = thruster_poses[:, :2, 0]

    return joint_positions, thruster_positions, thruster_axes


def animate(
    time_steps: jnp.ndarray,
    state_trajectory: jnp.ndarray,
    control_trajectory: jnp.ndarray,
    chain_props: ChainProperties,
    output_paths: Mapping[str, Path | str] | Path | str | None = None,
    show: bool = True,
    playback_speed: float = 6.0,
    export_basename: str | None = None,
    show_force_arrow: bool = True,
) -> Mapping[str, mpl_animation.FuncAnimation]:
    """Creates synchronized animations summarizing simulation results.

    Args:
        time_steps: Simulation time vector.
        state_trajectory: Pose and joint trajectory, ``(N, 3 + m)``.
        control_trajectory: Control trajectory, ``(N, k)``.
        chain_props: Chain configuration dictionary.
        output_paths: Optional mapping for exported animations. Supported keys are
            ``"chain"``, ``"joints"``, and ``"controls"``. A directory path can also
            be provided, in which case default filenames are used.
        show: Whether to display the animations interactively.
        playback_speed: Desired playback speed multiplier when exporting video.
        export_basename: Optional prefix used for generated video filenames when
            ``output_paths`` is a directory.

    Returns:
        Mapping from animation name to the created matplotlib ``FuncAnimation``
        instances.
    """

    time_steps = np.asarray(time_steps)
    state_trajectory = np.asarray(state_trajectory)
    control_trajectory = np.asarray(control_trajectory)

    if playback_speed <= 0:
        raise ValueError("playback_speed must be positive.")

    num_frames = len(time_steps)
    num_joints = state_trajectory.shape[1] - 3

    (
        joint_positions_per_frame,
        thruster_positions_per_frame,
        thruster_axes_per_frame,
    ) = vmap(lambda s: _compute_chain_geometry(s, chain_props))(  # noqa: B950
        jnp.asarray(state_trajectory)
    )
    joint_positions_per_frame = np.asarray(joint_positions_per_frame)
    thruster_positions_per_frame = np.asarray(thruster_positions_per_frame)
    thruster_axes_per_frame = np.asarray(thruster_axes_per_frame)
    body_path = state_trajectory[:, :2]
    base_positions = body_path

    def _axis_limits(values: np.ndarray) -> tuple[float, float]:
        """Returns padded axis limits for the provided data."""

        data_min = float(np.min(values))
        data_max = float(np.max(values))
        if np.isclose(data_min, data_max):
            padding = abs(data_min) * 0.1 + 0.1
            return data_min - padding, data_max + padding
        span = data_max - data_min
        padding = span * 0.05
        return data_min - padding, data_max + padding

    fig_chain, ax_chain = plt.subplots(figsize=(6, 6))
    ax_chain.set_xlabel("x [m]")
    ax_chain.set_ylabel("y [m]")
    ax_chain.set_aspect("equal", adjustable="box")
    chain_reach = float(np.sum(np.asarray(chain_props["link_lengths"], dtype=np.float64)))
    min_padding = 0.5 * chain_reach if chain_reach > 0 else 0.5
    if joint_positions_per_frame.size:
        joint_offsets = joint_positions_per_frame - base_positions[:, None, :]
        max_joint_offset = float(
            np.max(np.linalg.norm(joint_offsets, axis=-1))
        )
    else:
        max_joint_offset = 0.0
    max_joint_offset = max(max_joint_offset, 0.5 * chain_reach)
    half_extent_padding = max_joint_offset + min_padding
    half_extent_padding = max(half_extent_padding, 0.25)
    initial_base_position = body_path[0] if len(body_path) else np.zeros(2)
    desired_velocity = np.asarray(chain_props.get("desired_velocity", []), dtype=float)
    desired_xy_velocity = (
        desired_velocity[:2] if desired_velocity.size >= 2 else np.zeros(2)
    )
    chain_joint_line, = ax_chain.plot(
        [], [], "-o", lw=2, color="tab:blue", label="Joints"
    )
    chain_body_path_line, = ax_chain.plot(
        [], [], "--", lw=1, color="tab:gray", label="Body path"
    )
    arrow_patches: list[FancyArrowPatch] = []
    if show_force_arrow and control_trajectory.size:
        num_thrusters = thruster_positions_per_frame.shape[1]
        if num_thrusters:
            for _ in range(num_thrusters):
                patch = FancyArrowPatch(
                    (0.0, 0.0),
                    (0.0, 0.0),
                    mutation_scale=12,
                    color="tab:red",
                    arrowstyle="-|>",
                    linewidth=2.0,
                )
                ax_chain.add_patch(patch)
                arrow_patches.append(patch)

    if control_trajectory.size:
        if control_trajectory.ndim == 1:
            control_profile = control_trajectory[:, None]
        else:
            control_profile = control_trajectory
        max_force = (
            float(np.max(np.abs(control_profile))) if control_profile.size else 0.0
        )
    else:
        control_profile = np.zeros((num_frames, 1))
        max_force = 0.0
    arrow_length_scale = 0.6 * half_extent_padding

    fig_joints, ax_joints = plt.subplots(figsize=(6, 4))
    ax_joints.set_xlabel("Joint index")
    ax_joints.set_ylabel("Angle [rad]")
    ax_joints.set_xlim(0, max(1, num_joints - 1))
    joint_indices = np.arange(num_joints)
    joints_line, = ax_joints.plot(
        joint_indices, np.zeros_like(joint_indices), "o-", color="tab:orange"
    )
    joint_angles = state_trajectory[:, 3:]
    ax_joints.set_ylim(*_axis_limits(joint_angles))

    fig_controls, ax_controls = plt.subplots(figsize=(6, 4))
    ax_controls.set_xlabel("Thruster index")
    ax_controls.set_ylabel("Control input")
    control_indices = np.arange(control_trajectory.shape[1])
    control_line, = ax_controls.plot(
        control_indices, np.zeros_like(control_indices), "o-", color="tab:green"
    )
    if control_trajectory.size:
        ax_controls.set_ylim(*_axis_limits(control_trajectory))
    else:
        ax_controls.set_ylim(-1, 1)

    def update_chain(frame: int) -> tuple[Artist, ...]:
        joint_positions = joint_positions_per_frame[frame]
        chain_joint_line.set_data(joint_positions[:, 0], joint_positions[:, 1])
        chain_body_path_line.set_data(
            body_path[: frame + 1, 0], body_path[: frame + 1, 1]
        )
        timestamp = time_steps[frame]
        center_point = initial_base_position + desired_xy_velocity * timestamp
        center_x = float(center_point[0])
        center_y = float(center_point[1])
        ax_chain.set_xlim(center_x - half_extent_padding, center_x + half_extent_padding)
        ax_chain.set_ylim(center_y - half_extent_padding, center_y + half_extent_padding)
        if arrow_patches:
            thruster_positions = thruster_positions_per_frame[frame]
            thruster_axes = thruster_axes_per_frame[frame]
            controls = control_profile[frame]
            for thruster_index, patch in enumerate(arrow_patches):
                if thruster_index >= thruster_positions.shape[0]:
                    continue
                arrow_start = thruster_positions[thruster_index]
                direction = thruster_axes[thruster_index]
                control_value = (
                    controls[thruster_index]
                    if thruster_index < controls.shape[0]
                    else 0.0
                )
                length = 0.0
                if max_force > 0:
                    length = (control_value / max_force) * arrow_length_scale
                arrow_end = arrow_start - direction * length
                patch.set_positions(tuple(arrow_start), tuple(arrow_end))
        ax_chain.set_title(f"Chain configuration — t = {timestamp:.2f}s")
        artists: list[Artist] = [chain_joint_line, chain_body_path_line]
        if arrow_patches:
            artists.extend(arrow_patches)
        return tuple(artists)

    def update_joints(frame: int) -> tuple[Artist, ...]:
        joints_line.set_data(joint_indices, joint_angles[frame])
        timestamp = time_steps[frame]
        ax_joints.set_title(f"Joint angles — t = {timestamp:.2f}s")
        return (joints_line,)

    def update_controls(frame: int) -> tuple[Artist, ...]:
        control_line.set_data(control_indices, control_trajectory[frame])
        timestamp = time_steps[frame]
        ax_controls.set_title(f"Thruster control — t = {timestamp:.2f}s")
        return (control_line,)

    animation_builders = {
        "chain": (fig_chain, update_chain),
        "joints": (fig_joints, update_joints),
        "controls": (fig_controls, update_controls),
    }
    animations = {
        name: mpl_animation.FuncAnimation(
            fig,
            updater,
            frames=num_frames,
            interval=100,
            blit=False,
            repeat=False,
        )
        for name, (fig, updater) in animation_builders.items()
    }

    if output_paths:
        total_duration = float(time_steps[-1] - time_steps[0]) if num_frames > 1 else 0.0
        if total_duration > 0.0:
            target_frame_count = int(
                np.clip(
                    np.ceil((60.0 * total_duration) / playback_speed),
                    1,
                    max(1, num_frames * 10),
                )
            )
            export_frames = np.linspace(0, num_frames - 1, target_frame_count)
            export_frames = np.clip(np.round(export_frames).astype(int), 0, num_frames - 1)
        else:
            export_frames = np.arange(num_frames)
        writer_class, extension, writer_kwargs = _select_animation_writer(playback_speed)
        if isinstance(output_paths, Mapping):
            destinations = {key: Path(value) for key, value in output_paths.items()}
        else:
            base_dir = Path(output_paths)
            base_dir.mkdir(parents=True, exist_ok=True)
            destinations = {
                name: base_dir
                / (
                    f"{export_basename}_{name}{extension}"
                    if export_basename
                    else f"{name}{extension}"
                )
                for name in animations
            }
        for name in animations:
            if name not in destinations:
                continue
            destination = destinations[name]
            destination.parent.mkdir(parents=True, exist_ok=True)
            fig, updater = animation_builders[name]
            writer = writer_class(**writer_kwargs)
            with writer.saving(fig, destination, dpi=150):
                for frame in export_frames:
                    updater(int(frame))
                    writer.grab_frame()

    display_requested = show and not output_paths
    if display_requested:
        plt.show()
    else:
        plt.close(fig_chain)
        plt.close(fig_joints)
        plt.close(fig_controls)

    return animations
