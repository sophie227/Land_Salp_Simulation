"""Kinematics and control utilities for the salp chain system."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np
import jax.scipy.linalg
from equinox import filter_jit
from jax import lax, vmap
from jax.typing import ArrayLike

from utilities import (
    as_array,
    linear_transformation,
    rotational_transformation,
    transformation_to_adjoint,
    velocity_matrix_to_vector,
    velocity_vector_to_matrix,
    velocity_to_adjoint,
)

jax.config.update("jax_enable_x64", True)


ChainProperties = Mapping[str, Any]


def system_setup(
    num_links: int,
    num_joints: int,
    link_lengths: ArrayLike,
    link_viscous_drag: ArrayLike,
    joint_viscous_drag: ArrayLike,
    thruster_relative_pose: ArrayLike,
    nominal_joint_angles: ArrayLike,
    desired_velocity: ArrayLike,
    control_frequency: float | None,
    control_weight: ArrayLike,
    state_weight: float | None,
    control_mode: str = "force",
    thruster_velocity_scale: Optional[ArrayLike] = None,
    shape_mode_mapping: Optional[ArrayLike] = None,
    link_metric_frames: Optional[ArrayLike] = None,
) -> dict[str, Any]:
    """Builds an immutable dictionary describing the chain system.

    Args:
        num_links: Number of links in the chain.
        num_joints: Number of joints in the chain.
        link_lengths: Link lengths in meters.
        link_viscous_drag: Viscous drag tensors for each link.
        joint_viscous_drag: Viscous drag scalars for each joint.
        thruster_relative_pose: Relative thruster pose for each link.
        nominal_joint_angles: Nominal joint configuration in radians.
        desired_velocity: Desired body and joint velocity vector.
        control_frequency: Optional closed-loop control frequency in hertz.
        control_weight: Quadratic control weight matrix.
        state_weight: Optional scalar weight used for state penalty design.
        control_mode: Type of actuation provided by the thrusters. Accepts
            ``"force"`` (default) or ``"velocity"``.
        thruster_velocity_scale: Optional scaling factors that map commanded
            thruster velocities to applied forces when ``control_mode`` is set to
            ``"velocity"``.
        shape_mode_mapping: Optional shape-mode mapping matrix.
        link_metric_frames: Optional frames in which metrics are expressed.

    Returns:
        Dictionary of chain properties with NumPy-compatible payloads.
    """

    if thruster_velocity_scale is None:
        thruster_velocity_scale = np.ones(num_links)
    else:
        thruster_velocity_scale = np.asarray(thruster_velocity_scale, dtype=float)

    if shape_mode_mapping is None:
        num_shape_modes = num_links
        shape_mode_mapping = np.eye(num_links)
    else:
        num_shape_modes = np.asarray(shape_mode_mapping).shape[1]

    if link_metric_frames is None:
        link_metric_frames = np.tile(np.eye(3), (num_links, 1, 1))

    def _to_list(array: ArrayLike) -> list[Any]:
        return np.asarray(array, dtype=float).tolist()

    return {
        "num_links": int(num_links),
        "num_joints": int(num_joints),
        "num_shape_modes": int(num_shape_modes),
        "link_lengths": _to_list(link_lengths),
        "link_viscous_drag": _to_list(link_viscous_drag),
        "joint_viscous_drag": _to_list(joint_viscous_drag),
        "thruster_relative_pose": _to_list(thruster_relative_pose),
        "shape_mode_mapping": _to_list(shape_mode_mapping),
        "nominal_joint_angles": _to_list(nominal_joint_angles),
        "desired_velocity": _to_list(desired_velocity),
        "control_frequency": 1.0
        if control_frequency is None
        else float(control_frequency),
        "control_weight": _to_list(control_weight),
        "state_weight": 1.0 if state_weight is None else float(state_weight),
        "control_mode": str(control_mode),
        "thruster_velocity_scale": _to_list(thruster_velocity_scale),
        "link_metric_frames": _to_list(link_metric_frames),
    }


@filter_jit
def forward_kinematics(joint_angles: ArrayLike,
                       chain_props: ChainProperties) -> jnp.ndarray:
    """Compute the forward kinematics for the chain system.

    The function computes the pose of each link in SE(2) representation. The
    poses are first computed in the world frame and then updated to be
    expressed relative to a frame defined by the geometric center and the mean
    orientation of the chain.

    Args:
        joint_angles: Joint angles (in radians), shape (n-1,).
        chain_props: dict containing chain physical properties.

    Returns:
        A (n, 3, 3) jnp.ndarray of link poses.

    Raises:
        ValueError: If ``joint_angles`` does not have length ``num_links - 1``.
    """
    joint_angles = as_array(joint_angles)
    num_links = int(chain_props['num_links'])
    link_lengths = as_array(chain_props['link_lengths'])

    if joint_angles.shape[0] != num_links - 1:
        raise ValueError(
            "joint_angles must have length num_links - 1."
        )

    # Preallocate array.
    link_pose = jnp.zeros((num_links, 3, 3))
    # Set head link.
    link_pose = link_pose.at[0].set(jnp.eye(3))

    def body_fun(i, link_pose):
        """Loop body for forward kinematics update."""
        trans_half = linear_transformation(jnp.array([link_lengths[i] / 2, 0.0]))
        rot = rotational_transformation(joint_angles[i])
        joint_pose_i = jnp.dot(jnp.dot(link_pose[i], trans_half), rot)

        trans_half_next = linear_transformation(jnp.array([link_lengths[i + 1] / 2, 0.0]))
        link_pose_next = jnp.dot(joint_pose_i, trans_half_next)
        link_pose = link_pose.at[i + 1].set(link_pose_next)

        return link_pose

    link_pose = lax.fori_loop(0, num_links - 1, body_fun, link_pose)

    # Update poses relative to geometric center and mean orientation.
    translations = vmap(lambda h: h[:2, 2])(link_pose)
    geometric_center = jnp.mean(translations, axis=0)
    accumulated_angles = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(joint_angles)])
    mean_angle = jnp.mean(accumulated_angles)

    R_mean = rotational_transformation(mean_angle)
    T = jnp.block([[R_mean[:2, :2], geometric_center.reshape(2, 1)],
                   [jnp.zeros((1, 2)), jnp.array([[1]])]])
    T_inv = jnp.linalg.inv(T)

    update_pose = lambda h: jnp.dot(T_inv, h)
    link_pose = vmap(update_pose)(link_pose)

    return link_pose


@filter_jit
def differential_forward_kinematics(
    joint_angles: ArrayLike, chain_props: ChainProperties
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    r"""Compute the Jacobians relating configuration velocities to body velocities.

    For each link pose ``h`` the body velocity is given by

    .. math::

       \xi_h = \operatorname{vee}\left(h^{-1} \dot{h}\right)
               + \operatorname{Ad}_{h^{-1}} \xi_{\text{system}},

    where ``\operatorname{vee}`` maps an element of :math:`\mathfrak{se}(2)` to its
    vector representation and ``\xi_{\text{system}}`` denotes the velocity of the
    system body frame. The Jacobians returned by this function map the stacked
    configuration velocity ``[\xi_{\text{system}}; \dot{q}]`` to the body velocity of
    each link, each joint, and each thruster frame.

    Args:
        joint_angles: Joint angles with shape ``(num_joints,)``.
        chain_props: Chain physical properties.

    Returns:
        Tuple of Jacobian matrices with shapes ``(3 * num_links, 3 + num_joints)`` for
        the link velocities, ``(num_joints, 3 + num_joints)`` for the joint velocities,
        and ``(3 * num_links, 3 + num_joints)`` for the thruster velocities.
    """

    joint_angles = as_array(joint_angles)
    num_links = int(chain_props["num_links"])
    num_joints = joint_angles.shape[0]
    thruster_relative_pose = as_array(chain_props["thruster_relative_pose"])

    def forward_fn(angles: jnp.ndarray) -> jnp.ndarray:
        return forward_kinematics(angles, chain_props)

    link_pose = forward_fn(joint_angles)
    d_link_pose = jax.jacfwd(forward_fn)(joint_angles)

    def link_jacobian(pose: jnp.ndarray, pose_derivatives: jnp.ndarray) -> jnp.ndarray:
        h_inv = jnp.linalg.inv(pose)
        adjoint = transformation_to_adjoint(h_inv)
        if num_joints:
            derivatives = jnp.moveaxis(pose_derivatives, -1, 0)
            joint_matrix = jax.vmap(
                lambda d_pose: velocity_matrix_to_vector(h_inv @ d_pose)
            )(derivatives).T
        else:
            joint_matrix = jnp.zeros((3, 0))
        return jnp.concatenate([adjoint, joint_matrix], axis=1)

    pose_derivatives = d_link_pose
    J_link_blocks = vmap(link_jacobian)(link_pose, pose_derivatives)
    J_link = J_link_blocks.reshape(num_links * 3, 3 + num_joints)

    if num_joints:
        J_joint = jnp.concatenate(
            [jnp.zeros((num_joints, 3)), jnp.eye(num_joints)], axis=1
        )
    else:
        J_joint = jnp.zeros((0, 3 + num_joints))

    thruster_adjoints = vmap(transformation_to_adjoint)(
        vmap(jnp.linalg.inv)(thruster_relative_pose)
    )
    J_thruster_blocks = jnp.einsum("nij,njk->nik", thruster_adjoints, J_link_blocks)
    J_thruster = J_thruster_blocks.reshape(num_links * 3, 3 + num_joints)

    return J_link, J_joint, J_thruster


@filter_jit
def local_metrics(chain_props: ChainProperties) -> jnp.ndarray:
    """Construct the local metrics vector.

    The vector is defined as:
      D = [d_link_1, d_link_2, ..., d_link_n, d_joint_1, d_joint_2, ..., d_joint_(n-1)]
    where each d_link_i is a 3x1 matrix and each d_joint_i is a 1x1 matrix.

    Args:
        chain_props: Chain physical properties.

    Returns:
        A jnp.ndarray representing the local metrics vector.
    """
    link_drag = as_array(chain_props['link_viscous_drag'])
    joint_drag = as_array(chain_props['joint_viscous_drag'])
    return jnp.concatenate((link_drag.flatten(), joint_drag))


@filter_jit
def control_vector_field(joint_angles: ArrayLike,
                         chain_props: ChainProperties) -> jnp.ndarray:
    """Compute the control vector field for the chain.

    Computes the Jacobians J_link, J_joint, and J_thruster using the
    differential forward kinematics function, and the local metrics D via
    local_metrics. Reshapes J_link to be a (3n)-by-(n+2) matrix and extracts
    the x-component of J_thruster (taking every third row, starting at 0)
    which is then reshaped to be an n-by-(n+2) matrix.
    Retrieves the shape mode mapping matrix S from chain_props.
    Finally, computes:
        drag_pullback = ([J_link; J_joint]^T * D) @ [J_link; J_joint]
        control_map = solve(drag_pullback, (J_thruster^x)^T @ S)
    where D is applied elementwise to the rows of J_combined.T.

    Args:
        joint_angles: Array of joint angles.
        chain_props: dict containing the chain's physical properties.
    
    Returns:
        Control vector field B as a jnp.ndarray with shape (n+2, k),
        where n is the number of links and k is the number of shape modes.
    """
    # Compute the Jacobians.
    joint_angles = as_array(joint_angles)
    J_link, J_joint, J_thruster = differential_forward_kinematics(
        joint_angles, chain_props
    )

    metric_frames = as_array(chain_props["link_metric_frames"])
    metric_adjoints = vmap(transformation_to_adjoint)(
        vmap(jnp.linalg.inv)(metric_frames)
    )
    J_link_blocks = J_link.reshape(metric_frames.shape[0], 3, -1)
    J_link_metric = jnp.einsum("nij,njk->nik", metric_adjoints, J_link_blocks)
    J_link_metric = J_link_metric.reshape(-1, J_link_metric.shape[-1])

    # Extract the x-component from J_thruster.
    J_thruster_x = J_thruster[0::3, :]

    # Retrieve the shape mode mapping matrix S and convert to jnp.array.
    S = as_array(chain_props['shape_mode_mapping'])
    num_links = int(chain_props["num_links"])

    # Compute the thruster map while keeping the control-flow JIT compatible.
    control_mode = str(chain_props.get("control_mode", "force")).lower()
    if control_mode not in {"force", "velocity"}:
        raise ValueError(
            "Unsupported control_mode. Expected 'force' or 'velocity'."
        )

    default_velocity_scale = as_array(
        chain_props.get("thruster_velocity_scale", jnp.ones((num_links,)))
    )
    if default_velocity_scale.shape[0] != num_links:
        raise ValueError(
            "thruster_velocity_scale must have length equal to num_links"
        )

    def _velocity_map(scale: jnp.ndarray) -> jnp.ndarray:
        return scale.reshape(num_links, 1) * S

    thruster_map = lax.cond(
        bool(control_mode == "velocity"),
        _velocity_map,
        lambda _: S,
        operand=default_velocity_scale,
    )

    # Combine the link and joint Jacobians.
    J_combined = jnp.concatenate([J_link_metric, J_joint], axis=0)

    # Compute the local metrics D.
    D = local_metrics(chain_props)

    # Compute the linear map that pulls drag forces back to the configuration space.
    drag_pullback = (J_combined.T * D) @ J_combined

    # Compute the control vector field B.
    control_map = jax.scipy.linalg.solve(
        drag_pullback, jnp.matmul(J_thruster_x.T, thruster_map), assume_a="pos"
    )
    return control_map


@filter_jit
def control_vector_field_derivative(joint_angles: ArrayLike,
                                    chain_props: ChainProperties) -> jnp.ndarray:
    """Compute the derivative of the control vector field with respect to joint angles.

    This function returns dB/dθ, computed via JAX's auto-differentiation.

    Args:
        joint_angles: (n-1,) joint angles.
        chain_props: Chain physical properties.

    Returns:
        The derivative dB/dθ with shape ((n-1 + 3), k, n-1), where n is
        the number of links and k is the number of shape modes.
    """
    joint_angles = as_array(joint_angles)

    B_func = lambda angles: control_vector_field(angles, chain_props)
    return jax.jacfwd(B_func)(joint_angles)


@filter_jit
def augmented_control_vector_field(joint_angles: ArrayLike,
                                   chain_props: ChainProperties) -> jnp.ndarray:
    """Compute the augmented control vector field using vmap.

    Computes the control vector field B and its derivative dB/dθ, then computes,
    for each pair (i, j) with i < j (over the control input columns), a Lie bracket
    term. For each column k of B, let B_g_k = B[:3, k] and B_r_k = B[3:, k].
    The Lie bracket for a pair (i, j) is computed as:
      bracket = [ velocity_to_adjoint(B_g_i) @ B_g_j +
                  (dB_dtheta[:3, j, :] @ B_r_i) -
                  (dB_dtheta[:3, i, :] @ B_r_j) ;
                  (dB_dtheta[3:, j, :] @ B_r_i) -
                  (dB_dtheta[3:, i, :] @ B_r_j) ]
    Finally, the augmented control vector field is given by:
      B_augmented = [B, B_lie],
    where B_lie collects the bracket terms (as columns).

    Args:
        joint_angles: (n-1,) joint angles.
        chain_props: Chain physical properties.

    Returns:
        A jnp.ndarray of shape ((n-1+3), k + (k choose 2)), where n is the number of
        links (i.e. the number of columns of B) and k is the number of shape modes.
    """
    # Compute the control vector field and its derivative.
    joint_angles = as_array(joint_angles)

    B = control_vector_field(joint_angles, chain_props)
    dB_dtheta = control_vector_field_derivative(joint_angles, chain_props)
    num_shape_modes = int(chain_props["num_shape_modes"])

    # Use jnp.triu_indices to get pairs (i, j) with i < j. The number of columns of
    # ``B`` equals the number of shape modes, which is a static property of the
    # chain configuration, ensuring the indices remain compatible with JIT.
    i_idx, j_idx = jnp.triu_indices(num_shape_modes, k=1)
    pairs = jnp.stack([i_idx, j_idx], axis=1)  # Shape: (num_pairs, 2)

    def compute_bracket(pair):
        i, j = pair[0], pair[1]
        B_g_i = B[:3, i]
        B_r_i = B[3:, i]
        B_g_j = B[:3, j]
        B_r_j = B[3:, j]
        top_term = jnp.dot(velocity_to_adjoint(B_g_i), B_g_j)
        body_derivative_j = dB_dtheta[:3, j, :]
        body_derivative_i = dB_dtheta[:3, i, :]
        term1 = jnp.dot(body_derivative_j, B_r_i)
        term2 = jnp.dot(body_derivative_i, B_r_j)
        top = top_term + term1 - term2
        joint_derivative_j = dB_dtheta[3:, j, :]
        joint_derivative_i = dB_dtheta[3:, i, :]
        term3 = jnp.dot(joint_derivative_j, B_r_i)
        term4 = jnp.dot(joint_derivative_i, B_r_j)
        bottom = term3 - term4
        return jnp.concatenate([top, bottom], axis=0)

    # Vectorize the computation over all pairs.
    bracket_vectors = vmap(compute_bracket)(pairs)  # Shape: (num_pairs, n_total)
    B_lie = bracket_vectors.T                       # Now shape: (n_total, num_pairs)
    B_augmented = jnp.concatenate([B, B_lie], axis=1)
    return B_augmented


