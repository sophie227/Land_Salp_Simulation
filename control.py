"""Control profile design utilities for the salp chain system."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
from equinox import filter_jit
import mosek.fusion as msk
from scipy.linalg import block_diag, solve_discrete_are
from scipy.optimize import minimize
from scipy.signal import cont2discrete

from chain_system import (
    augmented_control_vector_field,
    differential_forward_kinematics,
    local_metrics,
)
from utilities import (
    as_array,
    rotational_transformation,
    transformation_to_adjoint,
    velocity_vector_to_matrix,
)

jax.config.update("jax_enable_x64", True)

ChainProperties = Mapping[str, Any]
@filter_jit
def approximate_velocity(
    control_profile: jnp.ndarray,
    control_vector_field: jnp.ndarray,
    chain_props: ChainProperties,
) -> jnp.ndarray:
    """Computes the averaged system velocity for a control profile.

    Args:
        control_profile: Oscillatory control profile with shape ``(3, k)``.
        control_vector_field: Augmented control vector field ``B``.
        chain_props: Chain configuration metadata.

    Returns:
        Approximate system velocity ``B u`` expressed in the body frame.
    """

    control_frequency = float(chain_props["control_frequency"])
    num_shape_modes = int(chain_props["num_shape_modes"])
    i_indices, j_indices = jnp.triu_indices(num_shape_modes, k=1)
    lie_bracket = (
        control_profile[0, j_indices] * control_profile[2, i_indices]
        - control_profile[0, i_indices] * control_profile[2, j_indices]
        - 0.5 * control_profile[2, i_indices] * control_profile[1, j_indices]
        + 0.5 * control_profile[2, j_indices] * control_profile[1, i_indices]
    )
    augmented_control = jnp.concatenate(
        [control_profile[0, :], lie_bracket / (2 * jnp.pi * control_frequency)]
    )
    return control_vector_field @ augmented_control


def quadratic_problem_components(chain_props: ChainProperties) -> dict[str, Any]:
    """Constructs quadratic problem helpers for the gait optimization."""

    joint_angles = as_array(chain_props["nominal_joint_angles"])
    desired_velocity = as_array(chain_props["desired_velocity"])
    control_weight = as_array(chain_props["control_weight"])
    shape_mode_mapping = as_array(chain_props["shape_mode_mapping"])
    num_shape_modes = int(chain_props["num_shape_modes"])

    control_vector_field = augmented_control_vector_field(joint_angles, chain_props)

    def objective_flat(control_flat: jnp.ndarray) -> jnp.floating:
        control_profile = jnp.reshape(control_flat, (3, num_shape_modes))
        mapped_constant = shape_mode_mapping @ control_profile[0]
        mapped_cosine = shape_mode_mapping @ control_profile[1]
        mapped_sine = shape_mode_mapping @ control_profile[2]
        return 0.5 * (
            mapped_constant.T @ control_weight @ mapped_constant
            + 0.5 * mapped_cosine.T @ control_weight @ mapped_cosine
            + 0.5 * mapped_sine.T @ control_weight @ mapped_sine
        )

    def constraint_flat(control_flat: jnp.ndarray) -> jnp.ndarray:
        control_profile = jnp.reshape(control_flat, (3, num_shape_modes))
        return (
            approximate_velocity(control_profile, control_vector_field, chain_props)
            - desired_velocity
        )

    objective_grad = filter_jit(jax.grad(objective_flat))
    objective_hess = filter_jit(jax.hessian(objective_flat))
    constraint_jac = filter_jit(jax.jacrev(constraint_flat))

    @filter_jit
    def constraint_hessian(
        control_flat: jnp.ndarray, multipliers: jnp.ndarray
    ) -> jnp.ndarray:
        num_constraints = constraint_flat(control_flat).shape[0]
        hessians = jax.vmap(
            lambda index: jax.hessian(lambda z: constraint_flat(z)[index])(control_flat)
        )(jnp.arange(num_constraints))
        return jnp.tensordot(multipliers, hessians, axes=1)

    zero_control = jnp.zeros((3 * num_shape_modes,))
    objective_hessian_zero = objective_hess(zero_control)
    objective_gradient_zero = objective_grad(zero_control)
    objective_value_zero = float(objective_flat(zero_control))
    objective_hessian_sym = 0.5 * (
        objective_hessian_zero + objective_hessian_zero.T
    )
    objective_factors = (
        0.5 * objective_hessian_sym,
        0.5 * objective_gradient_zero,
        objective_value_zero,
    )

    constraint_value_zero = constraint_flat(zero_control)
    constraint_jac_zero = constraint_jac(zero_control)
    constraint_hessians_zero = jax.vmap(
        lambda index: jax.hessian(lambda z: constraint_flat(z)[index])(zero_control)
    )(jnp.arange(constraint_value_zero.shape[0]))
    constraint_factors: list[tuple[jnp.ndarray, jnp.ndarray, float]] = []
    for index in range(constraint_value_zero.shape[0]):
        hessian_sym = 0.5 * (
            constraint_hessians_zero[index] + constraint_hessians_zero[index].T
        )
        constraint_factors.append(
            (
                0.5 * hessian_sym,
                0.5 * constraint_jac_zero[index],
                float(constraint_value_zero[index]),
            )
        )

    return {
        "objective": objective_flat,
        "objective_grad": objective_grad,
        "objective_hess": objective_hess,
        "constraint": constraint_flat,
        "constraint_jac": constraint_jac,
        "constraint_hess": constraint_hessian,
        "objective_factors": objective_factors,
        "constraint_factors": constraint_factors,
    }


def _solve_sdp_relaxation(
    objective_factors: tuple[jnp.ndarray, jnp.ndarray, float],
    constraint_factors: list[tuple[jnp.ndarray, jnp.ndarray, float]],
) -> np.ndarray:
    """Solve the SDP relaxation of the quadratic problem."""

    a_matrix, b_vector, c_scalar = objective_factors
    num_variables = a_matrix.shape[0]
    dim = num_variables + 1
    dense_a = msk.Matrix.dense(np.asarray(a_matrix, dtype=float))
    dense_b = msk.Matrix.dense(
        np.asarray(2.0 * b_vector, dtype=float).reshape(num_variables, 1)
    )

    with msk.Model("gait_sdp") as model:
        y_var = model.variable("Y", msk.Domain.inPSDCone(dim))
        x_var = y_var.slice([0, dim - 1], [num_variables, dim])
        model.constraint(
            "homogenizing", y_var.index(dim - 1, dim - 1), msk.Domain.equalsTo(1.0)
        )
        objective_expr = msk.Expr.add(
            msk.Expr.dot(dense_a, y_var.slice([0, 0], [num_variables, num_variables])),
            msk.Expr.dot(dense_b, x_var),
        )
        if c_scalar:
            objective_expr = msk.Expr.add(objective_expr, float(c_scalar))
        model.objective(msk.ObjectiveSense.Minimize, objective_expr)

        for index, (a_i, b_i, c_i) in enumerate(constraint_factors):
            dense_ai = msk.Matrix.dense(np.asarray(a_i, dtype=float))
            dense_bi = msk.Matrix.dense(
                np.asarray(2.0 * b_i, dtype=float).reshape(num_variables, 1)
            )
            constraint_expr = msk.Expr.add(
                msk.Expr.dot(
                    dense_ai, y_var.slice([0, 0], [num_variables, num_variables])
                ),
                msk.Expr.dot(dense_bi, x_var),
            )
            if c_i:
                constraint_expr = msk.Expr.add(constraint_expr, float(c_i))
            model.constraint(
                f"constraint_{index}", constraint_expr, msk.Domain.equalsTo(0.0)
            )

        model.solve()
        return np.asarray(x_var.level(), dtype=float).reshape(num_variables)


def gait_optimization(chain_props: ChainProperties) -> tuple[jnp.ndarray, float]:
    """Computes the optimal open-loop control profile."""

    nominal_joint_angles = as_array(chain_props["nominal_joint_angles"])
    num_shape_modes = int(chain_props["num_shape_modes"])

    components = quadratic_problem_components(chain_props)
    objective_flat = components["objective"]
    objective_grad = components["objective_grad"]
    objective_hess = components["objective_hess"]
    constraint_flat = components["constraint"]
    constraint_jac = components["constraint_jac"]
    constraint_hessian = components["constraint_hess"]
    objective_factors = components["objective_factors"]
    constraint_factors = components["constraint_factors"]

    try:
        initial_guess = _solve_sdp_relaxation(objective_factors, constraint_factors)
    except Exception:  # pragma: no cover - fallback when SDP fails
        initial_guess = np.zeros((3, num_shape_modes), dtype=float).ravel()

    constraints = {
        "type": "eq",
        "fun": lambda x: np.asarray(constraint_flat(x)),
        "jac": lambda x: np.asarray(constraint_jac(x)),
        "hess": lambda x, v: np.asarray(constraint_hessian(x, v)),
    }

    result = minimize(
        fun=lambda x: float(objective_flat(x)),
        x0=np.asarray(initial_guess, dtype=float),
        jac=lambda x: np.asarray(objective_grad(x)),
        hess=lambda x: np.asarray(objective_hess(x)),
        constraints=[constraints],
        method="trust-constr",
        options={"verbose": 0, "maxiter": 200},
    )

    control_profile = as_array(result.x).reshape(3, num_shape_modes)
    return control_profile, float(result.fun)

def feedback_control(
    control_profile: jnp.ndarray,
    nominal_shape: jnp.ndarray,
    chain_props: ChainProperties,
) -> jnp.ndarray:
    """Designs an LQR feedback gain for the averaged dynamics.

    Args:
        control_profile: Optimized control profile with shape ``(3, k)``.
        nominal_shape: Nominal joint configuration used for linearization.
        chain_props: Chain properties describing the physical system.

    Returns:
        Discrete-time feedback gain matrix defined over the full configuration
        state ``[x, y, \theta, q]``.
    """

    control_frequency = float(chain_props["control_frequency"])
    state_weight = float(chain_props["state_weight"])
    control_weight = as_array(chain_props["control_weight"])
    shape_mode_mapping = as_array(chain_props["shape_mode_mapping"])
    num_shape_modes = int(chain_props["num_shape_modes"])
    metric_frames = as_array(chain_props["link_metric_frames"])
    joint_state = as_array(nominal_shape)

    J_link, J_joint, _ = differential_forward_kinematics(joint_state, chain_props)
    J_link_blocks = J_link.reshape(metric_frames.shape[0], 3, -1)
    metric_adjoints = jax.vmap(transformation_to_adjoint)(metric_frames)
    J_link_metric = jnp.einsum("nij,njk->nik", metric_adjoints, J_link_blocks)
    J_link_metric = J_link_metric.reshape(-1, J_link_metric.shape[-1])
    J_combined = jnp.concatenate([J_link_metric, J_joint], axis=0)
    drag_weights = local_metrics(chain_props)
    drag_pullback = (J_combined.T * drag_weights) @ J_combined
    drag_pullback = 0.5 * (drag_pullback + drag_pullback.T)
    q_matrix = np.linalg.inv(np.asarray(drag_pullback))
    q_matrix = 0.5 * (q_matrix + q_matrix.T)

    def averaged_dynamics(state: jnp.ndarray, flattened_control: jnp.ndarray) -> jnp.ndarray:
        joint_state = state[3:]
        velocity = approximate_velocity(
            jnp.reshape(flattened_control, (3, num_shape_modes)),
            augmented_control_vector_field(joint_state, chain_props),
            chain_props,
        )
        xi_avg_r = velocity * (1.0 / control_frequency)
        transform = jsp_linalg.expm(velocity_vector_to_matrix(xi_avg_r[:3]))
        xy_body = transform[:2, 2]
        xy = rotational_transformation(state[2])[:2, :2] @ xy_body
        return state + jnp.hstack((xy, xi_avg_r[2], xi_avg_r[3:]))

    nominal_state = jnp.concatenate((jnp.zeros(3), jnp.asarray(nominal_shape)))
    ad_matrix, bd_matrix = jax.jacrev(averaged_dynamics, (0, 1))(nominal_state, control_profile.ravel())
    r_matrix = block_diag(
        shape_mode_mapping.T @ control_weight @ shape_mode_mapping,
        shape_mode_mapping.T @ (control_weight / 2.0) @ shape_mode_mapping,
        shape_mode_mapping.T @ (control_weight / 2.0) @ shape_mode_mapping,
    )
    joint_diagonal = np.diag(q_matrix)[3:]
    control_weight_array = np.asarray(control_weight, dtype=float)
    control_penalty = (
        float(np.max(control_weight_array)) if control_weight_array.size else 0.0
    )
    if joint_diagonal.size and control_penalty > 0:
        joint_mean = float(np.mean(joint_diagonal))
        if joint_mean > 0:
            scaling = state_weight * control_penalty / joint_mean
            q_matrix *= scaling
            q_matrix = 0.5 * (q_matrix + q_matrix.T)
    riccati_solution = solve_discrete_are(ad_matrix, bd_matrix, q_matrix, r_matrix)
    if riccati_solution.shape != ad_matrix.shape:
        raise ValueError("Discrete Riccati solution has unexpected shape.")
    gain = np.linalg.solve(
        r_matrix + bd_matrix.T @ riccati_solution @ bd_matrix,
        bd_matrix.T @ riccati_solution @ ad_matrix,
    )
    return jnp.asarray(gain)


def control_optimization(chain_props: ChainProperties) -> dict[str, Any]:
    """Optimizes the open-loop control and synthesizes feedback."""

    control_profile, cost = gait_optimization(chain_props)
    nominal_shape = as_array(chain_props["nominal_joint_angles"])
    feedback_gain = feedback_control(control_profile, nominal_shape, chain_props)

    updated = deepcopy(dict(chain_props))
    updated["control_profile"] = np.asarray(control_profile).tolist()
    updated["initial_shape"] = np.asarray(nominal_shape).tolist()
    updated["feedback"] = np.asarray(feedback_gain).tolist()
    updated["cost"] = float(cost)
    return updated
