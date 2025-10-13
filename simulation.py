"""Numerical simulation utilities for the salp chain system.

The functions in this module provide a concise API around :mod:`diffrax`
integration, expose dependency injection points for solvers, and follow the
Google Python Style Guide throughout the implementation.
"""

from typing import Any, Mapping

import diffrax
import jax
import jax.numpy as jnp
from equinox import filter_jit
from jax.typing import ArrayLike

# Import the predefined utility function.
from chain_system import control_vector_field
from utilities import as_array, rotational_transformation

# Enable 64-bit mode in JAX.
jax.config.update("jax_enable_x64", True)


ChainProperties = Mapping[str, Any]


@filter_jit
def control_thruster(time: ArrayLike,
                     control_profile: ArrayLike,
                     chain_props: ChainProperties) -> jnp.ndarray:
    """Computes the thruster control input for the current time.

    Args:
        time: Current simulation time.
        control_profile: Thruster profile matrix.
        chain_props: Chain properties describing the control frequency.

    Returns:
        Control vector generated from the sinusoidal thruster basis.
    """

    frequency = float(chain_props["control_frequency"])
    control_input = jnp.array([
        1.0,
        jnp.cos(2.0 * jnp.pi * frequency * time),
        jnp.sin(2.0 * jnp.pi * frequency * time),
    ])
    return as_array(control_profile).T @ control_input


@filter_jit
def ode_fn(time: ArrayLike, state: ArrayLike,
           args: tuple[jnp.ndarray, ChainProperties]) -> jnp.ndarray:
    """Evaluates the continuous-time dynamics of the chain system.

    Args:
        time: Current integration time.
        state: System state vector ``[x, y, theta, joints...]``.
        args: Tuple ``(control_profile, chain_props)``.

    Returns:
        Time derivative of ``state``.
    """

    control_profile, chain_props = args
    num_joints = int(chain_props["num_joints"])
    num_config = num_joints + 3

    state = as_array(state)
    expected_length = 3 * num_config
    if state.shape[0] != expected_length:
        raise ValueError(
            "State vector length must be exactly three times the configuration "
            "dimension."
        )

    actual_config = state[:num_config]

    orientation = actual_config[2]
    joint_angles = actual_config[3:]
    control_vector_field_matrix = control_vector_field(joint_angles, chain_props)
    control_signal = control_thruster(time, control_profile, chain_props)
    body_and_joint_velocity = control_vector_field_matrix @ control_signal
    rotation_matrix = rotational_transformation(orientation)
    rotated_velocity = rotation_matrix @ body_and_joint_velocity[:3]
    joint_velocity = body_and_joint_velocity[3:]
    actual_derivative = jnp.concatenate([rotated_velocity, joint_velocity])

    desired_config = state[num_config: 2 * num_config]
    desired_velocity = as_array(chain_props["desired_velocity"])
    desired_orientation = desired_config[2]
    desired_rotation = rotational_transformation(desired_orientation)
    desired_body_velocity = desired_rotation @ desired_velocity[:3]
    desired_joint_velocity = desired_velocity[3:]
    desired_derivative = jnp.concatenate(
        [desired_body_velocity, desired_joint_velocity]
    )

    position_error = actual_config[:2] - desired_config[:2]
    desired_rotation_linear = desired_rotation[:2, :2]
    position_error_desired = desired_rotation_linear.T @ position_error
    orientation_error = actual_config[2] - desired_config[2]
    joint_error = joint_angles - desired_config[3:]
    configuration_error = jnp.concatenate(
        [position_error_desired, jnp.array([orientation_error]), joint_error]
    )

    return jnp.concatenate([actual_derivative, desired_derivative, configuration_error])


def simulate(initial_state: jnp.ndarray,
             control_profile: jnp.ndarray,
             simulation_cycle: int,
             chain_props: ChainProperties,
             samples_per_period: int = 30,
             solver: diffrax.AbstractSolver | None = None,
             stepsize_controller: diffrax.AbstractStepSizeController | None = None,
             saveat: diffrax.SaveAt | None = None) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Simulates the chain dynamics for ``simulation_cycle`` periods.

    Args:
        initial_state: Initial configuration ``[x, y, theta, joints...]``.
        control_profile: Initial thruster profile.
        simulation_cycle: Number of control periods to simulate.
        chain_props: Chain physical and control properties.
        samples_per_period: Dense samples captured per control period.
        solver: Optional diffrax solver. Defaults to ``diffrax.Tsit5``.
        stepsize_controller: Optional step size controller. Defaults to a PID
            controller with tight tolerances.
        saveat: Optional diffrax ``SaveAt`` configuration. Defaults to dense
            sampling across each period.

    Returns:
        Tuple ``(time, state, control)`` representing the sampled trajectory.
    """

    if simulation_cycle < 0:
        raise ValueError("simulation_cycle must be non-negative.")

    solver = solver or diffrax.Tsit5()
    stepsize_controller = stepsize_controller or diffrax.PIDController(
        rtol=1e-7, atol=1e-9
    )
    saveat = saveat or diffrax.SaveAt(dense=True)
    period = 1.0 / float(chain_props["control_frequency"])
    samples_per_period = max(2, samples_per_period)

    num_joints = int(chain_props["num_joints"])
    num_config = num_joints + 3
    actual_config = as_array(initial_state)
    if actual_config.shape[0] != num_config:
        raise ValueError("initial_state must have length equal to the configuration dimension.")
    desired_config = actual_config
    integral_error = jnp.zeros(num_config)
    augmented_initial = jnp.concatenate([
        actual_config,
        desired_config,
        integral_error,
    ])

    time_segments: list[jnp.ndarray] = [jnp.array([0.0])]
    state_segments: list[jnp.ndarray] = [actual_config.reshape(1, -1)]
    control_segments: list[jnp.ndarray] = [
        control_thruster(0.0, control_profile, chain_props).reshape(1, -1)
    ]

    if simulation_cycle == 0:
        return (jnp.concatenate(time_segments),
                jnp.concatenate(state_segments),
                jnp.concatenate(control_segments))

    term = diffrax.ODETerm(ode_fn)
    control_profile_feedback = as_array(control_profile)
    feedback_matrix = chain_props.get("feedback")
    if feedback_matrix is not None:
        feedback_matrix = as_array(feedback_matrix)
        if feedback_matrix.shape[1] != num_config:
            raise ValueError("Feedback gain has incompatible dimensions.")
    full_state_initial = augmented_initial
    for cycle in range(simulation_cycle):
        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=0.0,
            t1=period,
            dt0=None,
            y0=full_state_initial,
            args=(control_profile_feedback, chain_props),
            stepsize_controller=stepsize_controller,
            saveat=saveat,
        )

        evaluation_times = jnp.linspace(0.0, period, samples_per_period)
        evaluation_states = jax.vmap(solution.evaluate)(evaluation_times)
        time_segments.append(cycle * period + evaluation_times[1:])
        state_segments.append(
            evaluation_states[1:, :num_config]
        )
        control_samples = jax.vmap(
            control_thruster, in_axes=(0, None, None)
        )(evaluation_times[1:], control_profile_feedback, chain_props)
        control_segments.append(control_samples)

        final_state = evaluation_states[-1]
        configuration_error = final_state[2 * num_config:] / period
        if feedback_matrix is not None:
            adjustment = feedback_matrix @ configuration_error
            control_profile_feedback = as_array(control_profile) - adjustment.reshape(control_profile.shape)
        else:
            control_profile_feedback = as_array(control_profile)
        full_state_initial = jnp.concatenate(
            [final_state[: 2 * num_config], jnp.zeros(num_config)]
        )

    return (
        jnp.concatenate(time_segments),
        jnp.concatenate(state_segments),
        jnp.concatenate(control_segments),
    )


