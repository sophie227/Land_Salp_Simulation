"""Tests for :mod:`control` using the single-chain configuration factory."""

from __future__ import annotations

import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np
import scipy.linalg

from chain_system import augmented_control_vector_field, control_vector_field
from control import (
    approximate_velocity,
    control_optimization,
    feedback_control,
    gait_optimization,
    quadratic_problem_components,
)
from simulation import simulate
from simulate_single_chain import create_chain_properties
from utilities import rotational_transformation, velocity_matrix_to_vector


class ControlUtilitiesTest(unittest.TestCase):
    """Validates the control helper functions across multiple chains."""

    def setUp(self) -> None:
        """Constructs representative chains with three and four links."""

        self.link_counts = (3, 4)
        self.chain_props = {count: create_chain_properties(count) for count in self.link_counts}

    def test_approximate_velocity_zero_profile(self) -> None:
        """Case: a zero profile yields zero body velocity for all chains."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_joints = props["num_joints"]
                control_profile = jnp.zeros((3, props["num_shape_modes"]))
                augmented = augmented_control_vector_field(jnp.zeros(num_joints), props)
                result = approximate_velocity(control_profile, augmented, props)
                self.assertTrue(jnp.allclose(result, 0.0))

    def test_approximate_velocity_constant_control(self) -> None:
        """Case: constant control without oscillations produces steady velocity."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_modes = props["num_shape_modes"]
                control_profile = jnp.zeros((3, num_modes)).at[0].set(0.2)
                augmented = augmented_control_vector_field(
                    jnp.zeros(props["num_joints"]), props
                )
                velocity = approximate_velocity(control_profile, augmented, props)
                self.assertTrue(jnp.all(jnp.isfinite(velocity)))
                self.assertLess(float(velocity[0]), 0.0)

    def test_feedback_control_matrix_shape(self) -> None:
        """Case: feedback gain has rows matching the augmented control size."""

        num_links = self.link_counts[0]
        props = self.chain_props[num_links]
        num_modes = props["num_shape_modes"]
        num_joints = props["num_joints"]
        control_profile = jnp.zeros((3, num_modes))
        dummy_a = np.eye(3 + num_joints)
        dummy_b = np.ones((3 + num_joints, 3 * num_modes))
        with mock.patch("control.cont2discrete", return_value=(dummy_a, dummy_b, None, None, None)), \
             mock.patch("control.solve_discrete_are", return_value=np.eye(3 + num_joints)):
            gain = feedback_control(control_profile, jnp.zeros(num_joints), props)
        self.assertEqual(gain.shape, (3 * num_modes, num_joints + 3))

    def test_control_optimization_updates_keys(self) -> None:
        """Case: optimization populates derived keys when helpers are stubbed."""

        num_links = self.link_counts[0]
        props = self.chain_props[num_links]
        num_modes = props["num_shape_modes"]
        num_joints = props["num_joints"]
        with mock.patch(
            "control.gait_optimization", return_value=(jnp.zeros((3, num_modes)), 0.0)
        ), mock.patch(
            "control.feedback_control",
            return_value=jnp.zeros((3 * num_modes, num_joints + 3)),
        ):
            updated = control_optimization(props)
        self.assertIn("control_profile", updated)
        self.assertIn("initial_shape", updated)
        self.assertIn("feedback", updated)
        self.assertIn("cost", updated)
        self.assertEqual(
            np.asarray(updated["feedback"]).shape,
            (3 * num_modes, num_joints + 3),
        )

    def test_gait_optimization_matches_desired_velocity(self) -> None:
        """Gait optimization produces the desired averaged velocity."""

        num_links = self.link_counts[0]
        props = self.chain_props[num_links]
        profile, _ = gait_optimization(props)
        augmented = augmented_control_vector_field(props["nominal_joint_angles"], props)
        velocity = approximate_velocity(profile, augmented, props)
        self.assertTrue(
            np.allclose(
                np.asarray(velocity),
                np.asarray(props["desired_velocity"]),
                atol=1e-3,
            )
        )

    def test_quadratic_factors_constant(self) -> None:
        """Quadratic factors remain constant for different evaluation points."""

        props = self.chain_props[self.link_counts[0]]
        components = quadratic_problem_components(props)
        num_modes = props["num_shape_modes"]
        zero = jnp.zeros(3 * num_modes)
        perturbed = jnp.linspace(-0.1, 0.1, 3 * num_modes)

        objective_a, objective_b, _ = components["objective_factors"]
        hessian_zero = components["objective_hess"](zero)
        hessian_perturbed = components["objective_hess"](perturbed)
        self.assertTrue(np.allclose(hessian_zero, 2 * objective_a))
        self.assertTrue(np.allclose(hessian_perturbed, 2 * objective_a))

        grad_zero = components["objective_grad"](zero)
        grad_perturbed = components["objective_grad"](perturbed)
        residual_zero = grad_zero - 2 * objective_a @ zero
        residual_perturbed = grad_perturbed - 2 * objective_a @ perturbed
        self.assertTrue(np.allclose(residual_zero, 2 * objective_b))
        self.assertTrue(np.allclose(residual_perturbed, 2 * objective_b))

    def test_approximate_velocity_matches_simulation(self) -> None:
        """Average simulated velocity matches the quasi-static approximation."""

        num_links = self.link_counts[0]
        props = self.chain_props[num_links]
        num_joints = props["num_joints"]
        augmented = augmented_control_vector_field(jnp.zeros(num_joints), props)
        control_profile = jnp.vstack(
            [
                0.1 * jnp.ones(props["num_shape_modes"]),
                jnp.zeros(props["num_shape_modes"]),
                jnp.zeros(props["num_shape_modes"]),
            ]
        )
        approx_velocity = approximate_velocity(control_profile, augmented, props)

        initial_state = jnp.zeros(3 + num_joints)
        time, state, control_signal = simulate(
            initial_state,
            np.asarray(control_profile),
            simulation_cycle=1,
            chain_props=props,
            samples_per_period=10,
        )

        # Compute average body-frame velocity from the start and end poses.
        def state_to_transform(configuration: jnp.ndarray) -> jnp.ndarray:
            transform = rotational_transformation(configuration[2])
            return transform.at[:2, 2].set(configuration[:2])

        initial_transform = state_to_transform(state[0, :3])
        final_transform = state_to_transform(state[-1, :3])
        delta_transform = jnp.linalg.inv(initial_transform) @ final_transform
        log_delta = scipy.linalg.logm(np.asarray(delta_transform))
        avg_body_velocity = velocity_matrix_to_vector(jnp.real(jnp.asarray(log_delta)))
        duration = float(time[-1] - time[0])
        simulated_average = avg_body_velocity / duration

        self.assertTrue(
            jnp.allclose(simulated_average, approx_velocity[:3], atol=1e-2)
        )


if __name__ == "__main__":
    unittest.main()
