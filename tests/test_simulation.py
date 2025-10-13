"""Tests for :mod:`simulation` using the single-chain configuration factory."""

from __future__ import annotations

import unittest

import jax.numpy as jnp
import numpy as np

import diffrax

from simulation import control_thruster, ode_fn, simulate
from simulate_single_chain import create_chain_properties
from utilities import rotational_transformation


class SimulationTest(unittest.TestCase):
    """Unit tests validating the simulation API for various chain sizes."""

    def setUp(self) -> None:
        """Creates representative chain configurations for multiple link counts."""

        self.link_counts = (3, 4)
        self.chain_props = {count: create_chain_properties(count) for count in self.link_counts}

    def test_control_thruster_basis_vectors(self) -> None:
        """Control evaluation matches the sinusoidal basis for every chain."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                control_profile = np.vstack([
                    0.1 * np.ones(props["num_shape_modes"]),
                    np.cos(np.linspace(0.0, np.pi, props["num_shape_modes"])),
                    np.sin(np.linspace(0.0, np.pi, props["num_shape_modes"])),
                ])
                control_zero = control_thruster(0.0, control_profile, props)
                basis_zero = jnp.array([1.0, 1.0, 0.0])
                self.assertTrue(jnp.allclose(control_zero, control_profile.T @ basis_zero))

                control_quarter = control_thruster(0.25, control_profile, props)
                basis_quarter = jnp.array([1.0, 0.0, 1.0])
                self.assertTrue(jnp.allclose(control_quarter, control_profile.T @ basis_quarter))

    def test_ode_fn_output_dimensions(self) -> None:
        """Time derivative length equals the augmented simulation state length."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_joints = props["num_joints"]
                actual_state = jnp.zeros(3 + num_joints)
                desired_state = actual_state
                integral_error = jnp.zeros(3 + num_joints)
                augmented_state = jnp.concatenate([
                    actual_state,
                    desired_state,
                    integral_error,
                ])
                control_profile = np.eye(props["num_shape_modes"])[:3]
                derivative = ode_fn(0.0, augmented_state, (control_profile, props))
                self.assertEqual(derivative.size, augmented_state.size)

    def test_ode_fn_rejects_incomplete_state(self) -> None:
        """Short state vectors trigger an informative error."""

        props = self.chain_props[self.link_counts[0]]
        num_config = props["num_joints"] + 3
        incomplete_state = jnp.zeros(num_config)
        control_profile = np.zeros((3, props["num_shape_modes"]))
        with self.assertRaises(ValueError):
            ode_fn(0.0, incomplete_state, (control_profile, props))

    def test_ode_fn_integrates_configuration_error(self) -> None:
        """Integral error matches the desired-frame configuration discrepancy."""

        props = dict(self.chain_props[self.link_counts[0]])
        num_joints = props["num_joints"]
        num_config = num_joints + 3
        props["desired_velocity"] = np.zeros(num_config)

        actual_config = jnp.array([1.2, -0.4, 0.75, 0.3, -0.1])
        desired_config = jnp.array([0.2, 0.1, 0.25, 0.1, 0.0])
        integral_state = jnp.zeros(num_config)
        full_state = jnp.concatenate([actual_config, desired_config, integral_state])
        control_profile = np.zeros((3, props["num_shape_modes"]))

        derivative = ode_fn(0.0, full_state, (control_profile, props))

        self.assertTrue(jnp.allclose(derivative[:num_config], 0.0))
        self.assertTrue(
            jnp.allclose(derivative[num_config: 2 * num_config], 0.0)
        )

        desired_rotation = rotational_transformation(desired_config[2])
        position_error = actual_config[:2] - desired_config[:2]
        expected_position_error = desired_rotation[:2, :2].T @ position_error
        expected_orientation_error = actual_config[2] - desired_config[2]
        expected_joint_error = actual_config[3:] - desired_config[3:]
        expected_error = jnp.concatenate([
            expected_position_error,
            jnp.array([expected_orientation_error]),
            expected_joint_error,
        ])
        self.assertTrue(
            jnp.allclose(derivative[2 * num_config :], expected_error, atol=1e-9)
        )

    def test_simulate_zero_cycles(self) -> None:
        """Zero cycles return the initial snapshot for all chain sizes."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                initial_state = jnp.zeros(3 + props["num_joints"])
                control_profile = np.zeros((3, props["num_shape_modes"]))
                time, state, control = simulate(
                    initial_state,
                    control_profile,
                    simulation_cycle=0,
                    chain_props=props,
                )
                self.assertEqual(time.shape, (1,))
                self.assertEqual(state.shape, (1, initial_state.size))
                self.assertEqual(control.shape[0], 1)

    def test_simulate_negative_cycles(self) -> None:
        """Negative cycle counts raise a :class:`ValueError`."""

        props = self.chain_props[self.link_counts[0]]
        initial_state = jnp.zeros(3 + props["num_joints"])
        with self.assertRaises(ValueError):
            simulate(
                initial_state,
                np.zeros((3, props["num_shape_modes"])),
                simulation_cycle=-1,
                chain_props=props,
            )

    def test_simulate_one_cycle_shapes(self) -> None:
        """Shapes of outputs over one cycle are consistent across chains."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                initial_state = jnp.zeros(3 + props["num_joints"])
                control_profile = np.vstack([
                    np.ones(props["num_shape_modes"]),
                    np.zeros(props["num_shape_modes"]),
                    np.zeros(props["num_shape_modes"]),
                ])
                time, state, control = simulate(
                    initial_state,
                    control_profile,
                    simulation_cycle=1,
                    chain_props=props,
                    samples_per_period=5,
                    solver=diffrax.Tsit5(),
                )
                self.assertTrue(jnp.all(time[1:] > time[:-1]))
                self.assertEqual(state.shape[1], initial_state.size)
                self.assertEqual(control.shape[1], control_profile.shape[1])


if __name__ == "__main__":
    unittest.main()
