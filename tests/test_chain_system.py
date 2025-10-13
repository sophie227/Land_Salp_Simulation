"""Tests for :mod:`chain_system` following the Google Python Style Guide."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from chain_system import (
    augmented_control_vector_field,
    control_vector_field,
    control_vector_field_derivative,
    differential_forward_kinematics,
    forward_kinematics,
    local_metrics,
)
from simulate_single_chain import create_chain_properties
from utilities import (
    as_array,
    linear_transformation,
    rotational_transformation,
    transformation_to_adjoint,
    velocity_matrix_to_vector,
)


class ChainSystemTest(unittest.TestCase):
    """Validates kinematic and control primitives across different chains."""

    def setUp(self) -> None:
        """Generates representative chain configurations for testing."""

        self.link_counts = (3, 4)
        self.chain_props = {count: create_chain_properties(count) for count in self.link_counts}

    def test_forward_kinematics_matches_manual_construction(self) -> None:
        """Manual kinematics computation matches :func:`forward_kinematics`."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_joints = num_links - 1
                joint_angles = jnp.linspace(-0.2, 0.2, num_joints)
                poses = forward_kinematics(joint_angles, props)

                manual_pose = jnp.zeros_like(poses)
                manual_pose = manual_pose.at[0].set(jnp.eye(3))
                link_lengths = as_array(props["link_lengths"])
                for index in range(num_links - 1):
                    translation_current = linear_transformation(
                        jnp.array([link_lengths[index] / 2.0, 0.0])
                    )
                    translation_next = linear_transformation(
                        jnp.array([link_lengths[index + 1] / 2.0, 0.0])
                    )
                    rotation = rotational_transformation(joint_angles[index])
                    joint_pose = manual_pose[index] @ translation_current @ rotation
                    manual_pose = manual_pose.at[index + 1].set(joint_pose @ translation_next)

                translations = manual_pose[:, :2, 2]
                geometric_center = jnp.mean(translations, axis=0)
                accumulated = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(joint_angles)])
                mean_angle = jnp.mean(accumulated)
                rotation_mean = rotational_transformation(mean_angle)
                T = jnp.block(
                    [
                        [rotation_mean[:2, :2], geometric_center.reshape(2, 1)],
                        [jnp.zeros((1, 2)), jnp.array([[1.0]])],
                    ]
                )
                manual_pose = jax.vmap(lambda h: jnp.linalg.inv(T) @ h)(manual_pose)

                self.assertTrue(jnp.allclose(manual_pose, poses, atol=1e-9))

    def test_differential_forward_kinematics_matches_finite_difference(self) -> None:
        """Jacobian columns agree with finite-difference approximations."""

        rng = np.random.default_rng(17)
        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_joints = num_links - 1
                if num_joints == 0:
                    continue
                joint_angles = jnp.asarray(rng.standard_normal(num_joints) * 0.1)
                J_link, J_joint, _ = differential_forward_kinematics(joint_angles, props)

                poses = forward_kinematics(joint_angles, props)
                h_inv = jax.vmap(jnp.linalg.inv)(poses)

                # System velocity columns are adjoint matrices.
                adjoint_expected = jax.vmap(transformation_to_adjoint)(h_inv)
                adjoint_actual = J_link[:, :3].reshape(num_links, 3, 3)
                self.assertTrue(jnp.allclose(adjoint_actual, adjoint_expected, atol=1e-9))

                # Jacobian applied to configuration velocity matches finite differences.
                joint_velocity = jnp.asarray(rng.standard_normal(num_joints))
                config_velocity = jnp.concatenate([jnp.zeros(3), joint_velocity])
                predicted_velocity = (J_link @ config_velocity).reshape(num_links, 3)

                epsilon = 1e-6
                perturbed_angles = joint_angles + epsilon * joint_velocity
                poses_perturbed = forward_kinematics(perturbed_angles, props)
                delta = jnp.matmul(h_inv, poses_perturbed)
                xi_hat = (delta - jnp.eye(3)) / epsilon
                finite_difference = jax.vmap(velocity_matrix_to_vector)(xi_hat)

                self.assertTrue(jnp.allclose(predicted_velocity, finite_difference, atol=1e-5))

                recovered_joint_velocity = J_joint @ jnp.concatenate(
                    [jnp.zeros(3), joint_velocity]
                )
                self.assertTrue(jnp.allclose(recovered_joint_velocity, joint_velocity))

    def test_control_vector_field_force_balance(self) -> None:
        """Control map solves the drag balance equation for multiple chains."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_joints = num_links - 1
                joint_angles = jnp.zeros(num_joints)
                J_link, J_joint, J_thruster = differential_forward_kinematics(joint_angles, props)
                metric_frames = as_array(props["link_metric_frames"])
                metric_adjoints = jax.vmap(transformation_to_adjoint)(metric_frames)
                J_link_metric = jnp.einsum(
                    "nij,njk->nik",
                    metric_adjoints,
                    J_link.reshape(num_links, 3, 3 + num_joints),
                ).reshape(num_links * 3, 3 + num_joints)

                J_combined = jnp.concatenate([J_link_metric, J_joint], axis=0)
                D = local_metrics(props)
                drag_pullback = (J_combined.T * D) @ J_combined
                J_thruster_x = J_thruster[0::3, :]
                S = as_array(props["shape_mode_mapping"])
                control_map = control_vector_field(joint_angles, props)
                residual = drag_pullback @ control_map - jnp.matmul(J_thruster_x.T, S)
                self.assertTrue(jnp.allclose(residual, 0.0, atol=1e-9))

    def test_landsalp_preset_configuration(self) -> None:
        """LandSalp preset encodes the documented geometry and metrics."""

        props = create_chain_properties(3, preset="landsalp")
        self.assertEqual(props["control_mode"], "velocity")
        self.assertTrue(
            np.allclose(
                as_array(props["link_lengths"]),
                np.full(3, 0.272),
                atol=1e-12,
            )
        )
        expected_scale = jnp.array(
            [55.9391132123883, 73.6550095135866, 57.7606726799271]
        )
        self.assertTrue(
            jnp.allclose(as_array(props["thruster_velocity_scale"]), expected_scale)
        )
        thruster_pose = as_array(props["thruster_relative_pose"])
        self.assertEqual(thruster_pose.shape, (3, 3, 3))
        expected_angles = jnp.deg2rad(jnp.array([-57.0, -130.0, -57.0]))
        recovered_angles = jnp.arctan2(
            thruster_pose[:, 1, 0], thruster_pose[:, 0, 0]
        )
        self.assertTrue(jnp.allclose(recovered_angles, expected_angles, atol=1e-9))

    def test_control_vector_field_velocity_scaling(self) -> None:
        """Velocity-controlled thrusters scale the force control map columns."""

        num_links = self.link_counts[0]
        props_force = dict(self.chain_props[num_links])
        joint_angles = jnp.zeros(props_force["num_joints"])
        force_map = control_vector_field(joint_angles, props_force)

        scaling = jnp.linspace(0.5, 1.5, num_links)
        props_velocity = dict(props_force)
        props_velocity["control_mode"] = "velocity"
        props_velocity["thruster_velocity_scale"] = scaling.tolist()
        velocity_map = control_vector_field(joint_angles, props_velocity)

        expected_velocity_map = force_map * scaling
        self.assertTrue(jnp.allclose(velocity_map, expected_velocity_map, atol=1e-9))

    def test_control_vector_field_derivative_matches_finite_difference(self) -> None:
        """Finite differences of the control map agree with autodiff Jacobians."""

        rng = np.random.default_rng(5)
        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_joints = num_links - 1
                joint_angles = jnp.asarray(rng.standard_normal(num_joints) * 0.05)
                derivative = control_vector_field_derivative(joint_angles, props)
                control_base = control_vector_field(joint_angles, props)

                epsilon = 1e-6
                for joint_index in range(num_joints):
                    unit = jnp.zeros(num_joints).at[joint_index].set(1.0)
                    perturbed = control_vector_field(joint_angles + epsilon * unit, props)
                    finite_difference = (perturbed - control_base) / epsilon
                    autodiff_column = derivative[:, :, joint_index]
                    self.assertTrue(jnp.allclose(autodiff_column, finite_difference, atol=1e-5))

    def test_augmented_control_field_includes_brackets(self) -> None:
        """Augmented vector field appends pairwise Lie bracket directions."""

        for num_links in self.link_counts:
            with self.subTest(num_links=num_links):
                props = self.chain_props[num_links]
                num_modes = props["num_shape_modes"]
                augmented = augmented_control_vector_field(
                    jnp.zeros(num_links - 1), props
                )
                expected = num_modes + num_modes * (num_modes - 1) // 2
                self.assertEqual(augmented.shape[1], expected)


if __name__ == "__main__":
    unittest.main()
