"""Tests for :mod:`utilities` following the Google Python Style Guide."""

from __future__ import annotations

import os
import tempfile
import unittest

import jax.numpy as jnp

from utilities import (
    linear_transformation,
    rotational_transformation,
    velocity_matrix_to_vector,
    velocity_vector_to_matrix,
    transformation_to_adjoint,
    velocity_to_adjoint,
    setup_plot,
    save_system,
    load_system,
)


class UtilitiesTest(unittest.TestCase):
    """Collection of unit tests for the Lie group utility functions."""

    def test_linear_transformation_planar(self) -> None:
        """Tests SE(2) translation matrix creation."""
        # Case: Ensure planar translation populates the last column.
        translation = jnp.array([1.0, -2.0])
        result = linear_transformation(translation)
        expected = jnp.array([
            [1.0, 0.0, 1.0],
            [0.0, 1.0, -2.0],
            [0.0, 0.0, 1.0],
        ])
        self.assertTrue(jnp.allclose(result, expected))

    def test_linear_transformation_spatial(self) -> None:
        """Tests SE(3) translation matrix creation."""
        # Case: Ensure spatial translation extends the homogeneous column.
        translation = jnp.array([0.5, 1.5, -3.0])
        result = linear_transformation(translation)
        expected = jnp.array([
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, 1.5],
            [0.0, 0.0, 1.0, -3.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        self.assertTrue(jnp.allclose(result, expected))

    def test_linear_transformation_invalid_length(self) -> None:
        """Tests validation for unsupported translation lengths."""
        # Case: Passing an invalid translation vector raises a ValueError.
        with self.assertRaises(ValueError):
            linear_transformation(jnp.array([1.0]))

    def test_rotational_transformation_planar(self) -> None:
        """Tests SE(2) rotation matrix creation."""
        # Case: Provide scalar orientation and verify rotation block.
        angle = jnp.pi / 4
        result = rotational_transformation(angle)
        cosine = jnp.cos(angle)
        sine = jnp.sin(angle)
        self.assertTrue(jnp.allclose(result[:2, :2], jnp.array([[cosine, -sine], [sine, cosine]])))

    def test_rotational_transformation_spatial(self) -> None:
        """Tests SE(3) rotation matrix creation."""
        # Case: Provide Euler angles and confirm orthogonality.
        angles = jnp.array([jnp.pi / 6, jnp.pi / 7, jnp.pi / 8])
        result = rotational_transformation(angles)
        rotation_block = result[:3, :3]
        identity = jnp.eye(3)
        self.assertTrue(jnp.allclose(rotation_block @ rotation_block.T, identity, atol=1e-6))

    def test_rotational_transformation_invalid_length(self) -> None:
        """Tests validation for unsupported rotation inputs."""
        # Case: Passing an invalid rotation vector raises a ValueError.
        with self.assertRaises(ValueError):
            rotational_transformation(jnp.array([0.0, 0.1]))

    def test_velocity_conversion_planar(self) -> None:
        """Tests vector-to-matrix and matrix-to-vector conversions in SE(2)."""
        # Case: Converting back and forth reproduces the original matrix.
        matrix = jnp.array([
            [0.0, -0.2, 0.5],
            [0.2, 0.0, -1.0],
            [0.0, 0.0, 0.0],
        ])
        vector = velocity_matrix_to_vector(matrix)
        reconstructed = velocity_vector_to_matrix(vector)
        self.assertTrue(jnp.allclose(matrix, reconstructed))

    def test_velocity_conversion_spatial(self) -> None:
        """Tests vector-to-matrix and matrix-to-vector conversions in SE(3)."""
        # Case: Converting back and forth reproduces the original matrix.
        matrix = jnp.array([
            [0.0, -0.3, 0.2, 1.0],
            [0.3, 0.0, -0.1, -2.0],
            [-0.2, 0.1, 0.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
        vector = velocity_matrix_to_vector(matrix)
        reconstructed = velocity_vector_to_matrix(vector)
        self.assertTrue(jnp.allclose(matrix, reconstructed))

    def test_velocity_vector_to_matrix_invalid_length(self) -> None:
        """Tests validation in ``velocity_vector_to_matrix``."""
        # Case: Passing an invalid vector raises a ValueError.
        with self.assertRaises(ValueError):
            velocity_vector_to_matrix(jnp.array([1.0, 2.0, 3.0, 4.0]))

    def test_transformation_to_adjoint_planar(self) -> None:
        """Tests adjoint computation for SE(2) transformations."""
        # Case: Compare against manual adjoint computation.
        translation = jnp.array([1.0, 2.0])
        rotation = jnp.pi / 3
        transformation = linear_transformation(translation) @ rotational_transformation(rotation)
        adjoint_matrix = transformation_to_adjoint(transformation)
        xi = jnp.array([0.1, -0.2, 0.3])
        lhs = adjoint_matrix @ xi
        inverse_transform = jnp.linalg.inv(transformation)
        rhs = velocity_matrix_to_vector(
            transformation @ velocity_vector_to_matrix(xi) @ inverse_transform
        )
        self.assertTrue(jnp.allclose(lhs, rhs, atol=1e-6))

    def test_transformation_to_adjoint_spatial(self) -> None:
        """Tests adjoint computation for SE(3) transformations."""
        # Case: Compare against manual adjoint computation.
        translation = jnp.array([1.0, -1.0, 0.5])
        rotation = jnp.array([0.1, 0.2, -0.3])
        transformation = linear_transformation(translation) @ rotational_transformation(rotation)
        adjoint_matrix = transformation_to_adjoint(transformation)
        xi = jnp.array([0.2, -0.1, 0.3, -0.05, 0.04, -0.02])
        inverse_transform = jnp.linalg.inv(transformation)
        rhs = velocity_matrix_to_vector(
            transformation @ velocity_vector_to_matrix(xi) @ inverse_transform
        )
        lhs = adjoint_matrix @ xi
        self.assertTrue(jnp.allclose(lhs, rhs, atol=1e-6))

    def test_transformation_to_adjoint_invalid_shape(self) -> None:
        """Tests validation for invalid transformation shapes."""
        # Case: Passing an unsupported matrix size raises a ValueError.
        with self.assertRaises(ValueError):
            transformation_to_adjoint(jnp.eye(5))

    def test_velocity_to_adjoint_planar(self) -> None:
        """Tests the adjoint representation for se(2)."""
        # Case: Validate commutator via explicit computation.
        xi = jnp.array([0.2, -0.1, 0.05])
        eta = jnp.array([-0.3, 0.2, 0.1])
        adjoint = velocity_to_adjoint(xi)
        commutator = velocity_matrix_to_vector(
            velocity_vector_to_matrix(xi) @ velocity_vector_to_matrix(eta)
            - velocity_vector_to_matrix(eta) @ velocity_vector_to_matrix(xi)
        )
        self.assertTrue(jnp.allclose(adjoint @ eta, commutator, atol=1e-6))

    def test_velocity_to_adjoint_spatial(self) -> None:
        """Tests the adjoint representation for se(3)."""
        # Case: Validate commutator via explicit computation.
        xi = jnp.array([0.1, 0.2, -0.3, 0.01, -0.02, 0.03])
        eta = jnp.array([-0.05, 0.04, 0.03, 0.2, -0.1, 0.05])
        adjoint = velocity_to_adjoint(xi)
        commutator = velocity_matrix_to_vector(
            velocity_vector_to_matrix(xi) @ velocity_vector_to_matrix(eta)
            - velocity_vector_to_matrix(eta) @ velocity_vector_to_matrix(xi)
        )
        self.assertTrue(jnp.allclose(adjoint @ eta, commutator, atol=1e-6))

    def test_velocity_to_adjoint_invalid_length(self) -> None:
        """Tests validation for invalid adjoint inputs."""
        # Case: Passing an unsupported vector length raises a ValueError.
        with self.assertRaises(ValueError):
            velocity_to_adjoint(jnp.array([1.0, 2.0, 3.0, 4.0]))

    def test_setup_plot_updates_rcparams(self) -> None:
        """Tests that ``setup_plot`` mutates Matplotlib defaults."""
        # Case: rcParams reflect the configured DPI after calling ``setup_plot``.
        import matplotlib.pyplot as plt

        plt.rcParams["figure.dpi"] = 72
        setup_plot()
        self.assertEqual(plt.rcParams["figure.dpi"], 120)

    def test_save_and_load_system(self) -> None:
        """Tests round-tripping a dictionary through disk."""
        # Case: Save and load a dictionary via temporary file.
        payload = {"value": 42, "array": [1, 2, 3]}
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            file_path = handle.name
        try:
            save_system(payload, file_path)
            loaded = load_system(file_path)
            self.assertEqual(payload, loaded)
        finally:
            os.remove(file_path)


if __name__ == "__main__":
    unittest.main()
