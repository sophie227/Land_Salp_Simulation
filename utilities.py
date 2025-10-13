"""Lie group utilities for SE(2) and SE(3).

The functions in this module mirror common robotics utilities while adhering to
the Google Python Style Guide. Each function presents a concise public API,
handles error reporting consistently, and is optimized for use with JAX's JIT.
"""

import os
import pickle

import jax
import jax.numpy as jnp
from equinox import filter_jit
from jax.typing import ArrayLike

# Enable 64-bit precision.
jax.config.update("jax_enable_x64", True)


def as_array(value: ArrayLike) -> jnp.ndarray:
    """Converts ``value`` to a float64 JAX array."""

    return jnp.asarray(value, dtype=jnp.float64)


def _validate_vector_length(vector: ArrayLike, valid_lengths: tuple[int, ...],
                            name: str) -> None:
    """Validates that ``vector`` has an allowed length.

    Args:
        vector: Vector whose length is validated.
        valid_lengths: Tuple with accepted lengths.
        name: Name of the vector used in the error message.

    Raises:
        ValueError: If the vector length is not supported.
    """

    vector = jnp.asarray(vector)
    if vector.ndim == 0:
        raise ValueError(
            f"{name} must be one of lengths {valid_lengths}. Received a scalar."
        )
    if vector.shape[0] not in valid_lengths:
        raise ValueError(
            f"{name} must be one of lengths {valid_lengths}. Received length "
            f"{vector.shape[0]}."
        )


def _hat_operator(vector: ArrayLike) -> jnp.ndarray:
    """Creates a skew-symmetric matrix using the vector's components.

    Args:
        vector: Vector used to construct the skew-symmetric matrix.

    Returns:
        The skew-symmetric matrix of ``vector``.
    """

    _validate_vector_length(vector, (3,), "Skew input")
    x, y, z = vector
    return jnp.array([[0.0, -z, y],
                      [z, 0.0, -x],
                      [-y, x, 0.0]])


def _rotation_matrix_se2(angle: ArrayLike) -> jnp.ndarray:
    """Builds an SE(2) rotation matrix from a scalar angle."""

    theta = jnp.asarray(angle)
    cos_theta = jnp.cos(theta)
    sin_theta = jnp.sin(theta)
    return jnp.array([[cos_theta, -sin_theta],
                      [sin_theta, cos_theta]])


def _rotation_matrix_se3(angles: ArrayLike) -> jnp.ndarray:
    """Builds an SE(3) rotation matrix from ZYX Euler angles."""

    _validate_vector_length(jnp.asarray(angles), (3,), "Euler angles")
    roll, pitch, yaw = angles
    c1, s1 = jnp.cos(yaw), jnp.sin(yaw)
    c2, s2 = jnp.cos(pitch), jnp.sin(pitch)
    c3, s3 = jnp.cos(roll), jnp.sin(roll)
    r_z = jnp.array([[c1, -s1, 0.0],
                     [s1, c1, 0.0],
                     [0.0, 0.0, 1.0]])
    r_y = jnp.array([[c2, 0.0, s2],
                     [0.0, 1.0, 0.0],
                     [-s2, 0.0, c2]])
    r_x = jnp.array([[1.0, 0.0, 0.0],
                     [0.0, c3, -s3],
                     [0.0, s3, c3]])
    return r_z @ r_y @ r_x


@filter_jit
def linear_transformation(translation: ArrayLike) -> jnp.ndarray:
    """Constructs an SE(2) or SE(3) translation matrix.

    Args:
        translation: Translation vector with length 2 (SE(2)) or 3 (SE(3)).

    Returns:
        Homogeneous transformation matrix representing the translation.

    Raises:
        ValueError: If ``translation`` does not have length 2 or 3.
    """

    translation = jnp.asarray(translation)
    _validate_vector_length(translation, (2, 3), "Translation vector")
    dimension = translation.shape[0]
    transformation = jnp.eye(dimension + 1)
    transformation = transformation.at[:dimension, dimension].set(translation)
    return transformation


@filter_jit
def rotational_transformation(rotation: ArrayLike) -> jnp.ndarray:
    """Constructs an SE(2) or SE(3) rotation matrix.

    Args:
        rotation: Scalar angle (SE(2)) or length-three vector of ZYX Euler angles
            (SE(3)).

    Returns:
        Homogeneous rotation matrix.

    Raises:
        ValueError: If ``rotation`` has an unsupported dimension.
    """

    rotation = jnp.asarray(rotation)
    if rotation.ndim == 0:
        rotation_matrix = _rotation_matrix_se2(rotation)
        homogeneous_matrix = jnp.eye(3)
        homogeneous_matrix = homogeneous_matrix.at[:2, :2].set(rotation_matrix)
        return homogeneous_matrix
    if rotation.shape == (1,):
        rotation_matrix = _rotation_matrix_se2(rotation[0])
        homogeneous_matrix = jnp.eye(3)
        homogeneous_matrix = homogeneous_matrix.at[:2, :2].set(rotation_matrix)
        return homogeneous_matrix
    if rotation.shape == (3,):
        rotation_matrix = _rotation_matrix_se3(rotation)
        homogeneous_matrix = jnp.eye(4)
        homogeneous_matrix = homogeneous_matrix.at[:3, :3].set(rotation_matrix)
        return homogeneous_matrix
    raise ValueError(
        "Rotation must be a scalar (for SE(2)) or a vector of length 3 (for SE(3))."
    )


@filter_jit
def velocity_matrix_to_vector(matrix: ArrayLike) -> jnp.ndarray:
    """Converts an se(2) or se(3) matrix into its vector form.

    Args:
        matrix: Lie algebra element represented as a matrix.

    Returns:
        Vector representation of the Lie algebra element.

    Raises:
        ValueError: If ``matrix`` does not have shape ``(3, 3)`` or ``(4, 4)``.
    """

    matrix = jnp.asarray(matrix)
    if matrix.shape == (3, 3):
        velocity = matrix[:2, 2]
        angular_velocity = matrix[1, 0]
        return jnp.concatenate([velocity, jnp.array([angular_velocity])])
    if matrix.shape == (4, 4):
        velocity = matrix[:3, 3]
        omega_x = matrix[2, 1]
        omega_y = matrix[0, 2]
        omega_z = matrix[1, 0]
        return jnp.concatenate([velocity, jnp.array([omega_x, omega_y, omega_z])])
    raise ValueError("Input matrix must be 3x3 (for se(2)) or 4x4 (for se(3)).")


@filter_jit
def velocity_vector_to_matrix(vector: ArrayLike) -> jnp.ndarray:
    """Converts a vectorized se(2) or se(3) element to matrix form.

    Args:
        vector: Lie algebra element represented as a vector.

    Returns:
        Matrix representation of the Lie algebra element.

    Raises:
        ValueError: If ``vector`` does not have length 3 (se(2)) or 6 (se(3)).
    """

    vector = jnp.asarray(vector)
    if vector.shape[0] == 3:
        v_x, v_y, omega = vector
        return jnp.array([[0.0, -omega, v_x],
                          [omega, 0.0, v_y],
                          [0.0, 0.0, 0.0]])
    if vector.shape[0] == 6:
        linear = vector[:3]
        angular = vector[3:]
        hat_angular = _hat_operator(angular)
        transformation = jnp.zeros((4, 4))
        transformation = transformation.at[:3, :3].set(hat_angular)
        transformation = transformation.at[:3, 3].set(linear)
        return transformation
    raise ValueError("Vector must be of length 3 (for se(2)) or 6 (for se(3)).")


@filter_jit
def transformation_to_adjoint(transformation: ArrayLike) -> jnp.ndarray:
    """Computes the adjoint matrix for an SE(2) or SE(3) element.

    Args:
        transformation: Homogeneous transformation matrix.

    Returns:
        Adjoint matrix of ``transformation``.

    Raises:
        ValueError: If ``transformation`` is not ``3x3`` or ``4x4``.
    """

    transformation = jnp.asarray(transformation)
    if transformation.shape == (3, 3):
        rotation = transformation[:2, :2]
        translation = transformation[:2, 2]
        perpendicular = jnp.array([translation[1], -translation[0]]).reshape(2, 1)
        top = jnp.concatenate([rotation, perpendicular], axis=1)
        bottom = jnp.array([[0.0, 0.0, 1.0]])
        return jnp.concatenate([top, bottom], axis=0)
    if transformation.shape == (4, 4):
        rotation = transformation[:3, :3]
        translation = transformation[:3, 3]
        hat_translation = _hat_operator(translation) @ rotation
        top = jnp.concatenate([rotation, hat_translation], axis=1)
        bottom = jnp.concatenate([jnp.zeros((3, 3)), rotation], axis=1)
        return jnp.concatenate([top, bottom], axis=0)
    raise ValueError(
        "Input transformation must be 3x3 (for SE(2)) or 4x4 (for SE(3))."
    )


@filter_jit
def velocity_to_adjoint(xi: ArrayLike) -> jnp.ndarray:
    """Constructs the adjoint representation of an se(2) or se(3) element.

    Args:
        xi: Lie algebra element in vector form.

    Returns:
        The adjoint matrix of ``xi``.
    """

    xi = jnp.asarray(xi)
    _validate_vector_length(xi, (3, 6), "Adjoint input")
    dimension = xi.shape[0]
    basis = jnp.eye(dimension)
    xi_matrix = velocity_vector_to_matrix(xi)

    def lie_bracket(element: ArrayLike) -> jnp.ndarray:
        element_matrix = velocity_vector_to_matrix(element)
        commutator = xi_matrix @ element_matrix - element_matrix @ xi_matrix
        return velocity_matrix_to_vector(commutator)

    adjoint_columns = jax.vmap(lie_bracket, in_axes=0)(basis)
    return adjoint_columns.T


def setup_plot() -> None:
    """Configures matplotlib defaults for reproducible figures."""

    import matplotlib.pyplot as plt

    dpi = 120
    base_size = 6.4
    scale = 955 / (dpi * base_size)
    plt.rcParams["figure.figsize"] = (base_size * scale, base_size * scale)
    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["font.size"] = 10 * scale
    plt.rcParams["lines.linewidth"] = 1.5 * scale
    plt.rcParams["lines.markersize"] = 6 * scale


def save_system(system: dict, file_path: str | os.PathLike[str]) -> None:
    """Serializes a system dictionary to disk."""

    with open(file_path, "wb") as file:
        pickle.dump(system, file)


def load_system(file_path: str | os.PathLike[str]) -> dict:
    """Loads a pickled system dictionary from ``file_path``."""

    with open(file_path, "rb") as file:
        system = pickle.load(file)
    return system
