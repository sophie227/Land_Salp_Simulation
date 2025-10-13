"""Analysis utilities for multiple chain simulations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from utilities import load_system, setup_plot


def load_costs(directory: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load link counts and control costs from a directory of pickle files.

    Args:
        directory: Directory containing pickle files produced by the simulation.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Sorted link counts and their associated
            control costs.
    """
    link_counts: List[int] = []
    costs: List[float] = []
    for file in directory.glob("*.pkl"):
        system = load_system(file)
        chain_props = system["chain_props"]
        link_counts.append(chain_props["num_links"])
        costs.append(chain_props.get("cost", 0.0))
    if not link_counts:
        return np.array([]), np.array([])
    sorted_indices = np.argsort(link_counts)
    return (
        np.asarray(link_counts, dtype=float)[sorted_indices],
        np.asarray(costs, dtype=float)[sorted_indices],
    )


def analyze_multiple_chains(
    directories: Sequence[Path],
    labels: Sequence[str] | None = None,
    output_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot control cost as a function of link count for multiple datasets.

    Args:
        directories: Iterable of directories containing pickle files.
        labels: Optional labels corresponding to each directory.
        output_path: Optional path where the resulting figure is saved.
        show: Whether to display the plot interactively.

    Returns:
        plt.Figure: The generated matplotlib figure.
    """
    if labels is None:
        labels = [directory.name for directory in directories]
    if len(labels) != len(directories):
        raise ValueError("Number of labels must match number of directories.")

    setup_plot()
    fig, ax = plt.subplots()
    for directory, label in zip(directories, labels):
        link_counts, costs = load_costs(directory)
        if link_counts.size == 0:
            continue
        ax.plot(link_counts, costs, "-o", label=label)

    ax.set_xlabel("Link Count")
    ax.set_ylabel("Sum of Squared Thrust")
    ax.set_title("Control Cost vs. Link Count")
    ax.legend()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)

    if show:
        plt.show()

    return fig


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for multiple-chain analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories",
        type=Path,
        nargs="+",
        help="Directories containing simulation pickle files.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="*",
        default=None,
        help="Optional labels for each directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the aggregated figure.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the plot interactively.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the multiple-chain analysis script."""
    args = parse_args()
    analyze_multiple_chains(
        directories=args.directories,
        labels=args.labels,
        output_path=args.output,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
