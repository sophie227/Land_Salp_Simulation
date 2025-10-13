"""Utility for simulating multiple chain configurations."""

from __future__ import annotations

import argparse
from pathlib import Path

from simulate_single_chain import create_chain_properties, run_single_chain_simulation


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for batch simulations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "link_counts",
        type=int,
        nargs="+",
        help="One or more link counts to simulate.",
    )
    parser.add_argument(
        "--simulation-cycles",
        type=int,
        default=25,
        help="Number of cycles to simulate for each configuration.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("tmp"),
        help="Directory where results are stored.",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Animate each simulation result.",
    )
    return parser.parse_args()


def main() -> None:
    """Run simulations for multiple chain configurations."""
    args = parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for count in args.link_counts:
        chain_props = create_chain_properties(count)
        run_single_chain_simulation(
            chain_props,
            simulation_cycles=args.simulation_cycles,
            save_directory=args.output_directory,
            animate_result=args.animate,
        )


if __name__ == "__main__":
    main()
