"""Integration tests covering simulation and analysis workflows."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

from analysis_single_chain import analyze_single_chain
from simulate_single_chain import create_chain_properties, run_single_chain_simulation

matplotlib.use("Agg", force=True)


class SingleChainWorkflowTest(unittest.TestCase):
    """Run full simulation and analysis workflows for representative chains."""

    def _execute_pipeline(self, num_links: int, preset: str) -> None:
        """Run the simulation and analysis pipeline and validate artifacts."""

        with TemporaryDirectory() as temp_dir:
            base_path = Path(temp_dir)
            chain_props = create_chain_properties(num_links, preset=preset)
            pickle_path, time, state, control = run_single_chain_simulation(
                chain_props,
                simulation_cycles=1,
                save_directory=base_path,
                animate_result=False,
            )

            self.assertTrue(pickle_path.exists(), "Simulation pickle was not created.")
            self.assertGreater(time.size, 1, "Expected a non-trivial time vector.")
            self.assertEqual(state.shape[0], time.size)
            self.assertEqual(control.shape[0], time.size)

            export_directory = base_path / "analysis"
            analyze_single_chain(pickle_path, save_directory=export_directory, show=False)

            self.assertTrue(export_directory.is_dir())
            existing_files = {path.name for path in export_directory.iterdir()}
            stem = pickle_path.stem

            expected_svgs = {
                f"{stem}_pose.svg",
                f"{stem}_joint.svg",
                f"{stem}_control.svg",
            }
            self.assertTrue(
                expected_svgs.issubset(existing_files),
                f"Missing expected figure exports: {expected_svgs - existing_files}",
            )

            animation_files = [
                path for path in export_directory.iterdir() if path.suffix.lower() in {".gif", ".mp4"}
            ]
            self.assertEqual(len(animation_files), 3, "Expected three exported animations.")
            animation_stems = {path.stem for path in animation_files}
            expected_animation_stems = {
                f"{stem}_chain",
                f"{stem}_joints",
                f"{stem}_controls",
            }
            self.assertTrue(
                expected_animation_stems.issubset(animation_stems),
                "Animation exports do not include all expected components.",
            )

    def test_landsalp_pipeline_creates_exports(self) -> None:
        """LandSalp preset produces plots and animations."""

        self._execute_pipeline(num_links=3, preset="landsalp")

    def test_general_chain_pipeline_creates_exports(self) -> None:
        """Thirty-link default configuration produces plots and animations."""

        self._execute_pipeline(num_links=30, preset="default")


if __name__ == "__main__":
    unittest.main()
