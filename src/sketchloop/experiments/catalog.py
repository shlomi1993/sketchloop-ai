"""
The experimental approaches the app offers. Importing each class registers it, so the CLI imports this module once.

To remove an experiment, delete its module, its settings file in configs/, its tests, and its line here. To restore
it, bring them back. Nothing else in the app names an experiment.
"""

from typing import Final

from sketchloop.experiments.approaches import Approach


EXPERIMENTS: Final[tuple[type[Approach], ...]] = ()
