"""
The experimental approaches the app offers. Importing each class registers it, so the CLI imports this module once.

To remove an experiment, delete its module, its settings file in configs/, its tests, and its line here. To restore
it, bring them back. Nothing else in the app names an experiment.
"""

from typing import Final

from sketchloop.experiments.approaches import Approach
from sketchloop.experiments.hailo.hailo_image import HailoImageGenerator
from sketchloop.experiments.online_guides.claude_guide import ClaudeGuide
from sketchloop.experiments.online_guides.codex_guide import CodexGuide


EXPERIMENTS: Final[tuple[type[Approach], ...]] = (
    ClaudeGuide,  # [debug] guide = "claude", run with configs/claude.toml
    CodexGuide,  # [debug] guide = "codex", run with configs/codex.toml
    HailoImageGenerator,  # [generator] backend = "hailo-image", run with configs/hailo.toml
)
