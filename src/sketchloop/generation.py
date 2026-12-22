"""
Generator interface, its capabilities, and the validation of requested controls.
"""

import hashlib
import math

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from sketchloop.domain import (BackendIdentity, ControlValue, GenerationRequest, GenerationResult, InvalidRecordError,
                               IssueCode, UnsupportedConfigurationError, ValidationIssue, require, require_duration)


class ControlKind(StrEnum):
    """
    Kind of value a backend control takes.
    """
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    CHOICE = "choice"


# Python types each control kind accepts, where float controls also take ints.
ACCEPTED_TYPES_BY_KIND: dict[ControlKind, tuple[type, ...]] = {
    ControlKind.INT: (int,),
    ControlKind.FLOAT: (int, float),
    ControlKind.BOOL: (bool,),
    ControlKind.CHOICE: (str,),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ControlSpec:
    """
    Describes one backend control: its kind, bounds or choices, and default.
    """
    name: str
    kind: ControlKind
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    default: ControlValue | None = None

    def __post_init__(self) -> None:
        """
        Validate and normalize the control spec fields.
        """
        # Only numeric controls may have bounds, and the bounds must be ordered.
        require(self.kind in list(ControlKind), f"Control {self.name} kind must be int, float, bool, or choice.")
        object.__setattr__(self, "kind", ControlKind(self.kind))
        numeric = self.kind in (ControlKind.INT, ControlKind.FLOAT)
        has_bounds = self.minimum is not None or self.maximum is not None
        require(numeric or not has_bounds, f"Control {self.name} may have bounds only if it is an int or float.")
        for label, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
            if bound is not None:
                require(not isinstance(bound, bool) and math.isfinite(bound), f"Control {self.name} {label} must be finite.")
        bounds_ordered = self.minimum is None or self.maximum is None or self.minimum <= self.maximum
        require(bounds_ordered, f"Control {self.name} minimum must not exceed its maximum.")

        # Choice controls, and only they, need a list of distinct options.
        is_choice = self.kind == ControlKind.CHOICE
        require(is_choice == bool(self.choices), f"Control {self.name} needs choices exactly when a choice.")
        require(len(set(self.choices)) == len(self.choices), f"Control {self.name} choices must be unique.")

        # A default must pass the same checks as a value the person supplies.
        problem = None if self.default is None else _control_problem(self, self.default)
        if problem is not None:
            raise InvalidRecordError(f"Control {self.name} default is invalid. {problem[1]}")


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratorCapabilities:
    """
    What a backend supports, used to validate requests before generating.
    """
    controls: tuple[ControlSpec, ...]
    max_candidates: int
    supports_negative_prompt: bool
    supports_seed: bool

    def __post_init__(self) -> None:
        """
        Validate and normalize the generator capabilities fields.
        """
        # Duplicate names would make request validation ambiguous.
        names = [spec.name for spec in self.controls]
        require(len(set(names)) == len(names), f"Control names must be unique, got {names}.")

        # Exclude bool explicitly, since it is a subclass of int.
        valid_limit = isinstance(self.max_candidates, int) and not isinstance(self.max_candidates, bool)
        require(valid_limit and self.max_candidates >= 1, "max_candidates must be an int >= 1.")


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationOutput:
    """
    A generation result plus each candidate's image bytes, checked against its checksum, and any model load time.
    """
    result: GenerationResult
    payloads: Mapping[str, bytes]
    load_seconds: float | None = None  # Seconds this call spent loading models, None when it loaded none

    def __post_init__(self) -> None:
        """
        Validate and normalize the generation output fields.
        """
        # A reported load time is finite seconds of at least 0.
        if self.load_seconds is not None:
            require_duration(self.load_seconds, "load_seconds")

        # Freeze the payloads, then require exactly one payload per candidate image.
        object.__setattr__(self, "payloads", MappingProxyType(dict(self.payloads)))
        images = {candidate.image.path: candidate.image for candidate in self.result.candidates}
        require(set(self.payloads) == set(images), "Payload keys must equal the candidate image paths.")

        # Catch a backend whose bytes do not match the checksum it recorded.
        for path, payload in self.payloads.items():
            require(hashlib.sha256(payload).hexdigest() == images[path].sha256, f"Payload {path} fails its checksum.")


class Generator(ABC):
    """
    Base class every generation backend subclasses, local or remote.
    """

    @property
    @abstractmethod
    def identity(self) -> BackendIdentity:
        """
        Return the adapter and model identity recorded with outputs from this generator.
        """
        ...

    @property
    @abstractmethod
    def capabilities(self) -> GeneratorCapabilities:
        """
        Return the controls, candidate limit, and optional features the backend supports.
        """
        ...

    @abstractmethod
    def generate(self, request: GenerationRequest, sketch_payload: bytes) -> GenerationOutput:
        """
        Validate the request and generate its candidates from the sketch.

        Args:
            request (GenerationRequest): Request to generate from.
            sketch_payload (bytes): Encoded bytes of the request's sketch image.

        Returns:
            GenerationOutput: Candidates and their image bytes.
        """
        ...

    @abstractmethod
    def describe(self) -> str:
        """
        Say in one sentence which backend runs, for the terminal and the page header.
        """
        ...

    def close(self) -> None:
        """
        Release the model, doing nothing by default.
        """
        return None


def _control_problem(spec: ControlSpec, value: ControlValue) -> tuple[IssueCode, str] | None:
    """
    Identify a control type, range, or choice violation.

    Args:
        spec (ControlSpec): Supported control specification.
        value (ControlValue): Value being checked.

    Returns:
        tuple[IssueCode, str] | None: Issue code and reason, or None for a supported value.
    """
    # Bools pass isinstance checks for int and float, so reject them unless the control is a bool.
    if not isinstance(value, ACCEPTED_TYPES_BY_KIND[spec.kind]) or (isinstance(value, bool) and spec.kind != ControlKind.BOOL):
        return IssueCode.WRONG_TYPE, f"Expected {spec.kind}, got {type(value).__name__}."

    # Choice values must be one of the listed options.
    if spec.kind == ControlKind.CHOICE and value not in spec.choices:
        return IssueCode.INVALID_CHOICE, f"Use one of {', '.join(spec.choices)}."

    # Numeric values must be finite and fall within the declared bounds.
    if isinstance(value, int | float) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return IssueCode.OUT_OF_RANGE, f"{value} must be a finite number."
        if spec.minimum is not None and value < spec.minimum:
            return IssueCode.OUT_OF_RANGE, f"{value} is below the minimum {spec.minimum}."
        if spec.maximum is not None and value > spec.maximum:
            return IssueCode.OUT_OF_RANGE, f"{value} is above the maximum {spec.maximum}."

    return None


def control_issues(controls: Mapping[str, ControlValue], specs: Sequence[ControlSpec],
                   field_prefix: str) -> tuple[ValidationIssue, ...]:
    """
    List every requested control that is unknown or breaks its spec, shared by generators and stroke suggesters.

    Args:
        controls (Mapping[str, ControlValue]): Requested controls by name.
        specs (Sequence[ControlSpec]): Controls the component supports.
        field_prefix (str): Dotted path of the controls in the request, such as guidance.controls, for each issue's field.

    Returns:
        tuple[ValidationIssue, ...]: Issues in control name order, empty when every control is valid.
    """
    # Check each control against its spec, in sorted order so the issue list is stable.
    issues = []
    specs_by_name = {spec.name: spec for spec in specs}
    for name in sorted(controls):
        field = f"{field_prefix}.{name}"

        # Name the supported controls so the person can correct a typo.
        if name not in specs_by_name:
            message = f"Unknown control. Supported: {', '.join(sorted(specs_by_name)) or 'none'}."
            issues.append(ValidationIssue(field=field, code=IssueCode.UNKNOWN_CONTROL, message=message))
            continue

        # Record a type, choice, or range problem for a known control.
        problem = _control_problem(specs_by_name[name], controls[name])
        if problem is not None:
            issues.append(ValidationIssue(field=field, code=problem[0], message=problem[1]))

    return tuple(issues)


def request_issues(request: GenerationRequest, capabilities: GeneratorCapabilities) -> tuple[ValidationIssue, ...]:
    """
    List every way a request exceeds the backend's capabilities.

    Args:
        request (GenerationRequest): Request to check.
        capabilities (GeneratorCapabilities): What the backend supports.

    Returns:
        tuple[ValidationIssue, ...]: Issues found, empty when the request is valid.
    """
    # Check the candidate limit first.
    issues = []
    if request.n_candidates > capabilities.max_candidates:
        message = f"Requested {request.n_candidates}, the backend allows at most {capabilities.max_candidates}."
        issues.append(ValidationIssue(field="n_candidates", code=IssueCode.TOO_MANY_CANDIDATES, message=message))

    # Report optional features the backend lacks instead of silently ignoring them.
    if request.seed is not None and not capabilities.supports_seed:
        issues.append(ValidationIssue(field="seed", code=IssueCode.UNSUPPORTED_FEATURE, message="Omit the seed."))

    if request.guidance.negative_prompt is not None and not capabilities.supports_negative_prompt:
        message = "Negative prompts are unsupported. Omit it."
        issues.append(ValidationIssue(field="guidance.negative_prompt", code=IssueCode.UNSUPPORTED_FEATURE, message=message))

    # Check the controls last, so their issues follow the request-level ones.
    return (*issues, *control_issues(request.guidance.controls, capabilities.controls, "guidance.controls"))


def validate_request(request: GenerationRequest, capabilities: GeneratorCapabilities) -> None:
    """
    Reject a request the backend cannot honor, reporting all issues at once.

    Args:
        request (GenerationRequest): Request to check.
        capabilities (GeneratorCapabilities): What the backend supports.
    """
    # Raise one error listing every issue, so the person can fix them all in one pass.
    issues = request_issues(request, capabilities)
    if issues:
        raise UnsupportedConfigurationError(issues)
