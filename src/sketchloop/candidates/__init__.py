"""
Hidden candidate contracts, scheduling, revealing, and generators.
"""

from sketchloop.candidates.base import (CandidateGenerationError, CandidateGenerator, CandidateRequest,
                                        GeneratedCandidate, MAX_SEED, MODEL_INPUT_FILE, OUTPUT_FILE, REQUIRED_CONTROLS,
                                        check_candidate_fits_request, decode_strokes, encode_png, is_seed)


__all__ = [
    "CandidateGenerationError",
    "CandidateGenerator",
    "CandidateRequest",
    "GeneratedCandidate",
    "MAX_SEED",
    "MODEL_INPUT_FILE",
    "OUTPUT_FILE",
    "REQUIRED_CONTROLS",
    "check_candidate_fits_request",
    "decode_strokes",
    "encode_png",
    "is_seed",
]
