"""Model inference runtimes and encoders (CLAP2-Large + Qwen3-Embedding).

Importing this package does not import torch. Each encoder loads lazily and
raises ``ModelUnavailableError`` when its weights or runtime are missing.
"""

from .clap2_encoder import (
    CLAP2_PREPROCESSING_VERSION,
    CLAP2_TARGET_SAMPLE_RATE,
    DEFAULT_CLAP2_MODEL,
    DEFAULT_CLAP2_REVISION,
    Clap2Encoder,
    Clap2EncoderConfig,
    clap2_space,
)
from .runtime import (
    DevicePlan,
    ResourceMeter,
    last_peak,
    peak_memory,
    plan_device,
    release_memory,
)
from .spaces import (
    EmbeddingSpace,
    ModelFingerprint,
    ModelUnavailableError,
    SpaceMismatchError,
    l2_normalize,
)

__all__ = [
    "CLAP2_PREPROCESSING_VERSION",
    "CLAP2_TARGET_SAMPLE_RATE",
    "DEFAULT_CLAP2_MODEL",
    "DEFAULT_CLAP2_REVISION",
    "Clap2Encoder",
    "Clap2EncoderConfig",
    "DevicePlan",
    "EmbeddingSpace",
    "ModelFingerprint",
    "ModelUnavailableError",
    "ResourceMeter",
    "SpaceMismatchError",
    "clap2_space",
    "l2_normalize",
    "last_peak",
    "peak_memory",
    "plan_device",
    "release_memory",
]
