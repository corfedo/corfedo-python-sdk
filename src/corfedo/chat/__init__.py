"""Rules shared by Corfedo's chat models: per-call options and their typed failures."""

from ._errors import CorfedoOutputDiscardedError, CorfedoRunError, CorfedoUnsupportedInputError
from ._turn import CorfedoChatOptions

__all__ = ["CorfedoChatOptions", "CorfedoOutputDiscardedError", "CorfedoRunError", "CorfedoUnsupportedInputError"]
