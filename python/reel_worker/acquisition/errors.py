from __future__ import annotations


class AcquisitionError(RuntimeError):
    """Typed acquisition error mapped to categorized engine error codes."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
