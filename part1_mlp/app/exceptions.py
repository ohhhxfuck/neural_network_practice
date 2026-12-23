"""Exception hierarchy for input, data and network errors."""


class PracticeError(Exception):
    """Base error for a recoverable mistake in the application."""


class InvalidLayerSizeError(PracticeError):
    """Invalid or incompatible network layer sizes."""


class MismatchedDataError(PracticeError):
    """Incorrect input shape, data type or label values."""


class InvalidInputError(PracticeError):
    """Invalid menu option, activation or training setting."""


class FileAccessError(PracticeError):
    """File cannot be read, written or decoded."""
