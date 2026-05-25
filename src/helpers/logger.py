import logging
import sys


def setup_logger(name: str = "mads_ml", level: int = logging.INFO) -> logging.Logger:
    """
    Creates a reusable console logger.

    This avoids using many print() statements in the main experiment file.
    """

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logger.propagate = False

    return logger