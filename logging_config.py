# logging_config.py
import logging
import os
import sys

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

_formatter = logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(_formatter)

root_logger = logging.getLogger()
root_logger.setLevel(LOG_LEVEL)

if not root_logger.handlers:
    root_logger.addHandler(_handler)

# uniformiza o formato dos loggers do uvicorn
for uvicorn_logger in ("uvicorn", "uvicorn.access", "uvicorn.error"):
    ul = logging.getLogger(uvicorn_logger)
    ul.handlers = [_handler]
    ul.propagate = False

logging.getLogger("qwen_tts").setLevel(logging.WARNING)

def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
