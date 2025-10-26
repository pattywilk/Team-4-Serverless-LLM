#!/usr/bin/env python3
"""
Container-aware entrypoint for the vLLM adapter.

- Configures logging from env via core.config.Config
- Prints config in DEBUG
- Delegates to vllm.adapter_server.main()
- Gracefully exits on SIGTERM/SIGINT
"""

import sys
import signal
import logging

# Be flexible about how the repo is copied into the image:
# 1) If only files are copied into /app, `config.py` is top-level (from config import config)
# 2) If the whole src/ tree is copied and PYTHONPATH includes /app or /app/src,
#    then it's (from core.config import config) and (from vllm.adapter_server import main).
try:
    from core.config import config  # preferred when src/ is a package
except ImportError:  # fallback if config.py is top-level
    from config import config  # type: ignore

try:
    from vllm.adapter_server import main  # preferred when src/ is on PYTHONPATH
except ImportError:  # fallback if src/ prefix is required
    from src.vllm.adapter_server import main  # type: ignore

# Configure logging to stdout for container logs
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, "INFO"),
    format=getattr(config, "LOG_FORMAT", "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"),
    stream=sys.stdout,
)
logger = logging.getLogger("VLLMEntrypoint")


def _shutdown(signum, _):
    logger.info("Received signal %s, shutting down gracefully...", signum)
    # adapter_server.main() installs its own handlers and will terminate the spawned vLLM if any.
    sys.exit(0)


signal.signal(signal.SIGTERM, _shutdown)
signal.signal(signal.SIGINT, _shutdown)


if __name__ == "__main__":
    try:
        if getattr(config, "LOG_LEVEL", "INFO") == "DEBUG":
            # Helpful for container debugging
            try:
                config.print_config()
            except Exception:
                logger.debug("Config object has no print_config(), skipping.")
        logger.info("Starting vLLM adapter entrypoint")
        main()
    except SystemExit:
        raise
    except Exception as e:
        logger.error("Fatal error in vLLM adapter entrypoint: %s", e, exc_info=True)
        sys.exit(1)
