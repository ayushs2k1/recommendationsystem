"""Logging configuration."""
import logging
import sys
from pathlib import Path

from ..config import get_settings

settings = get_settings()


def setup_logging():
    """Configure logging for the application."""
    log_level = getattr(logging, settings.log_level.upper())
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "recommendation_system.log")
        ]
    )
    
    # Set levels for noisy libraries
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
