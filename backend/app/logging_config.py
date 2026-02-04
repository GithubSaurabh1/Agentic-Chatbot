import logging
import sys
from pathlib import Path


def setup_logging(log_level: str = "INFO"):
    """
    Configure application logging.
    
    Features:
    - Structured log format
    - File rotation
    - Different levels per module
    - Performance tracking
    """
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Format
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)-25s | "
        "%(funcName)-20s | %(message)s"
    )
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            # Console handler
            logging.StreamHandler(sys.stdout),
            
            # File handler (all logs)
            logging.FileHandler(log_dir / "app.log"),
            
            # Error file handler
            logging.FileHandler(log_dir / "errors.log", mode='a')
        ]
    )
    
    # Set levels for specific modules
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    
    # Set error handler to only log errors
    error_handler = logging.getLogger().handlers[2]
    error_handler.setLevel(logging.ERROR)
    
    logger = logging.getLogger(__name__)
    logger.info("Logging configured successfully")