import os
import logging
import sys
from typing import Any

class TeeStream:
    def __init__(self, stream: Any, log_path: str):
        self.stream = stream
        self.log_path = log_path
        self._log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        self.encoding = getattr(stream, "encoding", "utf-8")
        self.errors = getattr(stream, "errors", "replace")

    def write(self, text: str) -> int:
        self.stream.write(text)
        self._log_file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return self.stream.isatty() if hasattr(self.stream, "isatty") else False

    def fileno(self) -> int:
        return self.stream.fileno()


def install_terminal_tee(results_dir: str, file_name: str = "terminal_capture.log") -> str:
    """
    Mirrors everything written to stdout/stderr into results/<file_name>.
    Safe to call in the parent and worker processes; repeated calls for the
    same path are ignored within a process.
    """
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, file_name)
    if getattr(sys.stdout, "_terminal_tee_path", None) != log_path:
        sys.stdout = TeeStream(sys.stdout, log_path)
        setattr(sys.stdout, "_terminal_tee_path", log_path)
    if getattr(sys.stderr, "_terminal_tee_path", None) != log_path:
        sys.stderr = TeeStream(sys.stderr, log_path)
        setattr(sys.stderr, "_terminal_tee_path", log_path)
    return log_path

def setup_global_logging(log_level: str = "INFO", results_dir: str = "results") -> logging.Logger:
    """
    Sets up the global logging environment.
    Creates:
      - Console logging (stdout)
      - pipeline.log (general execution history)
      - errors.log (errors and exceptions only)
    """
    os.makedirs(results_dir, exist_ok=True)
    
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Root-level pipeline logger
    logger = logging.getLogger("pipeline")
    logger.setLevel(numeric_level)
    
    # Avoid duplicate handlers if setup is called multiple times
    if logger.handlers:
        logger.handlers.clear()
        
    formatter = logging.Formatter(
        '%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d) - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(numeric_level)
    logger.addHandler(console_handler)
    
    # Global pipeline.log handler
    pipeline_log_path = os.path.join(results_dir, "pipeline.log")
    pipeline_handler = logging.FileHandler(pipeline_log_path, encoding='utf-8')
    pipeline_handler.setFormatter(formatter)
    pipeline_handler.setLevel(numeric_level)
    logger.addHandler(pipeline_handler)
    
    # Global errors.log handler
    errors_log_path = os.path.join(results_dir, "errors.log")
    error_handler = logging.FileHandler(errors_log_path, encoding='utf-8')
    error_handler.setFormatter(formatter)
    error_handler.setLevel(logging.ERROR)
    logger.addHandler(error_handler)
    
    logger.info("Global logging configured successfully.")
    return logger


def get_station_logger(station_name: str, results_dir: str, log_level: str = "INFO") -> logging.Logger:
    """
    Creates a logger specific to a station.
    Saves to results/<station>/logs/station.log.
    """
    import re
    safe_station = re.sub(r'[^A-Za-z0-9_\-]', '_', station_name)
    station_log_dir = os.path.join(results_dir, safe_station)
    os.makedirs(station_log_dir, exist_ok=True)
    
    logger = logging.getLogger(f"pipeline.station.{station_name}")
    log_file = os.path.join(station_log_dir, f"{safe_station}.log")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # Prevent propagation to avoid double printing to stdout
    logger.propagate = False
    
    if logger.handlers:
        logger.handlers.clear()
        
    formatter = logging.Formatter(
        '%(asctime)s [%(levelname)s] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler (to keep showing stdout for station actions)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Station specific file logger
    station_log_path = os.path.join(station_log_dir, "station.log")
    file_handler = logging.FileHandler(station_log_path, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    logger.info(f"Station logger initialized for '{station_name}'.")
    return logger
