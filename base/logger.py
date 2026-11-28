"""控制台与文件日志。"""
import logging
import os
from .config import Config


def setup_logger(log_file=None):
    log_file = log_file or Config().LOG_FILE
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger("DevDocsRAG")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")):
            handler.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger


logger = setup_logger()
