import logging
import os
from datetime import datetime
import time



LOG_DIR = 'logs'
os.makedirs(LOG_DIR,exist_ok=True)

def get_logger(name: str = 'rag_app'):

    logger = logging.getLogger(name)
    
    
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger
    
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%p")
    log_file = os.path.join(LOG_DIR, f"app_{timestamp}.log")

    #File Handler All Logs
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)


    #Error File Handler
    error_file = os.path.join(LOG_DIR, f"error_{timestamp}.log")
    
    error_handler = logging.FileHandler(error_file)
    error_handler.setLevel(logging.ERROR)


    #Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler.setFormatter(formatter)
    error_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)


    logger.addHandler(file_handler)
    logger.addHandler(error_handler)
    logger.addHandler(console_handler)

    return logger

