import pickle
import os
import logging
from tqdm import tqdm


def setup_logger(name, level=logging.INFO):
    """
    Setup logger for the module
    
    Args:
        name (str): Logger name
        level (int): Logging level
        
    Returns:
        logging.Logger: Configured logger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        # File handler
        log_file = os.path.join(os.getcwd(), 'iemocap_feature_extraction.log')
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


logger = setup_logger('iemocap_feature_extractor')


def save_pkl(obj, file_path):
    """
    Save object to pickle file
    
    Args:
        obj: Object to save
        file_path (str): Path to save pickle file
    """
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)
        logger.info(f"Successfully saved to {file_path}")
    except Exception as e:
        logger.error(f"Failed to save {file_path}: {str(e)}")
        raise



def load_pkl(file_path):
    """
    Load object from pickle file
    
    Args:
        file_path (str): Path to pickle file
        
    Returns:
        object: Loaded object
    """
    try:
        with open(file_path, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f"Successfully loaded from {file_path}")
        return obj
    except Exception as e:
        logger.error(f"Failed to load {file_path}: {str(e)}")
        raise



def traverse_directory(directory, extensions=None):
    """
    Traverse directory and return all files with specified extensions
    
    Args:
        directory (str): Directory to traverse
        extensions (list): List of file extensions to filter
        
    Returns:
        list: List of file paths
    """
    file_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if extensions and any(file.endswith(ext) for ext in extensions):
                file_paths.append(os.path.join(root, file))
            elif not extensions:
                file_paths.append(os.path.join(root, file))
    return file_paths



def validate_file_path(file_path):
    """
    Validate if file path exists
    
    Args:
        file_path (str): File path to validate
        
    Returns:
        bool: True if file exists, False otherwise
    """
    if os.path.exists(file_path):
        return True
    logger.warning(f"File not found: {file_path}")
    return False



def get_session_number(file_path):
    """
    Extract session number from file path
    
    Args:
        file_path (str): File path
        
    Returns:
        int: Session number (1-5)
    """
    for i in range(1, 6):
        if f'Session{i}' in file_path:
            return i
    return None



def progress_bar(iterable, desc="Processing", unit="items"):
    """
    Wrapper for tqdm progress bar
    
    Args:
        iterable: Iterable to wrap
        desc (str): Description for progress bar
        unit (str): Unit for progress bar
        
    Returns:
        tqdm: Progress bar instance
    """
    return tqdm(iterable, desc=desc, unit=unit, ncols=100)
