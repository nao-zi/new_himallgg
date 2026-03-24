# IEMOCAP Feature Extraction Module
# This module provides functionality for extracting features from IEMOCAP dataset

__version__ = '1.0.0'
__author__ = 'IEMOCAP Feature Extractor'

from .extractor import IEMOCAPFeatureExtractor
from .config import IEMOCAPConfig
from .utils import save_pkl, load_pkl
from .validator import DataValidator
