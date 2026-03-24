from .utils import logger
import numpy as np


class DataValidator:
    """
    Data validator for IEMOCAP features
    
    This class provides methods to validate the extracted features and ensure
    they meet the expected format and quality requirements.
    """
    
    def __init__(self, config):
        """
        Initialize validator with configuration
        
        Args:
            config (IEMOCAPConfig): Configuration object
        """
        self.config = config
        
    def validate_audio_features(self, audio_features):
        """
        Validate audio features
        
        Args:
            audio_features (dict): Audio features dictionary
            
        Returns:
            bool: True if features are valid, False otherwise
        """
        logger.info("Validating audio features...")
        
        try:
            # Check if features is a dictionary
            if not isinstance(audio_features, dict):
                logger.error("Audio features should be a dictionary")
                return False
            
            # Check if all sessions have features
            valid_count = 0
            for session in self.config.sessions:
                if session in audio_features:
                    session_data = audio_features[session]
                    if isinstance(session_data, dict) and len(session_data) > 0:
                        valid_count += 1
                        
                        # Check one sample for expected shape
                        sample_id = next(iter(session_data.keys()))
                        sample_data = session_data[sample_id]
                        if not isinstance(sample_data, np.ndarray):
                            logger.error(f"Audio sample {sample_id} should be numpy array")
                            return False
                        if sample_data.ndim != 2:
                            logger.error(f"Audio sample {sample_id} should be 2D array, got {sample_data.ndim}D")
                            return False
                        if sample_data.shape[1] != self.config.audio['n_mfcc']:
                            logger.error(f"Audio sample {sample_id} should have {self.config.audio['n_mfcc']} MFCC coefficients, got {sample_data.shape[1]}")
                            return False
            
            if valid_count == 0:
                logger.error("No valid audio features found")
                return False
            
            logger.info(f"Audio features validation passed for {valid_count}/5 sessions")
            return True
            
        except Exception as e:
            logger.error(f"Audio features validation failed: {str(e)}")
            return False
    
    def validate_visual_features(self, visual_features):
        """
        Validate visual features
        
        Args:
            visual_features (dict): Visual features dictionary
            
        Returns:
            bool: True if features are valid, False otherwise
        """
        logger.info("Validating visual features...")
        
        try:
            # Check if features is a dictionary
            if not isinstance(visual_features, dict):
                logger.error("Visual features should be a dictionary")
                return False
            
            # Check if all sessions have features
            valid_count = 0
            for session in self.config.sessions:
                if session in visual_features:
                    session_data = visual_features[session]
                    if isinstance(session_data, dict) and len(session_data) > 0:
                        valid_count += 1
                        
                        # Check one sample for expected shape
                        sample_id = next(iter(session_data.keys()))
                        sample_data = session_data[sample_id]
                        if not isinstance(sample_data, np.ndarray):
                            logger.error(f"Visual sample {sample_id} should be numpy array")
                            return False
                        if sample_data.ndim != 2:
                            logger.error(f"Visual sample {sample_id} should be 2D array, got {sample_data.ndim}D")
                            return False
                        if sample_data.shape[1] != self.config.visual['feature_dim']:
                            logger.error(f"Visual sample {sample_id} should have {self.config.visual['feature_dim']} dimensions, got {sample_data.shape[1]}")
                            return False
            
            if valid_count == 0:
                logger.error("No valid visual features found")
                return False
            
            logger.info(f"Visual features validation passed for {valid_count}/5 sessions")
            return True
            
        except Exception as e:
            logger.error(f"Visual features validation failed: {str(e)}")
            return False
    
    def validate_text_features(self, text_features):
        """
        Validate text features
        
        Args:
            text_features (dict): Text features dictionary
            
        Returns:
            bool: True if features are valid, False otherwise
        """
        logger.info("Validating text features...")
        
        try:
            # Check if features is a dictionary
            if not isinstance(text_features, dict):
                logger.error("Text features should be a dictionary")
                return False
            
            # Check if all sessions have features
            valid_count = 0
            for session in self.config.sessions:
                if session in text_features:
                    session_data = text_features[session]
                    if isinstance(session_data, dict) and len(session_data) > 0:
                        valid_count += 1
                        
                        # Check one sample for expected type
                        sample_id = next(iter(session_data.keys()))
                        sample_data = session_data[sample_id]
                        if not isinstance(sample_data, dict):
                            logger.error(f"Text sample {sample_id} should be dictionary with keys: text, tokens, features")
                            return False
                        if 'features' not in sample_data:
                            logger.error(f"Text sample {sample_id} missing 'features' key")
                            return False
                        
                        # Check feature shape
                        features = sample_data['features']
                        if not isinstance(features, np.ndarray):
                            logger.error(f"Text features for {sample_id} should be numpy array")
                            return False
                        if features.ndim != 2:
                            logger.error(f"Text features for {sample_id} should be 2D array, got {features.ndim}D")
                            return False
            
            if valid_count == 0:
                logger.error("No valid text features found")
                return False
            
            logger.info(f"Text features validation passed for {valid_count}/5 sessions")
            return True
            
        except Exception as e:
            logger.error(f"Text features validation failed: {str(e)}")
            return False
    
    def validate_combined_features(self, combined_features):
        """
        Validate combined features
        
        Args:
            combined_features (dict): Combined features dictionary
            
        Returns:
            bool: True if features are valid, False otherwise
        """
        logger.info("Validating combined features...")
        
        try:
            # Check expected keys in combined features
            expected_keys = ['video_ids', 'video_speakers', 'video_labels', 
                           'video_text', 'video_audio', 'video_visual', 
                           'video_sentence', 'trainVids', 'test_vids']
            
            for key in expected_keys:
                if key not in combined_features:
                    logger.error(f"Combined features missing key: {key}")
                    return False
            
            # Check if video_ids has expected structure
            if not isinstance(combined_features['video_ids'], list):
                logger.error("video_ids should be a list")
                return False
            
            # Check if train and test sets have samples
            if len(combined_features['trainVids']) == 0:
                logger.error("trainVids is empty")
                return False
            if len(combined_features['test_vids']) == 0:
                logger.error("test_vids is empty")
                return False
            
            logger.info("Combined features validation passed")
            logger.info(f"Total samples: {len(combined_features['video_ids'])}")
            logger.info(f"Train samples: {len(combined_features['trainVids'])}")
            logger.info(f"Test samples: {len(combined_features['test_vids'])}")
            
            return True
            
        except Exception as e:
            logger.error(f"Combined features validation failed: {str(e)}")
            return False
    
    def validate_all(self, audio_features=None, visual_features=None, 
                     text_features=None, combined_features=None):
        """
        Validate all feature types
        
        Args:
            audio_features (dict): Audio features dictionary
            visual_features (dict): Visual features dictionary
            text_features (dict): Text features dictionary
            combined_features (dict): Combined features dictionary
            
        Returns:
            bool: True if all validations passed, False otherwise
        """
        logger.info("Starting full feature validation...")
        
        results = []
        
        if audio_features is not None:
            results.append(self.validate_audio_features(audio_features))
        if visual_features is not None:
            results.append(self.validate_visual_features(visual_features))
        if text_features is not None:
            results.append(self.validate_text_features(text_features))
        if combined_features is not None:
            results.append(self.validate_combined_features(combined_features))
        
        if not results:
            logger.warning("No features to validate")
            return True
        
        all_valid = all(results)
        if all_valid:
            logger.info("All feature validations passed!")
        else:
            logger.error("Some feature validations failed!")
        
        return all_valid
