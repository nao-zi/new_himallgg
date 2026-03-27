import os


class IEMOCAPConfig:
    """
    Configuration class for IEMOCAP feature extraction
    
    This class holds all the parameters needed for extracting features from IEMOCAP dataset.
    """
    
    def __init__(self, iemocap_raw_path, output_dir):
        """
        Initialize configuration with required paths
        
        Args:
            iemocap_raw_path (str): Path to IEMOCAP raw data directory
            output_dir (str): Path to output directory for extracted features
        """
        # Core paths
        self.iemocap_raw_path = iemocap_raw_path
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Subdirectory paths for each session
        self.sessions = [f'Session{i}' for i in range(1, 6)]
        
        # Audio configuration
        self.audio = {
            'sample_rate': 16000,
            'n_mfcc': 13,
            'n_fft': 512,
            'hop_length': 160,
            'win_length': 320,
            'n_mels': 40,
            'fmin': 0,
            'fmax': 8000
        }
        
        # Visual configuration
        self.visual = {
            'face_detection_scale': 1.1,
            'face_detection_min_neighbors': 5,
            'face_detection_min_size': (30, 30),
            'frame_sample_rate': 10,  # frames per second
            'feature_dim': 342  # VGG-Face feature dimension
        }
        
        # Text configuration
        self.text = {
            'model_name': 'D:/Code_project/Emotion/roberta-large',
            'max_length': 128,
            'batch_size': 32,
            'device': 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'
        }
        
        # Output file names
        self.output_files = {
            'audio_features': os.path.join(output_dir, 'iemocap_audio_features.pkl'),
            'visual_features': os.path.join(output_dir, 'iemocap_visual_features.pkl'),
            'text_features': os.path.join(output_dir, 'iemocap_text_features.pkl'),
            'combined_features': os.path.join(output_dir, 'IEMOCAP_features1.pkl'),
            'roberta_features': os.path.join(output_dir, 'iemocap_features_roberta.pkl')
        }
        
        # Label mapping for IEMOCAP emotions
        self.emotion_mapping = {
            'neu': 0,  # neutral
            'hap': 1,  # happy
            'ang': 2,  # angry
            'sad': 3,  # sad
            'exc': 4,  # excited
            'fru': 5   # frustrated
        }
        
        # Speaker mapping
        self.speaker_mapping = {
            'M': 0,  # male
            'F': 1   # female
        }
        
    def __str__(self):
        """Return string representation of configuration"""
        return f"IEMOCAPConfig(\n" + \
               f"  iemocap_raw_path: {self.iemocap_raw_path}\n" + \
               f"  output_dir: {self.output_dir}\n" + \
               f"  sessions: {self.sessions}\n" + \
               f"  audio_config: {self.audio}\n" + \
               f"  visual_config: {self.visual}\n" + \
               f"  text_config: {self.text}\n" + \
               f"  output_files: {self.output_files.keys()}\n" + \
               f")"
