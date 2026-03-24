import argparse
import os
from .extractor import IEMOCAPFeatureExtractor
from .config import IEMOCAPConfig
from .utils import logger


def main():
    """
    Main entry point for IEMOCAP feature extraction
    """
    parser = argparse.ArgumentParser(description='IEMOCAP Feature Extraction Module')
    
    parser.add_argument('--iemocap_raw_path', type=str, required=True,
                        help='Path to IEMOCAP raw data directory')
    
    parser.add_argument('--output_dir', type=str, default='./data/iemocap',
                        help='Path to output directory for extracted features')
    
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Audio sample rate')
    
    parser.add_argument('--n_mfcc', type=int, default=13,
                        help='Number of MFCC coefficients')
    
    parser.add_argument('--model_name', type=str, default='roberta-base',
                        help='RoBERTa model name')
    
    parser.add_argument('--device', type=str, default='cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu',
                        help='Device to use for RoBERTa feature extraction')
    
    args = parser.parse_args()
    
    # Setup logger
    logger.info("Initializing IEMOCAP Feature Extractor")
    logger.info(f"Using device: {args.device}")
    logger.info(f"Output directory: {args.output_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize configuration
    config = IEMOCAPConfig(
        iemocap_raw_path=args.iemocap_raw_path,
        output_dir=args.output_dir
    )
    
    # Override configuration with command line arguments
    config.audio['sample_rate'] = args.sample_rate
    config.audio['n_mfcc'] = args.n_mfcc
    config.text['model_name'] = args.model_name
    config.text['device'] = args.device
    
    # Initialize extractor
    extractor = IEMOCAPFeatureExtractor(config)
    
    # Run extraction pipeline
    success = extractor.run()
    
    if success:
        logger.info("Feature extraction completed successfully!")
        logger.info(f"Output files:")
        for key, path in config.output_files.items():
            logger.info(f"  {key}: {path}")
    else:
        logger.error("Feature extraction failed!")
        exit(1)


if __name__ == '__main__':
    main()
