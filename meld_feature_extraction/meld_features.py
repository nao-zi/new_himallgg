import argparse
import logging
import os
import subprocess
import sys

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


def run_command(cmd, description):
    """
    运行命令并显示进度
    
    Args:
        cmd: 命令列表
        description: 命令描述
        
    Returns:
        bool: 命令执行是否成功
    """
    log.info("\n" + "="*60)
    log.info(f"Running: {description}")
    log.info("="*60)
    log.info(f"Command: {' '.join(cmd)}")
    log.info("="*60)
    
    try:
        # 使用check=True自动抛出异常
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                      bufsize=1, universal_newlines=True)
        log.info(f"\n[OK] {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        log.error(f"[X] Error running {description}:")
        log.error(f"Return code: {e.returncode}")
        log.error(f"Error output: {e.stderr}")
        return False
    except KeyboardInterrupt:
        log.warning(f"\n[!] {description} interrupted by user")
        return False
    except Exception as e:
        log.error(f"[X] Unexpected error running {description}: {e}")
        return False


def main(args):
    meld_raw_path = args.meld_raw_path
    output_dir = args.output_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    train_csv = os.path.join(meld_raw_path, "train", "train_sent_emo.csv")
    dev_csv = os.path.join(meld_raw_path, "dev_sent_emo.csv")
    test_csv = os.path.join(meld_raw_path, "test_sent_emo.csv")
    
    train_video_dir = os.path.join(meld_raw_path, "train", "train_splits")
    dev_video_dir = os.path.join(meld_raw_path, "dev", "dev_splits_complete")
    test_video_dir = os.path.join(meld_raw_path, "test", "output_repeated_splits_test")
    
    audio_features_path = os.path.join(output_dir, "audio_features.pkl")
    visual_features_path = os.path.join(output_dir, "visual_features.pkl")
    meld_features1_path = os.path.join(output_dir, "MELD_features1.pkl")
    dev_audio_features_path = os.path.join(output_dir, "dev_audio_features.pkl")
    dev_visual_features_path = os.path.join(output_dir, "dev_visual_features.pkl")
    # 使用更明确的命名，包含模型类型
    roberta_features_path = os.path.join(output_dir, "meld_features_roberta_large.pkl")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    python_cmd = sys.executable
    
    steps = [
        {
            "name": "Extract audio features from train set",
            "cmd": [python_cmd, os.path.join(script_dir, "extract_audio_features.py"), 
                    "--csv_path", train_csv,
                    "--video_dir", train_video_dir,
                    "--output_path", audio_features_path]
        },
        {
            "name": "Extract visual features from train set",
            "cmd": [python_cmd, os.path.join(script_dir, "extract_visual_features.py"),
                    "--csv_path", train_csv,
                    "--video_dir", train_video_dir,
                    "--output_path", visual_features_path]
        }
    ]
    
    steps.append({
        "name": "Extract video text features from train set",
        "cmd": [python_cmd, os.path.join(script_dir, "extract_video_text_features.py"), 
                "--csv_path", train_csv,
                "--video_dir", train_video_dir,
                "--output_path", roberta_features_path]
    })
    
    steps.append({
        "name": "Create MELD_features1.pkl",
        "cmd": [python_cmd, os.path.join(script_dir, "create_meld_features1.py"),
                "--csv_path", train_csv,
                "--audio_features_path", audio_features_path,
                "--visual_features_path", visual_features_path,
                "--output_path", meld_features1_path]
    })
    
    log.info("\n" + "="*60)
    log.info("MELD Dataset Feature Extraction Pipeline")
    log.info("="*60)
    log.info(f"MELD Raw Path: {meld_raw_path}")
    log.info(f"Output Directory: {output_dir}")
    log.info(f"Total Steps: {len(steps)}")
    log.info("="*60 + "\n")
    
    # 检查已存在的文件
    existing_files = {}
    if os.path.exists(audio_features_path):
        file_size = os.path.getsize(audio_features_path) / (1024 * 1024)
        existing_files["train_audio"] = f"audio_features.pkl ({file_size:.2f} MB)"
    if os.path.exists(visual_features_path):
        file_size = os.path.getsize(visual_features_path) / (1024 * 1024)
        existing_files["train_visual"] = f"visual_features.pkl ({file_size:.2f} MB)"
    if os.path.exists(dev_audio_features_path):
        file_size = os.path.getsize(dev_audio_features_path) / (1024 * 1024)
        existing_files["dev_audio"] = f"dev_audio_features.pkl ({file_size:.2f} MB)"
    if os.path.exists(dev_visual_features_path):
        file_size = os.path.getsize(dev_visual_features_path) / (1024 * 1024)
        existing_files["dev_visual"] = f"dev_visual_features.pkl ({file_size:.2f} MB)"
    if os.path.exists(roberta_features_path):
        file_size = os.path.getsize(roberta_features_path) / (1024 * 1024)
        existing_files["roberta"] = f"meld_features_roberta_onlylasthidden.pkl ({file_size:.2f} MB)"
    if os.path.exists(meld_features1_path):
        file_size = os.path.getsize(meld_features1_path) / (1024 * 1024)
        existing_files["meld_features1"] = f"MELD_features1.pkl ({file_size:.2f} MB)"
    
    if existing_files:
        log.warning("\n[!] Found existing files:")
        for file_type, file_info in existing_files.items():
            log.warning(f"  {file_info}")
        log.warning("")
    
    success_count = 0
    skipped_count = 0
    
    for i, step in enumerate(steps, 1):
        # 检查步骤是否已经完成
        step_completed = False
        step_name = step['name']
        
        # Train audio features
        if ("train" in step_name and "audio" in step_name and 
            os.path.exists(audio_features_path)):
            log.info(f"\n[=] Step {i}/{len(steps)}: {step_name} - SKIPPED \
(file already exists)")
            skipped_count += 1
            step_completed = True

        # Train visual features
        if ("train" in step_name and "visual" in step_name and
                os.path.exists(visual_features_path)):
            log.info(f"\n[=] Step {i}/{len(steps)}: {step_name} - SKIPPED \
(file already exists)")
            skipped_count += 1
            step_completed = True

        # Dev audio features
        if ("dev" in step_name and "audio" in step_name and
                os.path.exists(dev_audio_features_path)):
            log.info(f"\n[=] Step {i}/{len(steps)}: {step_name} - SKIPPED \
(file already exists)")
            skipped_count += 1
            step_completed = True

        # Dev visual features
        if ("dev" in step_name and "visual" in step_name and
                os.path.exists(dev_visual_features_path)):
            log.info(f"\n[=] Step {i}/{len(steps)}: {step_name} - SKIPPED \
(file already exists)")
            skipped_count += 1
            step_completed = True

        # RoBERTa text features
        if "text" in step_name and os.path.exists(roberta_features_path):
            log.info(f"\n[=] Step {i}/{len(steps)}: {step_name} - SKIPPED \
(file already exists)")
            skipped_count += 1
            step_completed = True

        # MELD_features1.pkl
        if "MELD_features1" in step_name and \
                os.path.exists(meld_features1_path):
            log.info(f"\n[=] Step {i}/{len(steps)}: {step_name} - SKIPPED \
(file already exists)")
            skipped_count += 1
            step_completed = True

        # 如果步骤未完成，则运行
        if not step_completed:
            cmd_desc = f"Step {i}/{len(steps)}: {step['name']}"
            if run_command(step["cmd"], cmd_desc):
                success_count += 1
            else:
                log.error(f"\n[X] Step {i} failed.")
                fail_step = success_count + skipped_count + 1
                log.error(f"\n[X] Pipeline failed at step {fail_step}")
                break

    log.info("\n" + "="*60)
    log.info(f"Pipeline completed: {success_count}/{len(steps)} steps successful, \
{skipped_count} steps skipped")
    log.info("="*60)

    log.info("\nOutput files:")
    log.info(f"  - {audio_features_path}")
    log.info(f"  - {visual_features_path}")
    if os.path.exists(dev_audio_features_path):
        log.info(f"  - {dev_audio_features_path}")
    if os.path.exists(dev_visual_features_path):
        log.info(f"  - {dev_visual_features_path}")
    if os.path.exists(roberta_features_path):
        log.info(f"  - {roberta_features_path}")
    log.info(f"  - {meld_features1_path}")

    if success_count + skipped_count == len(steps):
        log.info("\n[OK] All steps completed successfully!")
    else:
        fail_step = success_count + skipped_count + 1
        log.error(f"\n[X] Pipeline failed at step {fail_step}")

    sys.exit(0 if success_count + skipped_count == len(steps) else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Complete MELD dataset feature extraction pipeline")
    parser.add_argument("--meld_raw_path", type=str, required=True,
                        help="Path to MELD.Raw directory")
    parser.add_argument("--output_dir", type=str, default="./data/meld",
                        help="Path to output directory (default: ./data/meld)")

    args = parser.parse_args()

    main(args)
