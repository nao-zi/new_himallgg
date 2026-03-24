import argparse
import logging
import os

import torch

import himallgg

# 设置日志级别，默认为INFO，可通过命令行参数调整
log = himallgg.utils.get_logger(level=logging.INFO)


def main(args):
    himallgg.utils.set_seed(args.seed)

    # 自动检测设备：优先使用GPU
    if args.device == 'auto':
        if torch.cuda.is_available():
            args.device = 'cuda'
            log.info("CUDA is available, using GPU")
        else:
            args.device = 'cpu'
            log.info("CUDA is not available, using CPU")
    elif args.device == 'cuda' and not torch.cuda.is_available():
        log.warning("CUDA is not available, falling back to CPU")
        args.device = 'cpu'

    # load data
    log.debug("Loading data from '%s'." % args.data)
    data = himallgg.utils.load_pkl(args.data)
    log.info("Loaded data.")

    # Determine dataset type from data path
    if 'iemocap' in args.data.lower():
        dataset_type = 'iemocap'
        model_file = "./save/IEMOCAP/modeltav.pt"
    elif 'meld' in args.data.lower():
        dataset_type = 'meld'
        model_file = "./save/MELD/modeltav.pt"
    else:
        raise ValueError(f"Unknown dataset type from data path: {args.data}")

    # 创建保存目录
    os.makedirs(os.path.dirname(model_file), exist_ok=True)

    log.info(f"Using dataset: {dataset_type}")
    log.info(f"Model file: {model_file}")

    trainset = himallgg.Dataset(data["train"], args.batch_size)
    devset = himallgg.Dataset(data["dev"], args.batch_size)
    testset = himallgg.Dataset(data["test"], args.batch_size)
    log.debug("Building model...")
    model = himallgg.LGGCN(args).to(args.device)
    opt = himallgg.Optim(
        args.learning_rate, 
        args.max_grad_value, 
        args.weight_decay
    )
    opt.set_parameters(model.parameters(), args.optimizer)

    coach = himallgg.Coach(trainset, devset, testset, model, opt, args)

    # 模型加载逻辑：优先使用指定的预训练模型路径
    pretrained_path = args.pretrained_model if args.pretrained_model else model_file
    
    if args.from_begin or args.pretrained_model:
        if os.path.exists(pretrained_path):
            try:
                log.info(f"Loading checkpoint from {pretrained_path}...")
                # 使用map_location自动处理设备映射
                ckpt = torch.load(
                    pretrained_path, 
                    map_location=torch.device(args.device)
                )

                # 选择性加载参数，跳过不匹配的参数
                model_state = model.state_dict()
                checkpoint_state = ckpt['best_state']

                # 找出匹配的参数
                matched_state = {}
                skipped_state = []

                for name, param in checkpoint_state.items():
                    if name in model_state:
                        if param.size() == model_state[name].size():
                            matched_state[name] = param
                        else:
                            skipped_state.append(
                                f"{name}: checkpoint shape {param.size()}, "
                                f"model shape {model_state[name].size()}"
                            )
                    else:
                        skipped_state.append(f"{name}: not found in model")

                # 加载匹配的参数
                if matched_state:
                    model_state.update(matched_state)
                    model.load_state_dict(model_state, strict=False)
                    log.info(
                        f"Successfully loaded {len(matched_state)} "
                        f"matched parameters from checkpoint"
                    )

                    if skipped_state:
                        log.warning(
                            f"Skipped {len(skipped_state)} "
                            f"mismatched parameters:"
                        )
                        for msg in skipped_state[:5]:  # 只显示前5个不匹配的参数
                            log.warning(f"  - {msg}")
                        if len(skipped_state) > 5:
                            log.warning(
                                f"  - ... and {len(skipped_state) - 5} more"
                            )

                    # 手动设置coach的属性，避免调用coach.load_ckpt重新加载模型状态
                    coach.best_dev_f1 = ckpt["best_dev_f1"]
                    coach.best_tes_f1 = ckpt["best_tes_f1"]
                    coach.test_f1_when_best_dev = ckpt['test_f1_when_best_dev']
                    coach.best_epoch = ckpt["best_epoch"]
                    coach.best_state = model.state_dict()  # 使用当前已加载的模型状态
                else:
                    log.warning(
                        "No matched parameters found, training from scratch"
                    )
                    raise RuntimeError("No matched parameters")

                log.info(
                    f"Successfully loaded checkpoint from {model_file}"
                )
            except RuntimeError as e:
                log.warning(
                    f"Failed to load checkpoint due to RuntimeError: {e}"
                )
                log.info("Training from scratch.")
            except Exception as e:
                log.warning(
                    f"Failed to load checkpoint due to unexpected error: {e}"
                )
                log.info("Training from scratch.")
        else:
            log.warning(
                f"Checkpoint file not found: {model_file}. "
                f"Training from scratch."
            )

    # Train.
    log.info("Start training...")
    log.info(f"Training for {args.epochs} epochs")
    log.info(f"Trainset size: {len(trainset)} batches")
    log.info(f"Devset size: {len(devset)} batches")
    log.info(f"Testset size: {len(testset)} batches")
    ret = coach.train()

    # Save.
    checkpoint = {
        "best_dev_f1": ret[0],
        "best_tes_f1": ret[4],
        "test_f1_when_best_dev": ret[3],
        "best_epoch": ret[1],
        "best_state": ret[2]
    }
    torch.save(checkpoint, model_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train.py")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to data")

    # Training parameters
    parser.add_argument("--from_begin", action="store_true",
                        help="Training from begin.")
    parser.add_argument("--pretrained_model", type=str, default="",
                        help="Path to pretrained model checkpoint.")
    parser.add_argument("--device", type=str, default="auto",
                        help="Computing device. Use 'auto' to automatically detect GPU.")
    parser.add_argument("--epochs", default=1, type=int,
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", default=32, type=int,
                        help="Batch size.")
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["sgd", "rmsprop", "adam"],
                        help="Name of optimizer.")
    parser.add_argument("--learning_rate", type=float, default=0.0003,
                        help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1e-8,
                        help="Weight decay.")
    parser.add_argument("--max_grad_value", default=-1, type=float,
                        help="If gradient norm exceeds this, "
                        "normalize to have norm equal to max_grad_norm")
    parser.add_argument("--drop_rate", type=float, default=0.4,
                        help="Dropout rate.")

    # Model parameters
    parser.add_argument("--wp", type=int, default=-10,
                        help="Past context window size. "
                        "Set wp to -1 to use all the past context.")
    parser.add_argument("--wf", type=int, default=-10,
                        help="Future context window size. "
                        "Set wp to -1 to use all the future context.")
    parser.add_argument("--n_speakers", type=int, default=2,
                        help="Number of speakers.")
    parser.add_argument("--hidden_size", type=int, default=100,
                        help="Hidden size of two layer GCN.")
    parser.add_argument("--rnn", type=str, default="lstm",
                        choices=["lstm", "gru"], help="Type of RNN cell.")
    parser.add_argument("--class_weight", action="store_false",
                        help="Use class weights in nll loss.")

    # others
    parser.add_argument("--seed", type=int, default=24,
                        help="Random seed.")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=[
                            "DEBUG", "INFO", "WARNING", 
                            "ERROR", "CRITICAL"
                        ],
                        help="Logging level.")

    args = parser.parse_args()

    # 动态调整日志级别
    numeric_level = getattr(logging, args.log_level.upper(), None)
    logging.getLogger().setLevel(numeric_level)
    log = himallgg.utils.get_logger(level=numeric_level)
    log.debug(args)

    main(args)
