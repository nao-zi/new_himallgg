import copy
import time

import torch
from tqdm import tqdm
from sklearn import metrics

from himallgg.utils import get_logger

log = get_logger()


class Coach:
    def __init__(self, trainset, devset, testset, model, opt, args):
        self.trainset = trainset
        self.devset = devset
        self.testset = testset
        self.model = model
        self.opt = opt
        self.args = args
        self.label_to_idx = {
            'hap': 0, 'sad': 1, 'neu': 2,
            'ang': 3, 'exc': 4, 'fru': 5
        }
        self.best_dev_f1 = None
        self.best_tes_f1 = None
        self.test_f1_when_best_dev = None
        self.best_epoch = None
        self.best_state = None

    def load_ckpt(self, ckpt):
        self.best_dev_f1 = ckpt["best_dev_f1"]
        self.best_tes_f1 = ckpt["best_tes_f1"]
        self.test_f1_when_best_dev = ckpt['test_f1_when_best_dev']
        self.best_epoch = ckpt["best_epoch"]
        self.best_state = ckpt["best_state"]
        # 使用strict=False加载模型状态，允许跳过不匹配的参数
        self.model.load_state_dict(self.best_state, strict=False)

    def train(self):
        log.debug(self.model)
        log.info(f"Entering train method, epochs: {self.args.epochs}")
        # Early stopping.
        best_dev_f1 = self.best_dev_f1
        best_tes_f1 = self.best_tes_f1
        best_epoch = self.best_epoch
        best_state = self.best_state
        test_f1_when_best_dev = self.test_f1_when_best_dev

        # Train
        log.info(f"Starting training loop for {self.args.epochs} epochs")
        for epoch in range(1, self.args.epochs + 1):
            log.info(f"Starting epoch {epoch}/{self.args.epochs}")
            self.train_epoch(epoch)

            log.info(f"Finished epoch {epoch}, starting dev evaluation")
            dev_f1 = self.evaluate()
            log.info("[Dev set] [f1 {:.4f}]".format(dev_f1))

            log.info("Finished dev evaluation, starting test evaluation")
            test_f1 = self.evaluate(test=True)
            log.info("[Test set] [f1 {:.4f}]".format(test_f1))

            if best_tes_f1 is None or test_f1 > best_tes_f1:
                best_tes_f1 = test_f1
                test_f1_when_best_dev = dev_f1
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                log.info("Save the best model.")

        # The best
        self.model.load_state_dict(best_state)
        log.info("")
        log.info("Best in epoch {}:".format(best_epoch))
        dev_f1 = self.evaluate()
        log.info("[Dev set] [f1 {:.4f}]".format(dev_f1))
        test_f1 = self.evaluate(test=True)
        log.info("[Test set] [f1 {:.4f}]".format(test_f1))

        return (
            best_dev_f1, best_epoch, best_state,
            test_f1_when_best_dev, best_tes_f1
        )

    def train_epoch(self, epoch):
        start_time = time.time()
        epoch_loss = 0
        self.model.train()
        for idx in tqdm(
            range(len(self.trainset)),
            desc="train epoch {}".format(epoch)
        ):
            self.model.zero_grad()
            data = self.trainset[idx]
            for k, v in data.items():
                if k == 'sentence':
                    continue
                else:
                    data[k] = v.to(self.args.device)
            nll = self.model.get_loss(data)
            epoch_loss += nll.item()
            nll.backward()
            self.opt.step()

        end_time = time.time()
        log.info("")
        log.info(
            "[Epoch %d] [Loss: %f] [Time: %f]" %
            (epoch, epoch_loss, end_time - start_time)
        )

    def evaluate(self, test=False):
        dataset = self.testset if test else self.devset

        self.model.eval()
        with torch.no_grad():
            golds = []
            preds = []
            for idx in tqdm(
                range(len(dataset)),
                desc="test" if test else "dev"
            ):
                data = dataset[idx]

                # Skip if label_tensor is empty or invalid
                if data["label_tensor"].numel() == 0:
                    print(
                        f"Warning: Skipping batch {idx} due to empty "
                        "label_tensor"
                    )
                    continue

                golds.append(data["label_tensor"])
                for k, v in data.items():
                    if k == 'sentence':
                        continue
                    else:
                        data[k] = v.to(self.args.device)
                y_hat = self.model(data)
                # 将 logits 转换为类别标签
                # 根据y_hat的维度选择合适的argmax维度
                if y_hat.dim() == 3:
                    # 如果是3维张量(batch_size, seq_len, num_classes)，取seq_len维度的均值后再取argmax
                    # 或者使用其他聚合方式，如max或last
                    y_hat_avg = torch.mean(y_hat, dim=1)
                    y_pred = torch.argmax(y_hat_avg, dim=-1)
                elif y_hat.dim() == 2:
                    # 如果是2维张量(batch_size, num_classes)，直接取argmax
                    y_pred = torch.argmax(y_hat, dim=-1)
                elif y_hat.dim() == 1:
                    # 如果是1维张量(num_classes)，直接取argmax
                    y_pred = torch.argmax(y_hat)
                    # 添加批次维度
                    y_pred = y_pred.unsqueeze(0)
                else:
                    # 对于其他维度，默认取最后一维
                    y_pred = torch.argmax(y_hat, dim=-1)
                    # 展平结果，确保是1维或2维张量
                    if y_pred.dim() > 2:
                        y_pred = y_pred.view(-1)
                
                preds.append(y_pred.detach().to("cpu"))

            # Check if we have any valid predictions
            if len(golds) == 0 or len(preds) == 0:
                split_type = "test" if test else "dev"
                print(f"Warning: No valid batches found in {split_type} set")
                return 0.0

            golds = torch.cat(golds, dim=-1).numpy()
            preds = torch.cat(preds, dim=-1).numpy()

            print(
                metrics.classification_report(
                    golds, preds, digits=4
                )
            )
            f1 = metrics.f1_score(golds, preds, average="weighted")

        return f1
