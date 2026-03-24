import torch
from himallgg.model.LGGCN import LGGCN


class Prediction:
    """
    用于模型预测的类，处理输入数据并生成情感预测结果
    """
    def __init__(self, args):
        self.args = args
        self.model = LGGCN(args)
        self.model = self.model.to(args.device)

    def predict(self, data):
        """
        执行情感预测

        Args:
            data: 包含多模态特征的数据字典

        Returns:
            y_hat: 情感预测结果
        """
        self.model.eval()
        with torch.no_grad():
            y_hat = self.model(data)
        return y_hat
