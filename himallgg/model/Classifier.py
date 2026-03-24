import torch
import torch.nn as nn


class Classifier(nn.Module):
    """
    分类器模块，用于将编码后的特征映射到情感类别
    """
    def __init__(self, input_size, hidden_size, output_size, args):
        super(Classifier, self).__init__()
        self.device = args.device
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(args.drop_rate)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.activation = nn.ReLU()

    def forward(self, x, y):
        """
        前向传播

        Args:
            x: 输入特征张量
            y: 真实标签

        Returns:
            loss: 计算得到的损失值
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.linear2(x)
        loss = nn.CrossEntropyLoss()(logits, y)
        return loss

    def get_loss(self, x, y, lengths):
        """
        计算损失值

        Args:
            x: 输入特征张量 (total_nodes, hidden_size)
            y: 真实标签张量
            lengths: 序列长度列表

        Returns:
            loss: 计算得到的损失值
        """
        # 处理2D特征张量（来自GCN）
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.linear2(x)
        
        # 处理标签，确保维度匹配
        # 如果y是2D张量，展平为1D
        if y.dim() == 2:
            # 只保留有效长度内的标签
            y_flat = []
            start_idx = 0
            for seq_len in lengths:
                y_flat.append(y[start_idx:start_idx+seq_len])
                start_idx += seq_len
            y = torch.cat(y_flat, dim=0)
        
        # 计算损失
        loss = nn.CrossEntropyLoss()(logits, y)
        return loss

    def get_prob1(self, x, lengths):
        """
        获取分类概率

        Args:
            x: 输入特征张量
            lengths: 序列长度列表

        Returns:
            out: 分类概率
        """
        x = self.linear1(x)
        x = self.activation(x)
        logits = self.linear2(x)
        return logits
