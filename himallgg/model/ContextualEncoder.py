import torch
import torch.nn as nn


class ContextualEncoder(nn.Module):
    """
    上下文编码器，用于对不同模态的特征进行编码
    """
    def __init__(self, input_size, hidden_size, args):
        super(ContextualEncoder, self).__init__()
        self.device = args.device
        self.rnn = nn.GRU(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=1, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(args.drop_rate)
        self.linear = nn.Linear(hidden_size * 2, hidden_size)
        self.activation = nn.Tanh()

    def forward(self, lengths, features):
        """
        前向传播

        Args:
            lengths: 序列长度列表
            features: 输入特征张量

        Returns:
            out: 编码后的特征
        """
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        rnn_out, _ = self.rnn(packed)
        unpacked, _ = torch.nn.utils.rnn.pad_packed_sequence(
            rnn_out, batch_first=True
        )
        out = self.linear(unpacked)
        out = self.activation(out)
        out = self.dropout(out)
        return out
