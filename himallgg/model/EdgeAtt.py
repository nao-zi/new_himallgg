import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAtt(nn.Module):
    """
    边缘注意力模块，用于计算图中边的注意力权重
    """
    def __init__(self, hidden_size, args):
        super(EdgeAtt, self).__init__()
        self.device = args.device
        self.att = nn.Linear(hidden_size * 2, 1)
        self.att.weight.data.normal_(0, 0.02)
        self.att.bias.data.fill_(0)

    def forward(self, features, lengths, edge_ind):
        """
        前向传播

        Args:
            features: 节点特征张量，形状为 (batch_size, max_len, hidden_size)
            lengths: 序列长度张量
            edge_ind: 边缘索引列表

        Returns:
            att_score: 注意力分数，形状为 (batch_size, max_len, max_len)
        """
        batch_size, max_len, hidden_size = features.size()
        
        # 创建注意力计算所需的特征矩阵：将每个节点与其他节点配对
        # 展开特征为 (batch_size, max_len, 1, hidden_size)
        features_i = features.unsqueeze(2).expand(batch_size, max_len, max_len, hidden_size)
        # 展开特征为 (batch_size, 1, max_len, hidden_size)
        features_j = features.unsqueeze(1).expand(batch_size, max_len, max_len, hidden_size)
        # 拼接得到注意力输入：(batch_size, max_len, max_len, hidden_size * 2)
        inputs = torch.cat([features_i, features_j], dim=-1)
        
        # 计算注意力分数
        att_score = self.att(inputs).squeeze(-1)
        # 应用掩码，只保留有效边
        att_score = F.softmax(att_score, dim=-1)
        return att_score
