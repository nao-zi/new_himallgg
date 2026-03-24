import torch.nn as nn
import torch.nn.functional as F


class GCN(nn.Module):
    """
    图卷积网络，用于对图结构数据进行建模
    """
    def __init__(self, input_size, hidden_size1, hidden_size2, args):
        super(GCN, self).__init__()
        self.device = args.device
        self.gc1 = nn.Linear(input_size, hidden_size1)
        self.gc2 = nn.Linear(hidden_size1, hidden_size2)
        self.dropout = nn.Dropout(args.drop_rate)

    def forward(self, x, edge_index, edge_norm, edge_type):
        """
        前向传播

        Args:
            x: 节点特征张量
            edge_index: 边索引
            edge_norm: 边权重
            edge_type: 边类型

        Returns:
            x: 图卷积后的特征
        """
        x = F.relu(self.gc1(x))
        x = self.dropout(x)
        x = self.gc2(x)
        return x


class SGCN(nn.Module):
    """
    简化版图卷积网络，用于处理单个模态的图数据
    """
    def __init__(self, input_size, hidden_size1, hidden_size2, args):
        super(SGCN, self).__init__()
        self.device = args.device
        self.gc1 = nn.Linear(input_size, hidden_size1)
        self.gc2 = nn.Linear(hidden_size1, hidden_size2)
        self.dropout = nn.Dropout(args.drop_rate)

    def forward(self, x, edge_index, edge_norm, edge_type):
        """
        前向传播

        Args:
            x: 节点特征张量
            edge_index: 边索引
            edge_norm: 边权重
            edge_type: 边类型

        Returns:
            x: 图卷积后的特征
        """
        x = F.relu(self.gc1(x))
        x = self.dropout(x)
        x = self.gc2(x)
        return x
