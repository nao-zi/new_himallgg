import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math


def clones(module, N):
    """
    生成N个相同的模块副本

    Args:
        module: 要复制的模块
        N: 复制次数

    Returns:
        nn.ModuleList: 包含N个模块副本的列表
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def attention(query, key, value, mask=None, dropout=None):
    """
    计算注意力权重和输出

    Args:
        query: 查询张量
        key: 键张量
        value: 值张量
        mask: 掩码张量，用于遮挡无效位置
        dropout: dropout层

    Returns:
        output: 注意力输出
        p_attn: 注意力概率
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn
