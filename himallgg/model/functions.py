import torch

from himallgg.utils import get_logger

log = get_logger()


def batch_graphify(
    features, lengths, speaker_tensor, wp, wf,
    edge_type_to_idx, att_model, device, include_direction=False
):
    """
    构建图结构，根据include_direction参数控制是否包含方向信息

    Args:
        features: 节点特征张量
        lengths: 序列长度张量
        speaker_tensor: 说话者张量
        wp: 过去窗口大小
        wf: 未来窗口大小
        edge_type_to_idx: 边缘类型到索引的映射
        att_model: 注意力模型
        device: 设备类型
        include_direction: 是否在边缘类型中包含方向信息

    Returns:
        node_features: 节点特征
        edge_index: 边缘索引
        edge_norm: 边缘权重
        edge_type: 边缘类型
        edge_index_lengths: 每个样本的边缘数量
    """
    node_features, edge_index, edge_norm, edge_type = [], [], [], []
    batch_size = features.size(0)
    length_sum = 0
    edge_ind = []
    edge_index_lengths = []

    for j in range(batch_size):
        edge_ind.append(edge_perms(lengths[j].cpu().item(), wp, wf))

    edge_weights = att_model(features, lengths, edge_ind)

    for j in range(batch_size):
        cur_len = lengths[j].item()
        node_features.append(features[j, :cur_len, :])
        perms = edge_perms(cur_len, wp, wf)

        # 计算权限记录
        perms_rec = []
        for item in perms:
            perms_rec.append((item[0] + length_sum, item[1] + length_sum))

        length_sum += cur_len
        edge_index_lengths.append(len(perms))

        for item, item_rec in zip(perms, perms_rec):
            edge_index.append(torch.tensor([item_rec[0], item_rec[1]]))
            edge_norm.append(edge_weights[j][item[0], item[1]])

            speaker1 = speaker_tensor[j, item[0]].item()
            speaker2 = speaker_tensor[j, item[1]].item()

            if include_direction:
                # 包含方向信息
                direction = '0' if item[0] < item[1] else '1'
                edge_type_str = f"{speaker1}{speaker2}{direction}"
                edge_type.append(edge_type_to_idx[edge_type_str])
            else:
                # 不包含方向信息
                edge_type_str = f"{speaker1}{speaker2}"
                edge_type.append(edge_type_to_idx[edge_type_str])

    node_features = torch.cat(node_features, dim=0).to(device)

    # 处理 edge_index 为空的情况
    if len(edge_index) == 0:
        # 创建一个空的 edge_index 张量
        edge_index = torch.empty(2, 0, dtype=torch.long).to(device)
        edge_norm = torch.empty(0, dtype=torch.float).to(device)
        edge_type = torch.empty(0, dtype=torch.long).to(device)
    else:
        edge_index = torch.stack(edge_index).t().contiguous().to(device)
        edge_norm = torch.stack(edge_norm).to(device)
        edge_type = torch.tensor(edge_type).long().to(device)

    edge_index_lengths = torch.tensor(edge_index_lengths).long().to(device)

    return node_features, edge_index, edge_norm, edge_type, edge_index_lengths


def edge_perms(length, window_past, window_future):
    """
    构建图的边，考虑过去和未来窗口

    Args:
        length: 图的长度（utterance数量）
        window_past: 过去窗口大小
        window_future: 未来窗口大小

    Returns:
        list of tuples: 边的列表，每个边表示为 (vertex(int), neighbor(int))

    优化：使用列表替代集合，减少集合操作开销
    """
    all_perms = []
    seen = set()

    for j in range(length):
        # 计算当前节点的有效邻居范围
        if window_past == -1 and window_future == -1:
            start = 0
            end = length
        elif window_past == -1:  # 使用所有过去的上下文
            start = 0
            end = min(length, j + window_future + 1)
        elif window_future == -1:  # 使用所有未来的上下文
            start = max(0, j - window_past)
            end = length
        else:
            start = max(0, j - window_past)
            end = min(length, j + window_future + 1)

        # 生成当前节点的邻居边
        for item in range(start, end):
            edge = (j, item)
            if edge not in seen:
                seen.add(edge)
                all_perms.append(edge)

    return all_perms
