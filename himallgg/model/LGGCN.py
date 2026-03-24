import torch
import torch.nn as nn

from .ContextualEncoder import ContextualEncoder
from .EdgeAtt import EdgeAtt
from .GCN import GCN, SGCN
from .Classifier import Classifier
from .FaceEncoder import FaceEncoder
from .functions import batch_graphify
import himallgg
import torch.nn.functional as F
from .Fusion import clones, attention


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        """Take in model size and number of heads."""
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        """Implements Figure 2"""
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) "Concat" using a view and apply a final linear.
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)


class CrossModalAttention(nn.Module):
    def __init__(self, d_model):
        super(CrossModalAttention, self).__init__()
        self.d_model = d_model
        self.q_layer = nn.Linear(d_model, d_model)
        self.k_layer = nn.Linear(d_model, d_model)
        self.v_layer = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, y, mask=None):
        """
        x: [batch_size, seq_len_x, d_model]
        y: [batch_size, seq_len_y, d_model]
        mask: [batch_size, seq_len_x, seq_len_y]
        """
        q = self.q_layer(x)  # [batch_size, seq_len_x, d_model]
        k = self.k_layer(y)  # [batch_size, seq_len_y, d_model]
        v = self.v_layer(y)  # [batch_size, seq_len_y, d_model]

        # calculate attention scores
        attn_scores = torch.bmm(
            q, k.transpose(1, 2)
        )  # [batch_size, seq_len_x, seq_len_y]

        if mask is not None:
            attn_scores.masked_fill_(mask == 0, -1e9)

        attn_weights = F.softmax(
            attn_scores, dim=-1
        )  # [batch_size, seq_len_x, seq_len_y]

        # apply attention weights to values
        attn_output = torch.bmm(
            attn_weights, v
        )  # [batch_size, seq_len_x, d_model]

        # apply dropout and residual connection
        attn_output = self.dropout(attn_output)
        output = attn_output + x  # [batch_size, seq_len_x, d_model]

        return output


log = himallgg.utils.get_logger()


class LGGCN(nn.Module):
    """
    分层决策融合的局部-全局图神经网络，用于对话中的多模态情感识别

    该模型基于论文 "HiMul-LGG: A hierarchical decision fusion-based local-global graph
    neural network for multimodal emotion recognition in conversation"

    Args:
        args: 包含模型参数的命名空间对象
    """

    def __init__(self, args):
        super(LGGCN, self).__init__()
        # 特征维度定义
        u_dim = 1024  # 文本特征维度
        uA_dim = 1582  # 音频特征维度
        uV_dim = 342  # 视觉特征维度
        uF_dim = 1  # 面部图像通道数（灰度图像为1）

        # 模型参数
        g_dim = 160  # 图嵌入维度
        h1_dim = 100  # GCN第一层隐藏维度
        h2_dim = 100  # GCN第二层隐藏维度
        hc_dim = 100  # 分类器隐藏维度
        tag_size = 6  # 情感类别数量

        # 模型配置
        self.wp = args.wp  # 过去窗口大小
        self.wf = args.wf  # 未来窗口大小
        self.device = args.device  # 设备类型
        self.use_face = hasattr(args, 'use_face') and args.use_face  # 面部特征开关

        self.rnn = ContextualEncoder(u_dim, g_dim, args)
        self.rnn_A = ContextualEncoder(uA_dim, g_dim, args)
        self.rnn_V = ContextualEncoder(uV_dim, g_dim, args)

        if self.use_face:
            # 添加面部编码器
            self.rnn_F = FaceEncoder(
                input_dim=uF_dim, hidden_dim=g_dim,
                output_dim=g_dim, args=args
            )

        self.cross_attention = CrossModalAttention(g_dim)
        self.edge_att = EdgeAtt(g_dim, args)

        # 根据是否使用面部特征设置GCN输入维度
        if self.use_face:
            gcn_input_dim = g_dim * 4
        else:
            gcn_input_dim = g_dim * 3

        self.gcn = GCN(gcn_input_dim, h1_dim, h2_dim, args)
        self.edge_att_all = EdgeAtt(gcn_input_dim, args)

        # 根据是否使用面部特征设置分类器输入维度
        self.clf = Classifier(h2_dim + gcn_input_dim, hc_dim, tag_size, args)
        self.clf_T = Classifier(g_dim, hc_dim, tag_size, args)
        self.clf_A = Classifier(g_dim, hc_dim, tag_size, args)
        self.clf_V = Classifier(g_dim, hc_dim, tag_size, args)

        if self.use_face:
            self.clf_F = Classifier(
                g_dim, hc_dim, tag_size, args
            )  # 添加面部分类器

        self.gcn1 = SGCN(g_dim, h1_dim, g_dim, args)
        self.gcn2 = SGCN(g_dim, h1_dim, g_dim, args)
        self.gcn3 = SGCN(g_dim, h1_dim, g_dim, args)

        if self.use_face:
            self.gcn4 = SGCN(g_dim, h1_dim, g_dim, args)  # 添加面部GCN

        self.att = MultiHeadedAttention(10, g_dim)
        self.args = args

        edge_type_to_idx = {}
        for j in range(args.n_speakers):
            for k in range(args.n_speakers):
                edge_type_to_idx[str(j) + str(k) + '0'] = len(edge_type_to_idx)
                edge_type_to_idx[str(j) + str(k) + '1'] = len(edge_type_to_idx)
        self.edge_type_to_idx = edge_type_to_idx
        self.edge_type_to_idx1 = {'00': 0, '01': 1, '10': 2, '11': 3}

        log.debug(self.edge_type_to_idx)

    def tokenize(self, data):
        TEXT_length = max(data['text_len_tensor'].tolist())
        ad = []
        sd = []
        for paragraph in data['sentence']:
            for text in paragraph:
                tokened = self.tokenizer(text)
                input_ids = tokened['input_ids']
                mask = tokened['attention_mask']
                if len(input_ids) < TEXT_length:
                    pad_len = (TEXT_length - len(input_ids))
                    input_ids += [0] * pad_len
                    mask += [0] * pad_len
            ad.append(input_ids[:TEXT_length])
            sd.append(mask[:TEXT_length])
        return torch.tensor(ad), torch.tensor(sd)

    def get_rep(self, data):
        # 提取各模态特征
        node_features_T = self.rnn(
            data["text_len_tensor"], data["text_tensor"]
        )
        node_features_A = self.rnn_A(
            data["text_len_tensor"], data["audio_tensor"]
        )
        node_features_V = self.rnn_V(
            data["text_len_tensor"], data["visual_tensor"]
        )

        if self.use_face:
            # 添加面部特征提取
            node_features_F = self.rnn_F(
                data["face_tensor"]
            )
            # 更新节点特征拼接，包含面部特征
            node_features = torch.cat(
                (node_features_T, node_features_A,
                 node_features_V, node_features_F),
                2
            )
        else:
            # 只使用3个模态
            node_features = torch.cat(
                (node_features_T, node_features_A,
                 node_features_V),
                2
            )

        # 文本特征图
        (features_T, edge_index_T, edge_norm_T, edge_type_T,
         edge_index_lengths_T) = batch_graphify(
            node_features_T, data["text_len_tensor"],
            data["speaker_tensor"], self.wp, self.wf,
            self.edge_type_to_idx1, self.edge_att,
            self.device, include_direction=False
        )

        # 音频特征图
        (features_A, edge_index_A, edge_norm_A, edge_type_A,
         edge_index_lengths_A) = batch_graphify(
            node_features_A, data["text_len_tensor"],
            data["speaker_tensor"], self.wp, self.wf,
            self.edge_type_to_idx1, self.edge_att,
            self.device, include_direction=False
        )

        # 视觉特征图
        (features_V, edge_index_V, edge_norm_V, edge_type_V,
         edge_index_lengths_V) = batch_graphify(
            node_features_V, data["text_len_tensor"],
            data["speaker_tensor"], self.wp, self.wf,
            self.edge_type_to_idx1, self.edge_att,
            self.device, include_direction=False
        )

        if self.use_face:
            # 面部特征图
            (features_F, edge_index_F, edge_norm_F, edge_type_F,
             edge_index_lengths_F) = batch_graphify(
                node_features_F, data["text_len_tensor"],
                data["speaker_tensor"], self.wp, self.wf,
                self.edge_type_to_idx1, self.edge_att,
                self.device, include_direction=False
            )

        # 融合特征图
        (features, edge_index, edge_norm, edge_type,
         edge_index_lengths) = batch_graphify(
            node_features, data["text_len_tensor"],
            data["speaker_tensor"], self.wp, self.wf,
            self.edge_type_to_idx, self.edge_att_all,
            self.device, include_direction=True
        )

        # GCN处理各模态
        graph_out_T = self.gcn1(
            features_T, edge_index_T, edge_norm_T, edge_type_T
        )
        graph_out_A = self.gcn2(
            features_A, edge_index_A, edge_norm_A, edge_type_A
        )
        graph_out_V = self.gcn3(
            features_V, edge_index_V, edge_norm_V, edge_type_V
        )

        if self.use_face:
            # 面部GCN处理
            graph_out_F = self.gcn4(
                features_F, edge_index_F, edge_norm_F, edge_type_F
            )

        # 跨模态注意力处理
        fea1 = self.att(graph_out_A, graph_out_T, graph_out_A)
        fea2 = self.att(graph_out_V, graph_out_T, graph_out_V)

        if self.use_face:
            # 面部-文本注意力
            fea3 = self.att(graph_out_F, graph_out_T, graph_out_F)
            # 特征图拼接，包含面部特征
            features_graph = torch.cat([
                graph_out_T, fea1.squeeze(1),
                fea2.squeeze(1), fea3.squeeze(1)
            ], dim=-1)
        else:
            # 3模态特征拼接
            features_graph = torch.cat([
                graph_out_T, fea1.squeeze(1),
                fea2.squeeze(1)
            ], dim=-1)

        # 全局GCN处理
        graph_out = self.gcn(features_graph, edge_index, edge_norm, edge_type)

        # 返回结果
        if self.use_face:
            return (
                graph_out, features, graph_out_T,
                graph_out_A, graph_out_V, graph_out_F
            )
        else:
            return (
                graph_out, features, graph_out_T,
                graph_out_A, graph_out_V, None
            )

    def forward(self, data):
        """
        模型前向传播，生成情感预测结果

        Args:
            data: 包含多模态特征的字典，包括文本、音频、视觉等特征

        Returns:
            y_hat: 情感预测结果，形状为 (batch_size,)
        """
        # 获取各模态的特征表示
        (graph_out, features, graph_out_T,
         graph_out_A, graph_out_V, graph_out_F) = self.get_rep(data)

        # 计算各模态的分类分数
        self.clf(
            torch.cat([features, graph_out], dim=-1),
            data["label_tensor"]
        )
        score = self.clf.get_prob1(
            torch.cat([features, graph_out], dim=-1),
            data["text_len_tensor"]
        )
        score_T = self.clf_T.get_prob1(
            graph_out_T, data["text_len_tensor"]
        )
        score_A = self.clf_A.get_prob1(
            graph_out_A, data["text_len_tensor"]
        )
        score_V = self.clf_V.get_prob1(
            graph_out_V, data["text_len_tensor"]
        )

        # 融合评分
        if self.use_face and graph_out_F is not None:
            score_F = self.clf_F.get_prob1(
                graph_out_F, data["text_len_tensor"]
            )
            # 加权融合所有模态评分
            scores = (
                score + 0.6 * score_T + 0.15 * score_V +
                0.1 * score_A + 0.15 * score_F
            )
        else:
            # 加权融合3个模态评分
            scores = (
                score + 0.6 * score_T + 0.15 * score_V +
                0.1 * score_A
            )

        # 预测结果
        log_prob = F.log_softmax(scores, dim=-1)
        prob = torch.exp(log_prob)  # 转换为概率分布
        y_hat = torch.argmax(prob, dim=-1)

        return prob

    def get_loss(self, data):
        # 获取各模态的特征表示
        (graph_out, features, graph_out_T,
         graph_out_A, graph_out_V, graph_out_F) = self.get_rep(data)

        # 计算各模态损失
        loss = self.clf.get_loss(
            torch.cat([features, graph_out], dim=-1),
            data["label_tensor"], data["text_len_tensor"]
        )

        loss_T = self.clf_T.get_loss(
            graph_out_T, data["label_tensor"], data["text_len_tensor"]
        )
        loss_A = self.clf_A.get_loss(
            graph_out_A, data["label_tensor"], data["text_len_tensor"]
        )
        loss_V = self.clf_V.get_loss(
            graph_out_V, data["label_tensor"], data["text_len_tensor"]
        )

        # 融合损失
        if self.use_face and graph_out_F is not None:
            loss_F = self.clf_F.get_loss(
                graph_out_F, data["label_tensor"], data["text_len_tensor"]
            )
            # 加权融合所有模态损失
            return (
                loss + 0.6 * loss_T + 0.15 * loss_V +
                0.1 * loss_A + 0.15 * loss_F
            )
        else:
            # 加权融合3个模态损失
            return (
                loss + 0.6 * loss_T + 0.15 * loss_V +
                0.1 * loss_A
            )
