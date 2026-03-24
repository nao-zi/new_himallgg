import math
import random
import torch
import numpy as np


class Dataset:
    def __init__(self, samples, batch_size):
        self.samples = samples
        self.batch_size = batch_size
        self.num_batches = math.ceil(len(self.samples) / batch_size)
        self.speaker_to_idx = {'M': 0, 'F': 1}
        # 初始化所有特征处理组件为None
        self.text_mean = None
        self.text_std = None
        self.audio_mean = None
        self.audio_std = None
        self.visual_mean = None
        self.visual_std = None
        self.face_mean = None
        self.face_std = None
        self.text_pca = None
        self.audio_pca = None
        self.visual_pca = None
        self.face_pca = None
        self.text_top_indices = None
        self.audio_top_indices = None
        self.visual_top_indices = None
        self.face_top_indices = None
        self.text_variance = None
        self.audio_variance = None
        self.visual_variance = None
        self.face_variance = None

    def __len__(self):
        return self.num_batches

    def __getitem__(self, index):
        batch = self.raw_batch(index)
        return self.padding(batch)

    def raw_batch(self, index):
        assert index < self.num_batches, \
            f"batch_idx {index} > {self.num_batches}"
        batch = self.samples[
            index * self.batch_size:(index + 1) * self.batch_size
        ]

        return batch

    def normalize_feature(self, feature, mean, std):
        """对特征进行归一化处理"""
        if mean is None or std is None:
            return feature
        return (feature - mean) / std

    def apply_pca(self, feature, pca):
        """应用PCA降维，确保只处理2维数组"""
        if pca is None:
            return feature

        # 确保特征是2维的
        if feature.ndim > 2:
            # 对于3维特征，取最后一维的平均值（简单处理）
            feature = np.mean(feature, axis=1)
        elif feature.ndim == 1:
            # 对于1维特征，扩展为2维
            feature = feature.reshape(1, -1)

        # 归一化
        mean = np.mean(feature, axis=0, keepdims=True)
        std = np.std(feature, axis=0, keepdims=True)
        std[std == 0] = 1.0
        feature_norm = (feature - mean) / std

        # 应用PCA变换
        try:
            return pca.transform(feature_norm)
        except Exception as e:
            print(f"Warning: PCA transform failed: {e}")
            return feature

    def apply_feature_selection(self, feature, top_indices):
        """应用特征选择"""
        if top_indices is None:
            return feature
        return feature[..., top_indices]

    def padding(self, samples):
        batch_size = len(samples)
        if batch_size == 0:
            return {
                "text_len_tensor": torch.tensor([], dtype=torch.long),
                "text_tensor": torch.empty(0, 0, 1024),
                "audio_tensor": torch.empty(0, 0, 1582),
                "visual_tensor": torch.empty(0, 0, 342),
                "speaker_tensor": torch.empty(0, 0, dtype=torch.long),
                "label_tensor": torch.tensor([], dtype=torch.long),
                'sentence': []
            }

        # 计算当前批次的最大长度
        text_len_tensor = torch.tensor(
            [len(s.text) for s in samples]).long()
        mx = torch.max(text_len_tensor).item() if \
            text_len_tensor.numel() > 0 else 0

        # 默认特征维度（MELD数据集）
        text_dim = 1024  # RoBERTa特征维度
        audio_dim = 1582  # 音频特征维度
        visual_dim = 342  # 视觉特征维度
        # 面部特征维度 (channels, height, width)
        face_channels = 1  # 灰度图像
        face_height = 48
        face_width = 48

        # 初始化张量
        text_tensor = torch.zeros((batch_size, mx, text_dim))
        audio_tensor = torch.zeros((batch_size, mx, audio_dim))
        visual_tensor = torch.zeros((batch_size, mx, visual_dim))
        # 面部张量形状: (batch_size, seq_len, channels, height, width)
        face_tensor = torch.zeros(
            (batch_size, mx, face_channels, face_height, face_width)
        )
        speaker_tensor = torch.zeros((batch_size, mx)).long()
        labels = []
        sentence = []

        for i, s in enumerate(samples):
            cur_len = len(s.text)
            if cur_len == 0:
                continue

            # 获取原始特征
            text_data = s.text if hasattr(s, 'text') and \
                s.text is not None else []
            audio_data = s.audio if hasattr(s, 'audio') and \
                s.audio is not None else []
            visual_data = s.visual if hasattr(s, 'visual') and \
                s.visual is not None else []
            face_data = s.face if hasattr(s, 'face') and \
                s.face is not None else []

            # 文本特征处理
            try:
                if isinstance(text_data, list) and len(text_data) > 0:
                    text_data = np.array(text_data)
                    # 确保是3维张量 (序列长度, 1, 特征维度)
                    if text_data.ndim == 2:
                        text_data = text_data[:, np.newaxis, :]

                    # 对于每个时间步，处理文本特征
                    for t in range(min(cur_len, text_data.shape[0])):
                        # 获取当前时间步的特征
                        text_t = text_data[t]

                        # 确保是2维
                        if text_t.ndim == 1:
                            text_t = text_t.reshape(1, -1)

                        # 转换为张量
                        text_tensor[i, t, :] = torch.from_numpy(
                            text_t.squeeze()).float()
            except Exception as e:
                print(f"Warning: Error processing text for sample {i}: {e}")
                # 使用零填充
                text_tensor[i, :cur_len, :] = torch.zeros(
                    (cur_len, text_dim))

            # 音频特征处理
            try:
                if isinstance(audio_data, list) and len(audio_data) > 0:
                    audio_data = np.array(audio_data)
                    # 确保是3维张量
                    if audio_data.ndim == 2:
                        audio_data = audio_data[:, np.newaxis, :]

                    # 对于每个时间步，处理音频特征
                    for t in range(min(cur_len, audio_data.shape[0])):
                        audio_t = audio_data[t]
                        if audio_t.ndim == 1:
                            audio_t = audio_t.reshape(1, -1)
                        audio_tensor[i, t, :] = torch.from_numpy(
                            audio_t.squeeze()).float()
            except Exception as e:
                print(f"Warning: Error processing audio for sample {i}: {e}")
                audio_tensor[i, :cur_len, :] = torch.zeros(
                    (cur_len, audio_dim))

            # 视觉特征处理
            try:
                if isinstance(visual_data, list) and len(visual_data) > 0:
                    visual_data = np.array(visual_data)
                    # 确保是3维张量
                    if visual_data.ndim == 2:
                        visual_data = visual_data[:, np.newaxis, :]

                    # 对于每个时间步，处理视觉特征
                    for t in range(min(cur_len, visual_data.shape[0])):
                        visual_t = visual_data[t]
                        if visual_t.ndim == 1:
                            visual_t = visual_t.reshape(1, -1)
                        visual_tensor[i, t, :] = torch.from_numpy(
                            visual_t.squeeze()).float()
            except Exception as e:
                print(f"Warning: Error processing visual for sample {i}: {e}")
                visual_tensor[i, :cur_len, :] = torch.zeros(
                    (cur_len, visual_dim))

            # 面部特征处理
            try:
                if isinstance(face_data, list) and len(face_data) > 0:
                    # 对于每个时间步，处理面部图像
                    for t in range(min(cur_len, len(face_data))):
                        face_t = face_data[t]
                        if face_t is not None:
                            # 确保面部图像是48x48灰度图像
                            if isinstance(face_t, np.ndarray):
                                if face_t.shape != (48, 48):
                                    # 调整图像大小
                                    import cv2
                                    face_t = cv2.resize(face_t, (48, 48))
                                # 归一化到[0, 1]
                                face_t = face_t / 255.0
                                # 添加通道维度
                                # 添加通道维度 (1, 48, 48)
                                face_t = face_t[np.newaxis, :, :]
                                face_tensor[i, t] = torch.from_numpy(
                                    face_t).float()
            except Exception as e:
                print(f"Warning: Error processing face for sample {i}: {e}")
                # 使用零填充
                face_tensor[i, :cur_len, :, :, :] = torch.zeros(
                    (cur_len, face_channels, face_height, face_width)
                )

            # 处理说话者信息
            try:
                speaker_tensor[i, :cur_len] = torch.tensor(
                    [self.speaker_to_idx.get(c, 0) for c in s.speaker]
                )
            except Exception as e:
                print(f"Warning: Error processing speaker for sample {i}: {e}")
                speaker_tensor[i, :cur_len] = torch.zeros(
                    cur_len, dtype=torch.long)

            # 处理标签
            if hasattr(s, 'label') and s.label is not None:
                labels.extend(s.label)

            # 处理句子信息
            if hasattr(s, 'sentence'):
                sentence.extend([s.sentence])

        # 处理标签张量
        if len(labels) == 0:
            print("Warning: Empty labels list in batch.")
            label_tensor = torch.tensor([0], dtype=torch.long)  # 最小化的有效标签张量
        else:
            label_tensor = torch.tensor(labels, dtype=torch.long)
            # 确保标签在有效范围内 [0, 5]
            label_tensor = torch.clamp(label_tensor, 0, 5)

        data = {
            "text_len_tensor": text_len_tensor,
            "text_tensor": text_tensor,
            "audio_tensor": audio_tensor,
            "visual_tensor": visual_tensor,
            "face_tensor": face_tensor,
            "speaker_tensor": speaker_tensor,
            "label_tensor": label_tensor,
            'sentence': sentence
        }

        return data

    def shuffle(self):
        random.shuffle(self.samples)


def tokenize(tokenizer, data):
    """对文本数据进行分词处理"""
    if data['text_len_tensor'].numel() > 0:
        text_length = max(data['text_len_tensor'].tolist())
    else:
        text_length = 0
    ad = []
    sd = []
    for paragraph in data['sentence']:
        for text in paragraph:
            tokened = tokenizer(text)
            input_ids = tokened['input_ids']
            mask = tokened['attention_mask']
            if len(input_ids) < text_length:
                pad_len = text_length - len(input_ids)
                input_ids += [0] * pad_len
                mask += [0] * pad_len
        ad.append(input_ids[:text_length])
        sd.append(mask[:text_length])
    return torch.tensor(ad), torch.tensor(sd)
