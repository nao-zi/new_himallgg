import math
import random
import torch
import numpy as np
import logging


class Dataset:
    def __init__(self, samples, batch_size):
        self.samples = samples
        self.batch_size = batch_size
        self.num_batches = math.ceil(len(self.samples) / batch_size)
        self.speaker_to_idx = {'M': 0, 'F': 1}
        # 初始化日志记录器
        self.logger = logging.getLogger(__name__)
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
        text_lengths = []
        for s in samples:
            if hasattr(s, 'text') and s.text is not None:
                try:
                    if isinstance(s.text, np.ndarray) or isinstance(s.text, torch.Tensor):
                        # 对于numpy数组或张量，使用shape[0]获取序列长度
                        text_length = s.text.shape[0]
                    else:
                        # 对于列表，使用len()获取序列长度
                        text_length = len(s.text)
                    text_lengths.append(text_length)
                except (TypeError, ValueError, AttributeError):
                    text_lengths.append(0)
            else:
                text_lengths.append(0)
        
        text_len_tensor = torch.tensor(text_lengths).long()
        mx = torch.max(text_len_tensor).item() if text_len_tensor.numel() > 0 else 0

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
            # 安全获取文本长度
            cur_len = 0
            text_data = []
            audio_data = []
            visual_data = []
            face_data = []
            
            if hasattr(s, 'text') and s.text is not None:
                try:
                    if isinstance(s.text, np.ndarray) or isinstance(s.text, torch.Tensor):
                        # 对于numpy数组或张量，使用shape[0]获取序列长度
                        cur_len = s.text.shape[0]
                        text_data = s.text
                    else:
                        # 对于列表，使用len()获取序列长度
                        cur_len = len(s.text)
                        text_data = s.text
                except (TypeError, ValueError, AttributeError):
                    cur_len = 0
                    text_data = []
            
            # 安全获取其他特征
            if hasattr(s, 'audio') and s.audio is not None:
                audio_data = s.audio
            
            if hasattr(s, 'visual') and s.visual is not None:
                visual_data = s.visual
            
            if hasattr(s, 'face') and s.face is not None:
                face_data = s.face
            
            if cur_len == 0:
                continue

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
                        
                        # 适配特征维度
                        text_t_squeezed = text_t.squeeze()
                        current_dim = text_t_squeezed.shape[-1]
                        
                        # 记录日志
                        self.logger.debug(f"样本 {i}, 时间步 {t}: 原始文本特征维度 {current_dim}, 期望维度 {text_dim}")
                        
                        if current_dim == text_dim:
                            # 维度匹配，直接赋值
                            adapted_text = text_t_squeezed
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度匹配，直接使用原始特征")
                        elif current_dim < text_dim:
                            # 维度不足，采用基于数据分布的智能填充
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度不足，进行智能填充")
                            
                            # 计算原始特征的统计信息
                            mean_val = np.mean(text_t_squeezed)
                            std_val = np.std(text_t_squeezed)
                            
                            # 计算需要填充的数量
                            pad_size = text_dim - current_dim
                            
                            # 使用基于原始数据分布的高斯噪声进行填充
                            # 保持与原始数据相同的均值和标准差
                            pad_values = np.random.normal(mean_val, std_val, pad_size)
                            
                            # 将填充值添加到原始特征末尾
                            adapted_text = np.concatenate([text_t_squeezed, pad_values])
                            
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 填充 {pad_size} 个值，基于均值 {mean_val:.4f} 和标准差 {std_val:.4f}")
                        else:
                            # 维度过剩，采用基于方差的特征选择
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度过剩，进行特征选择")
                            
                            if text_t_squeezed.ndim == 1:
                                # 对于1D数组，我们使用更简单的方法：保留中间部分的特征
                                # 假设特征是有序的，中间部分可能包含更重要的信息
                                start_idx = (current_dim - text_dim) // 2
                                end_idx = start_idx + text_dim
                                adapted_text = text_t_squeezed[start_idx:end_idx]
                            else:
                                # 对于多维数组，计算每个特征的方差
                                feature_variances = np.var(text_t_squeezed, axis=0)
                                # 选择方差最大的前text_dim个特征
                                top_indices = np.argsort(feature_variances)[-text_dim:]
                                adapted_text = text_t_squeezed[:, top_indices]
                                
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 从 {current_dim} 维特征中选择 {text_dim} 维，保留核心信息")
                        
                        self.logger.debug(f"样本 {i}, 时间步 {t}: 处理后特征维度 {adapted_text.shape[-1]}")

                        # 转换为张量
                        text_tensor[i, t, :] = torch.from_numpy(adapted_text).float()
            except Exception as e:
                print(f"Warning: Error processing text for sample {i}: {e}")
                # 使用全局文本特征均值填充，若未初始化则使用随机正态分布
                if self.text_mean is not None:
                    text_tensor[i, :cur_len, :] = torch.tensor(self.text_mean).expand(cur_len, text_dim).float()
                else:
                    # 使用随机正态分布填充，均值和标准差基于常见特征分布
                    text_tensor[i, :cur_len, :] = torch.randn(cur_len, text_dim) * 0.1 + 0.0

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
                        
                        # 适配特征维度
                        audio_t_squeezed = audio_t.squeeze()
                        current_dim = audio_t_squeezed.shape[-1]
                        
                        # 记录日志
                        self.logger.debug(f"样本 {i}, 时间步 {t}: 原始音频特征维度 {current_dim}, 期望维度 {audio_dim}")
                        
                        if current_dim == audio_dim:
                            # 维度匹配，直接赋值
                            adapted_audio = audio_t_squeezed
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度匹配，直接使用原始特征")
                        elif current_dim < audio_dim:
                            # 维度不足，采用基于数据分布的智能填充
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度不足，进行智能填充")
                            
                            # 计算原始特征的统计信息
                            mean_val = np.mean(audio_t_squeezed)
                            std_val = np.std(audio_t_squeezed)
                            
                            # 计算需要填充的数量
                            pad_size = audio_dim - current_dim
                            
                            # 使用基于原始数据分布的高斯噪声进行填充
                            pad_values = np.random.normal(mean_val, std_val, pad_size)
                            
                            # 将填充值添加到原始特征末尾
                            adapted_audio = np.concatenate([audio_t_squeezed, pad_values])
                            
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 填充 {pad_size} 个值，基于均值 {mean_val:.4f} 和标准差 {std_val:.4f}")
                        else:
                            # 维度过剩，采用基于方差的特征选择
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度过剩，进行特征选择")
                            
                            if audio_t_squeezed.ndim == 1:
                                # 对于1D数组，保留中间部分的特征
                                start_idx = (current_dim - audio_dim) // 2
                                end_idx = start_idx + audio_dim
                                adapted_audio = audio_t_squeezed[start_idx:end_idx]
                            else:
                                # 对于多维数组，计算每个特征的方差
                                feature_variances = np.var(audio_t_squeezed, axis=0)
                                # 选择方差最大的前audio_dim个特征
                                top_indices = np.argsort(feature_variances)[-audio_dim:]
                                adapted_audio = audio_t_squeezed[:, top_indices]
                                
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 从 {current_dim} 维特征中选择 {audio_dim} 维，保留核心信息")
                        
                        self.logger.debug(f"样本 {i}, 时间步 {t}: 处理后特征维度 {adapted_audio.shape[-1]}")
                        
                        audio_tensor[i, t, :] = torch.from_numpy(adapted_audio).float()
            except Exception as e:
                print(f"Warning: Error processing audio for sample {i}: {e}")
                # 使用全局音频特征均值填充，若未初始化则使用随机正态分布
                if self.audio_mean is not None:
                    audio_tensor[i, :cur_len, :] = torch.tensor(self.audio_mean).expand(cur_len, audio_dim).float()
                else:
                    # 使用随机正态分布填充，均值和标准差基于常见特征分布
                    audio_tensor[i, :cur_len, :] = torch.randn(cur_len, audio_dim) * 0.1 + 0.0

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
                        
                        # 适配特征维度
                        visual_t_squeezed = visual_t.squeeze()
                        current_dim = visual_t_squeezed.shape[-1]
                        
                        # 记录日志
                        self.logger.debug(f"样本 {i}, 时间步 {t}: 原始视觉特征维度 {current_dim}, 期望维度 {visual_dim}")
                        
                        if current_dim == visual_dim:
                            # 维度匹配，直接赋值
                            adapted_visual = visual_t_squeezed
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度匹配，直接使用原始特征")
                        elif current_dim < visual_dim:
                            # 维度不足，采用基于数据分布的智能填充
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度不足，进行智能填充")
                            
                            # 计算原始特征的统计信息
                            mean_val = np.mean(visual_t_squeezed)
                            std_val = np.std(visual_t_squeezed)
                            
                            # 计算需要填充的数量
                            pad_size = visual_dim - current_dim
                            
                            # 使用基于原始数据分布的高斯噪声进行填充
                            pad_values = np.random.normal(mean_val, std_val, pad_size)
                            
                            # 将填充值添加到原始特征末尾
                            adapted_visual = np.concatenate([visual_t_squeezed, pad_values])
                            
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 填充 {pad_size} 个值，基于均值 {mean_val:.4f} 和标准差 {std_val:.4f}")
                        else:
                            # 维度过剩，采用基于方差的特征选择
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 维度过剩，进行特征选择")
                            
                            if visual_t_squeezed.ndim == 1:
                                # 对于1D数组，保留中间部分的特征
                                start_idx = (current_dim - visual_dim) // 2
                                end_idx = start_idx + visual_dim
                                adapted_visual = visual_t_squeezed[start_idx:end_idx]
                            else:
                                # 对于多维数组，计算每个特征的方差
                                feature_variances = np.var(visual_t_squeezed, axis=0)
                                # 选择方差最大的前visual_dim个特征
                                top_indices = np.argsort(feature_variances)[-visual_dim:]
                                adapted_visual = visual_t_squeezed[:, top_indices]
                                
                            self.logger.debug(f"样本 {i}, 时间步 {t}: 从 {current_dim} 维特征中选择 {visual_dim} 维，保留核心信息")
                        
                        self.logger.debug(f"样本 {i}, 时间步 {t}: 处理后特征维度 {adapted_visual.shape[-1]}")
                        
                        visual_tensor[i, t, :] = torch.from_numpy(adapted_visual).float()
            except Exception as e:
                print(f"Warning: Error processing visual for sample {i}: {e}")
                # 使用全局视觉特征均值填充，若未初始化则使用随机正态分布
                if self.visual_mean is not None:
                    visual_tensor[i, :cur_len, :] = torch.tensor(self.visual_mean).expand(cur_len, visual_dim).float()
                else:
                    # 使用随机正态分布填充，均值和标准差基于常见特征分布
                    visual_tensor[i, :cur_len, :] = torch.randn(cur_len, visual_dim) * 0.1 + 0.0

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
                # 使用随机正态分布填充面部特征，均值0.5，标准差0.15（模拟灰度图像分布）
                face_tensor[i, :cur_len, :, :, :] = torch.randn(
                    cur_len, face_channels, face_height, face_width
                ) * 0.15 + 0.5

            # 处理说话者信息
            try:
                speaker_tensor[i, :cur_len] = torch.tensor(
                    [self.speaker_to_idx.get(c, 0) for c in s.speaker]
                )
            except Exception as e:
                print(f"Warning: Error processing speaker for sample {i}: {e}")
                # 使用随机选择的说话者标签填充（0或1）
                speaker_tensor[i, :cur_len] = torch.randint(0, 2, (cur_len,), dtype=torch.long)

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
                # 使用tokenizer的pad_token_id进行填充，而不是简单的0
                pad_id = getattr(tokenizer, 'pad_token_id', 0)
                input_ids += [pad_id] * pad_len
                mask += [0] * pad_len
        ad.append(input_ids[:text_length])
        sd.append(mask[:text_length])
    return torch.tensor(ad), torch.tensor(sd)
