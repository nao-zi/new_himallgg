# 依赖

python==3.8.16
torch==1.12.0+cu116
torch-geometric==2.3.0
numpy==1.23.5
pandas==1.5.3
scipy==1.9.3
transformers==4.26.1
scikit-learn==1.2.2

## 简介

```
Pytorch code for Neural Networks 2024 accepted paper "HiMul-LGG: A hierarchical decision fusion-based local–global graph neural network for multimodal emotion recognition in conversation"
```

HiMul-LGG是一个基于层次化决策融合的局部-全局图神经网络模型，用于多模态对话情感识别。该模型结合了文本、音频和视频信息，通过图卷积网络捕捉对话中的上下文依赖关系，并使用层次化决策融合策略融合多模态信息，实现更准确的情感识别。

## 功能特性

- **多模态融合**：支持文本、音频、视频三模态特征融合
- **图神经网络**：使用局部-全局图结构建模对话上下文
- **层次化决策**：采用多层次决策融合策略，提高情感识别准确性
- **预训练模型支持**：集成RoBERTa等预训练语言模型
- **灵活配置**：支持多种训练参数调整，适应不同数据集
- **高效训练**：支持CUDA加速，优化训练效率

## 安装指南

### 环境要求

- Python 3.8.16
- CUDA 11.6（推荐使用，以获得最佳性能）

## 数据准备

### 支持的数据集

- **IEMOCAP**：交互式情感识别数据集，包含约10小时的对话数据
- **MELD**：多模态情感线对话数据集，基于Friends电视剧

### 数据格式

- 数据文件格式为Pickle文件（.pkl）
- 包含文本、音频、视频特征以及情感标签
- 特征维度：
  - 文本：768维（RoBERTa特征）
  - 音频：1582维（OpenSMILE特征）
  - 视频：342维（面部表情特征）

## 使用说明

### IEMOCAP

#### 准备训练数据集

```
python preprocess.py --data './data/iemocap/newdata.pkl' --dataset="iemocap"
```

#### 训练网络

```
python train.py --wf -10 --wp -10 --data './data/iemocap/newdata.pkl' --device=cuda --epochs=80 --batch_size=20 --n_speakers 2
```

#### 预测网络

```
python prediction.py --data=./data/iemocap/newdata.pkl --device=cuda --epochs=1 --batch_size=20 --n_speakers 2
```

### MELD

#### 准备训练数据集

```
python preprocess_roberta.py --data './data/meld/newdata.pkl' --dataset="meld" 
```

#### 训练网络

```
python train.py --wf -10 --wp -10 --data './data/meld/newdata.pkl' --device=cuda --epoch 80 --batch_size=20 --n_speakers 9
```

#### 预测网络

```
python prediction.py --data=./data/meld/newdata.pkl --device=cuda --epochs=1 --batch_size=20 --n_speakers 9
```

#### 评估模型

```
python evaluate.py --data=./data/meld/newdata.pkl --device=cuda --batch_size=20 --n_speakers 9
```

## 模型架构

HiMul-LGG模型主要由以下几个部分组成：

1. **特征编码器**：使用双向LSTM对文本、音频和视频特征进行编码
2. **跨模态注意力**：捕获不同模态之间的依赖关系
3. **局部图卷积网络**：建模对话中局部上下文关系
4. **全局图卷积网络**：建模对话中全局上下文关系
5. **层次化决策融合**：融合多模态信息，进行情感分类

## 性能对比

\-|数据集|加权 F1(w) | 准确率
\:-:|:-:|:-:
原始|IEMOCAP|70.22% | 70.12%
原始|MELD|65.18% | 66.21%

## 训练参数说明

|        参数名       |        说明       |   默认值  |
| :--------------: | :-------------: | :----: |
|       --wf       |    未来上下文窗口大小    |   10   |
|       --wp       |    过去上下文窗口大小    |   10   |
|      --data      |      数据文件路径     |   必填   |
|     --device     |  计算设备（cpu/cuda） |   cpu  |
|     --epochs     |       训练轮数      |    1   |
|   --batch\_size  |       批次大小      |   32   |
|   --n\_speakers  |      说话者数量      |    2   |
|    --optimizer   |      优化器类型      |  adam  |
| --learning\_rate |       学习率       | 0.0003 |
|  --weight\_decay |       权重衰减      |  1e-8  |
|   --drop\_rate   |     Dropout率    |   0.4  |
|       --rnn      | RNN类型（lstm/gru） |  lstm  |

## 注意事项

1. **数据路径**：确保数据文件路径正确，否则会导致训练失败
2. **设备选择**：如果CUDA不可用，自动切换到CPU模式
3. **说话者数量**：不同数据集需要设置不同的说话者数量（IEMOCAP: 2, MELD: 9）
4. **训练时长**：完整训练可能需要数小时到数天，具体取决于硬件配置
5. **模型保存**：训练过程中会自动保存最佳模型到`./save`目录
6. **日志记录**：训练日志会输出到控制台，可以使用日志级别控制输出详细程度

## 常见问题

### Q: 训练过程中出现内存不足错误怎么办？

A: 可以尝试减小批次大小（--batch\_size），或使用更小的模型配置

### Q: 如何调整模型的复杂度？

A: 可以修改模型的隐藏层大小、层数等参数，在train.py中进行配置

### Q: 如何使用自己的数据集？

A: 需要按照相同的数据格式准备数据集，并修改相应的预处理脚本

## 致谢

我们的代码结构灵感来源于 [pytorch-DialogueGCN-mianzhang](https://github.com/mianzhang/dialogue_gcn)。

同时，我们也要感谢以下项目的贡献：

**dialogue\_gcn-master**：提供了图神经网络在对话情感识别中的基础实现

**emotion\_detection**：为我们提供了多模态情感识别的参考架构

**Emotion-detection-master**：提供了音频和视频特征处理的宝贵经验
