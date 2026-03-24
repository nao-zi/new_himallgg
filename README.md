# 依赖
python==3.8.16
torch==1.12.0+cu116
torch-geometric==2.3.0

## 简介
```
Pytorch code for Neural Networks 2024 accepted paper "HiMul-LGG: A hierarchical decision fusion-based local–global graph neural network for multimodal emotion recognition in conversation"
```
# IEMOCAP
## 准备训练数据集

    python preprocess.py --data './data/iemocap/newdata.pkl' --dataset="iemocap"

## 训练网络

    python train.py --wf -10 --wp -10 --data './data/iemocap/newdata.pkl' --from_begin --device=cuda --epochs=80 --batch_size=20 --n_speakers 2 

## 预测网络

    python prediction.py --data=./data/iemocap/newdata.pkl --device=cuda --epochs=1 --batch_size=20 --n_speakers 2


## 性能对比

-|数据集|加权 F1(w) | 准确率
:-:|:-:|:-:
原始|IEMOCAP|70.22% | 70.12%

# MELD

## 准备训练数据集

    python preprocess_roberta.py --data './data/meld/newdata.pkl' --dataset="meld" 

## 训练网络

    python train.py --wf -10 --wp -10 --data './data/meld/newdata.pkl' --device=cuda --epoch 80 --from_begin --batch_size=20 --n_speakers 9

## 预测网络

    python prediction.py --data=./data/meld/newdata.pkl --device=cuda --epochs=1 --batch_size=20 --n_speakers 2

## 测试 test
## 性能对比

-|数据集|加权 F1(w) | 准确率
:-:|:-:|:-:
原始|MELD|65.18% | 66.21%


# 致谢

我们的代码结构灵感来源于 [pytorch-DialogueGCN-mianzhang](https://github.com/mianzhang/dialogue_gcn)。
