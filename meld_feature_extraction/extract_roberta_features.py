import argparse
import os
import pickle
import pandas as pd
from tqdm import tqdm
import torch
from transformers import RobertaTokenizer, RobertaModel


def extract_roberta_features(csv_path, output_path, model_name='D:/Code_project/Emotion/roberta-large'):
    """
    从 CSV 文件中提取 RoBERTa 文本特征，支持多种模型尺寸
    
    Args:
        csv_path: CSV 文件路径
        output_path: 输出 pickle 文件路径
        model_name: RoBERTa 模型名称或本地路径
    """
    # 使用更完善的日志记录
    print("\n" + "="*70)
    print(" RoBERTa 特征提取 (RoBERTa Feature Extraction)")
    print("="*70)
    print(f"模型: {model_name}")
    print(f"CSV路径: {csv_path}")
    print(f"输出路径: {output_path}")
    print("="*70 + "\n")
    
    print(f"[1/5] 加载 RoBERTa 模型...")
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = RobertaModel.from_pretrained(model_name)
    model.eval()
    
    # 自动检测设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[OK] 模型加载完成，使用设备: {device}")
    
    print(f"[2/5] 加载 CSV 数据...")
    df = pd.read_csv(csv_path)
    print(f"[OK] 加载了 {len(df)} 条 utterances")
    
    # 初始化数据结构
    speakers = []
    labels = []
    roberta_features = []
    sentences = []
    train_ids = []
    test_ids = []
    valid_ids = []
    
    # 情感标签映射
    emotion_to_label = {
        'neutral': 0,
        'joy': 1,
        'sadness': 2,
        'anger': 3,
        'surprise': 4,
        'fear': 5,
        'disgust': 6
    }
    
    # 说话人ID映射
    speaker_to_id = {}
    current_speaker_id = 0
    
    # 获取对话ID列表
    dialogue_ids = df['Dialogue_ID'].unique()
    print(f"[OK] 找到 {len(dialogue_ids)} 个对话")
    
    print(f"[3/5] 开始提取特征...")
    for dialogue_id in tqdm(dialogue_ids, desc="处理对话", mininterval=1):
        dialogue_df = df[df['Dialogue_ID'] == dialogue_id].sort_values('Utterance_ID')
        
        utterance_texts = dialogue_df['Utterance'].tolist()
        utterance_speakers = dialogue_df['Speaker'].tolist()
        utterance_emotions = dialogue_df['Emotion'].tolist()
        
        dialogue_features = []
        dialogue_labels = []
        dialogue_speakers = []
        dialogue_sentences = []
        
        for text, speaker, emotion in zip(utterance_texts, utterance_speakers, utterance_emotions):
            # 分配说话人ID
            if speaker not in speaker_to_id:
                speaker_to_id[speaker] = current_speaker_id
                current_speaker_id += 1
            
            # 文本编码
            encoded_input = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
            encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
            
            # 特征提取
            with torch.no_grad():
                outputs = model(**encoded_input)
                last_hidden_states = outputs.last_hidden_state
                feature = last_hidden_states[:, 0, :].cpu().numpy()
            
            # 保存特征
            dialogue_features.append(feature)
            dialogue_labels.append(emotion_to_label[emotion])
            dialogue_speakers.append(speaker_to_id[speaker])
            dialogue_sentences.append(text)
        
        # 添加到全局列表
        speakers.append(dialogue_speakers)
        labels.append(dialogue_labels)
        roberta_features.append(dialogue_features)
        sentences.append(dialogue_sentences)
        train_ids.append(f"dia{dialogue_id}")
    
    print(f"[4/5] 特征提取完成!")
    print(f"[OK] 总对话数: {len(dialogue_ids)}")
    print(f"[OK] 唯一说话人: {len(speaker_to_id)}")
    
    # 打印前5个说话人映射，避免输出过长
    speaker_sample = {k: v for i, (k, v) in enumerate(speaker_to_id.items()) if i < 5}
    if len(speaker_to_id) > 5:
        speaker_sample["..."] = "..."
    print(f"[OK] 说话人映射示例: {speaker_sample}")
    
    # 保存数据
    print(f"[5/5] 保存特征到文件...")
    output_data = [speakers, labels, roberta_features, sentences, train_ids, test_ids, valid_ids]
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"[OK] RoBERTa 特征已保存到: {output_path}")
    print(f"[OK] 特征文件大小: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    print("\n" + "="*70)
    print(" 特征提取完成 (Feature Extraction Completed)")
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract RoBERTa features from MELD dataset")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file")
    parser.add_argument("--output_path", type=str, required=True, help="Path to output pickle file")
    parser.add_argument("--model_name", type=str, default='D:/Code_project/Emotion/roberta-large', help="RoBERTa model name")
    
    args = parser.parse_args()
    
    extract_roberta_features(args.csv_path, args.output_path, args.model_name)
