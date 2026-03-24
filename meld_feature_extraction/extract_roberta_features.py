import argparse
import os
import pickle
import pandas as pd
from tqdm import tqdm
import torch
from transformers import RobertaTokenizer, RobertaModel


def extract_roberta_features(csv_path, output_path, model_name='d:/Code_project/Emotion/roberta-base'):
    """
    从 CSV 文件中提取 RoBERTa 文本特征
    
    Args:
        csv_path: CSV 文件路径
        output_path: 输出 pickle 文件路径
        model_name: RoBERTa 模型名称或本地路径
    """
    print(f"Loading RoBERTa model: {model_name}")
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = RobertaModel.from_pretrained(model_name)
    model.eval()
    
    if torch.cuda.is_available():
        model = model.cuda()
        print("Using GPU for RoBERTa feature extraction")
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} utterances from {csv_path}")
    
    speakers = []
    labels = []
    roberta_features = []
    sentences = []
    train_ids = []
    test_ids = []
    valid_ids = []
    
    emotion_to_label = {
        'neutral': 0,
        'joy': 1,
        'sadness': 2,
        'anger': 3,
        'surprise': 4,
        'fear': 5,
        'disgust': 6
    }
    
    speaker_to_id = {}
    current_speaker_id = 0
    
    dialogue_ids = df['Dialogue_ID'].unique()
    
    for dialogue_id in tqdm(dialogue_ids, desc="Extracting RoBERTa features", mininterval=1):
        dialogue_df = df[df['Dialogue_ID'] == dialogue_id].sort_values('Utterance_ID')
        
        utterance_texts = dialogue_df['Utterance'].tolist()
        utterance_speakers = dialogue_df['Speaker'].tolist()
        utterance_emotions = dialogue_df['Emotion'].tolist()
        
        dialogue_features = []
        dialogue_labels = []
        dialogue_speakers = []
        dialogue_sentences = []
        
        for text, speaker, emotion in zip(utterance_texts, utterance_speakers, utterance_emotions):
            if speaker not in speaker_to_id:
                speaker_to_id[speaker] = current_speaker_id
                current_speaker_id += 1
            
            encoded_input = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
            
            if torch.cuda.is_available():
                encoded_input = {k: v.cuda() for k, v in encoded_input.items()}
            
            with torch.no_grad():
                outputs = model(**encoded_input)
                last_hidden_states = outputs.last_hidden_state
                feature = last_hidden_states[:, 0, :].cpu().numpy()
            
            dialogue_features.append(feature)
            dialogue_labels.append(emotion_to_label[emotion])
            dialogue_speakers.append(speaker_to_id[speaker])
            dialogue_sentences.append(text)
        
        speakers.append(dialogue_speakers)
        labels.append(dialogue_labels)
        roberta_features.append(dialogue_features)
        sentences.append(dialogue_sentences)
        train_ids.append(f"dia{dialogue_id}")
    
    print(f"Total dialogues: {len(dialogue_ids)}")
    print(f"Unique speakers: {len(speaker_to_id)}")
    print(f"Speaker mapping: {speaker_to_id}")
    
    output_data = [speakers, labels, roberta_features, sentences, train_ids, test_ids, valid_ids]
    
    with open(output_path, 'wb') as f:
        pickle.dump(output_data, f)
    
    print(f"Saved RoBERTa features to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract RoBERTa features from MELD dataset")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file")
    parser.add_argument("--output_path", type=str, required=True, help="Path to output pickle file")
    parser.add_argument("--model_name", type=str, default='d:/Code_project/Emotion/roberta-base', help="RoBERTa model name")
    
    args = parser.parse_args()
    
    extract_roberta_features(args.csv_path, args.output_path, args.model_name)
