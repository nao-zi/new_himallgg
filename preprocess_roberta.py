import argparse
import numpy as np

from tqdm import tqdm
import pickle

import himallgg

log = himallgg.utils.get_logger()


def split(args):
    himallgg.utils.set_seed(args.seed)

    if args.dataset == "iemocap":
        # 加载IEMOCAP数据集特征
        (video_ids, video_speakers, video_labels, video_text,
         video_audio, video_visual, video_sentence, trainVids,
         test_vids) = pickle.load(
             open('data/iemocap/IEMOCAP_features1.pkl', 'rb'),
             encoding='latin1')

        # 加载RoBERTa特征
        [speakers, labels, roberta1, sentences, train_ids,
         test_ids, valid_ids] = pickle.load(
             open(
                 'data/iemocap/iemocap_features_roberta_onlylasthidden.pkl',
                 'rb'
             )
         )
    elif args.dataset == "meld":
        # 加载MELD数据集特征
        (video_ids, video_speakers, video_labels, video_text,
         video_audio, video_visual, video_sentence, trainVids,
         test_vids) = pickle.load(
             open('data/meld/MELD_features1.pkl', 'rb'),
             encoding='latin1')

        # 加载RoBERTa特征
        [speakers, labels, roberta1, sentences, train_ids,
         test_ids, valid_ids] = pickle.load(
             open(
                 'data/meld/meld_features_roberta_onlylasthidden.pkl',
                 'rb'
             )
         )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    train, dev, test = [], [], []

    # 如果valid_ids和test_ids为空，从train_ids中分割
    if len(valid_ids) == 0 and len(test_ids) == 0:
        log.warning("valid_ids和test_ids为空，从train_ids中分割...")
        dev_size = int(len(train_ids) * 0.1)
        test_size = int(len(train_ids) * 0.1)

        # 随机打乱train_ids
        import random
        shuffled_ids = train_ids.copy()
        random.shuffle(shuffled_ids)

        # 分割为训练集、验证集和测试集
        train_ids = shuffled_ids[dev_size + test_size:]
        valid_ids = shuffled_ids[:dev_size]
        test_ids = shuffled_ids[dev_size:dev_size + test_size]

        log.info(f"将 {len(shuffled_ids)} 个样本分割为:")
        log.info(f"  训练集: {len(train_ids)}")
        log.info(f"  验证集: {len(valid_ids)}")
        log.info(f"  测试集: {len(test_ids)}")

    # 创建roberta1的字典映射
    roberta_dict = {}
    for i, vid in enumerate(video_ids):
        if i < len(roberta1):
            roberta_dict[vid] = roberta1[i]
        else:
            # 如果roberta1比video_ids短，使用空特征
            roberta_dict[vid] = np.zeros((1, 768))

    # 只处理有效的对话ID
    for vid in tqdm(train_ids, desc="train"):
        if vid in video_speakers and vid in roberta_dict:
            train.append(himallgg.Sample(
                vid, video_speakers[vid], video_labels[vid],
                roberta_dict[vid], video_audio[vid], video_visual[vid],
                video_sentence[vid]
            ))
        # print(train)

    for vid in tqdm(valid_ids, desc="dev"):
        if vid in video_speakers and vid in roberta_dict:
            dev.append(himallgg.Sample(
                vid, video_speakers[vid], video_labels[vid],
                roberta_dict[vid], video_audio[vid], video_visual[vid],
                video_sentence[vid]
            ))

    for vid in tqdm(test_ids, desc="test"):
        # print(video_text[vid].__len__())
        # print(video_text[vid][1].shape)
        # exit()
        if vid in video_speakers and vid in roberta_dict:
            test.append(himallgg.Sample(
                vid, video_speakers[vid], video_labels[vid],
                roberta_dict[vid], video_audio[vid], video_visual[vid],
                video_sentence[vid]
            ))

    log.info("train vids:")
    log.info(sorted(train_ids))
    log.info("dev vids:")
    log.info(sorted(valid_ids))
    log.info("test vids:")
    log.info(sorted(test_ids))

    return train, dev, test


def main(args):
    train, dev, test = split(args)
    log.info("训练样本数量: {}".format(len(train)))
    log.info("验证样本数量: {}".format(len(dev)))
    log.info("测试样本数量: {}".format(len(test)))
    data = {"train": train, "dev": dev, "test": test}
    himallgg.utils.save_pkl(data, args.data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="preprocess.py")
    parser.add_argument("--data", type=str, required=True,
                        help="数据保存路径")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["iemocap", "avec", "meld"],
                        help="数据集名称")
    parser.add_argument("--seed", type=int, default=1024,
                        help="随机种子")
    args = parser.parse_args()

    main(args)
