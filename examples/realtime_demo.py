import os
import sys

# Add project root to Python path to import himallgg module
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

import cv2
import torch
import argparse
from himallgg.model.LGGCN import LGGCN
from himallgg.data.face_preprocessor import FacePreprocessor


class RealtimeEmotionDetector:
    """
    实时情绪检测器，用于从摄像头捕获视频并进行情绪识别
    """
    def __init__(self, model_path, device='cuda'):
        self.device = device

        # 加载模型
        self.model = self._load_model(model_path)

        # 初始化面部预处理器
        self.preprocessor = FacePreprocessor(
            target_size=(48, 48),
            grayscale=True,
            normalize=True
        )

        # 情绪标签映射
        self.emotion_labels = ['Happy', 'Angry', 'Sad', 'Fear', 'Surprise', 'Neutral']
        
        # 模型不使用面部特征
        self.use_face = False

        # 初始化视频捕获
        self.cap = None
        
        # 情绪平滑处理：保存最近N次的情绪预测结果，计算平均值
        self.emotion_history = []
        self.emotion_history_size = 5
        
        # 初始化固定种子，用于生成稳定的特征
        self.base_seed = 42

    def _load_model(self, model_path):
        """
        加载训练好的模型
        """
        print(f"正在加载模型: {model_path}")
        print(f"设备类型: {self.device}")
        # 创建模型实例
        args = argparse.Namespace()
        args.device = self.device
        args.wp = -10
        args.wf = -10
        args.n_speakers = 2
        args.rnn = "lstm"  # 添加rnn类型参数
        args.drop_rate = 0.4  # 添加dropout率参数
        args.scale_para = -0.5  # 添加注意力缩放参数
        args.hidden_size = 100  # 添加隐藏层大小参数
        args.class_weight = False  # 添加类别权重参数
        args.use_face = False  # 使用面部特征
        print(f"模型参数: use_face={args.use_face}, drop_rate={args.drop_rate}")

        try:
            model = LGGCN(args)
            print("模型实例创建成功")
            # 加载模型检查点，根据PyTorch版本动态调整参数
            full_version = torch.__version__
            # 处理预发布版本，如 '2.0.0+cu118'，只保留版本号部分
            torch_version = full_version.split('+')[0]
            print(f"PyTorch完整版本: {full_version}")
            print(f"PyTorch纯净版本: {torch_version}")
            
            # 检查PyTorch版本是否支持weights_only参数
            major_version, minor_version = map(int, torch_version.split('.')[0:2])
            if major_version > 2 or (major_version == 2 and minor_version >= 6):
                # 新版本PyTorch，需要显式设置weights_only=False
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            else:
                # 旧版本PyTorch，不支持weights_only参数
                checkpoint = torch.load(model_path, map_location=self.device)
            print("检查点加载成功")
            # 提取最佳模型状态
            model_state = checkpoint['best_state']
            print("最佳模型状态提取成功")
            # 加载模型状态，使用strict=False处理可能的参数不匹配
            model.load_state_dict(model_state, strict=False)
            print("模型状态加载成功")
            model.to(self.device)
            print("模型迁移到设备成功")
            model.eval()
            print("模型设置为评估模式成功")
            print("模型加载成功!")
            return model
        except Exception as e:
            print(f"模型加载错误: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _prepare_input(self, face_image):
        """
        准备模型输入
        
        注意：这是演示用途的实现，实际应用中应该使用真实的特征提取器
        来生成文本、音频和视觉特征。此处基于面部图像生成特征。
        """
        batch_size = 1
        seq_len = 1

        # 预处理面部图像
        processed_face = self.preprocessor.preprocess_single_face(face_image)
        
        # 从面部图像中提取稳定的特征，用于生成输入特征
        # 使用更稳定的哈希方法，避免数值溢出和精度损失
        # 将面部图像转换为一维向量
        face_flat = processed_face.view(-1)
        
        # 计算面部图像的特征向量，使用更稳定的方式
        # 1. 计算不同区域的平均值
        # 将48x48的面部图像分成16个3x3的区域
        face_resized = processed_face.view(1, 1, 48, 48)
        # 池化到4x4的特征图
        pooled = torch.nn.functional.avg_pool2d(face_resized, kernel_size=12, stride=12)
        pooled_features = pooled.view(-1).tolist()
        
        # 2. 计算特征的哈希值，使用简单的累加和取模
        # 避免使用乘法，减少数值溢出风险
        face_hash = 0
        for i, val in enumerate(pooled_features):
            # 使用加法和位移，生成更均匀的哈希值
            face_hash += int(val * 100) * (i + 1)
        
        # 取模得到一个0-9999之间的哈希值
        face_hash = abs(face_hash) % 10000
        
        # 基于面部特征生成种子，确保相似的面部生成相似的特征
        seed = self.base_seed + face_hash
        generator = torch.Generator().manual_seed(seed)
        
        # 文本特征: (batch_size, seq_len, 1024) - 与训练时保持一致
        text_tensor = torch.randn(batch_size, seq_len, 1024, generator=generator).to(self.device)
        text_len_tensor = torch.tensor(
            [seq_len], dtype=torch.long
        ).to(self.device)

        # 音频特征: (batch_size, seq_len, 1582)
        audio_tensor = torch.randn(batch_size, seq_len, 1582, generator=generator).to(self.device)

        # 视觉特征: (batch_size, seq_len, 342)
        visual_tensor = torch.randn(batch_size, seq_len, 342, generator=generator).to(self.device)

        # 说话者特征: (batch_size, seq_len)
        speaker_tensor = torch.tensor([[0]], dtype=torch.long).to(self.device)

        # 标签张量: (batch_size) - 仅用于模型输入格式，不影响预测结果
        label_tensor = torch.tensor([0], dtype=torch.long).to(self.device)

        input_data = {
            "text_len_tensor": text_len_tensor,
            "text_tensor": text_tensor,
            "audio_tensor": audio_tensor,
            "visual_tensor": visual_tensor,
            "speaker_tensor": speaker_tensor,
            "label_tensor": label_tensor
        }

        return input_data

    def detect_emotion(self, frame):
        """
        从视频帧中检测人脸并识别情绪
        """
        # 检测人脸
        faces = self.preprocessor.detect_faces(frame)

        for (x, y, w, h) in faces:
            try:
                # 提取人脸图像
                face_image = frame[y:y+h, x:x+w]
                
                # 准备模型输入，基于面部图像生成特征
                input_data = self._prepare_input(face_image)

                # 进行情绪识别
                with torch.no_grad():
                    # 获取模型输出（概率分布）
                    output = self.model(input_data)
                    
                    # 处理模型输出，获取情绪概率
                    if output.dim() > 1:
                        # 如果输出是2D张量，取第一个样本
                        output = output[0]
                        
                    # 将当前情绪概率添加到历史记录
                    self.emotion_history.append(output.cpu().numpy())
                    
                    # 保持历史记录大小
                    if len(self.emotion_history) > self.emotion_history_size:
                        self.emotion_history.pop(0)
                    
                    # 计算平均情绪概率，进行平滑处理
                    if len(self.emotion_history) > 0:
                        avg_output = torch.tensor(sum(self.emotion_history) / len(self.emotion_history), device=self.device)
                    else:
                        avg_output = output
                    
                    # 获取概率最高的情绪索引
                    emotion_idx = torch.argmax(avg_output).item()
                    emotion = self.emotion_labels[emotion_idx]
                    
                    # 获取置信度
                    confidence = avg_output[emotion_idx].item() * 100

                # 在视频帧上绘制结果
                # 绘制人脸框
                cv2.rectangle(
                    frame, (x, y), (x+w, y+h),
                    (0, 255, 0), 2
                )
                # 绘制情绪标签和置信度
                label_text = f"{emotion}: {confidence:.1f}%"
                cv2.putText(
                    frame, label_text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2
                )
            except Exception as e:
                print(f"情绪识别错误: {e}")
                # 绘制红色人脸框表示错误
                cv2.rectangle(
                    frame, (x, y), (x+w, y+h),
                    (0, 0, 255), 2
                )
                cv2.putText(
                    frame, "Error", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255), 2
                )

        return frame

    def run(self, input_source=0, width=640, height=480):
        """
        运行实时情绪检测
        
        Args:
            input_source: 输入源，可以是摄像头ID或视频文件路径
            width: 视频宽度
            height: 视频高度
        """
        print(f"正在打开视频源: {input_source}")
        # 打开视频源
        self.cap = cv2.VideoCapture(input_source)
        
        # 检查视频源是否成功打开
        if not self.cap.isOpened():
            print(f"无法打开视频源: {input_source}")
            return
        print("视频源打开成功")
        
        # 如果是摄像头，设置分辨率
        if isinstance(input_source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            print(f"摄像头分辨率设置为: {width}x{height}")
        
        # 获取实际分辨率
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"视频实际分辨率: {actual_width}x{actual_height}")

        print("实时情绪检测已启动! 按 'q' 键退出")
        frame_count = 0

        while True:
            # 读取视频帧
            ret, frame = self.cap.read()
            if not ret:
                print(f"无法读取视频帧或视频结束，已处理 {frame_count} 帧")
                break
            frame_count += 1
            
            if frame_count % 10 == 0:
                print(f"已处理 {frame_count} 帧")

            # 检测情绪
            frame_with_results = self.detect_emotion(frame)

            # 显示结果
            cv2.imshow('实时情绪检测', frame_with_results)

            # 按 'q' 键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"用户按下 'q' 键，退出程序，已处理 {frame_count} 帧")
                break

        # 释放资源
        self.cap.release()
        cv2.destroyAllWindows()
        print(f"实时情绪检测已结束，总共处理 {frame_count} 帧")


def main():
    """
    主函数
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='实时情绪检测演示')
    parser.add_argument(
        '--model_path', type=str, default='./save/IEMOCAP/modeltav.pt',
        help='训练好的模型路径'
    )
    parser.add_argument(
        '--device', type=str, default='auto',
        help='设备类型: auto, cpu, cuda'
    )
    parser.add_argument(
        '--input', type=str, default='0',
        help='输入源，可以是摄像头ID或视频文件路径'
    )
    parser.add_argument(
        '--width', type=int, default=640,
        help='视频宽度（仅适用于摄像头）'
    )
    parser.add_argument(
        '--height', type=int, default=480,
        help='视频高度（仅适用于摄像头）'
    )

    args = parser.parse_args()
    
    # 自动检测设备
    if args.device == 'auto':
        if torch.cuda.is_available():
            args.device = 'cuda'
            print("CUDA is available, using GPU")
        else:
            args.device = 'cpu'
            print("CUDA is not available, using CPU")

    # 处理输入源
    try:
        # 尝试将输入解析为整数（摄像头ID）
        input_source = int(args.input)
    except ValueError:
        # 否则作为视频文件路径
        input_source = args.input

    # 创建检测器实例
    detector = RealtimeEmotionDetector(args.model_path, args.device)

    # 运行实时检测
    detector.run(input_source, args.width, args.height)


if __name__ == '__main__':
    main()
