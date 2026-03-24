import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

class FacePreprocessor:
    """
    面部图像预处理类，用于人脸检测、图像调整、归一化等
    """
    def __init__(self, target_size=(48, 48), grayscale=True, normalize=True):
        self.target_size = target_size
        self.grayscale = grayscale
        self.normalize = normalize
        
        # 加载人脸检测模型
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # 定义图像变换
        self.transform = self._build_transform()
    
    def _build_transform(self):
        """
        构建图像变换管道
        """
        transform_list = []
        
        # 调整大小
        transform_list.append(transforms.Resize(self.target_size))
        
        # 转换为灰度图像
        if self.grayscale:
            transform_list.append(transforms.Grayscale(num_output_channels=1))
        
        # 转换为Tensor
        transform_list.append(transforms.ToTensor())
        
        # 归一化
        if self.normalize:
            if self.grayscale:
                # 灰度图像归一化
                transform_list.append(transforms.Normalize(mean=[0.5], std=[0.5]))
            else:
                # RGB图像归一化
                transform_list.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                          std=[0.229, 0.224, 0.225]))
        
        return transforms.Compose(transform_list)
    
    def detect_faces(self, image):
        """
        检测图像中的人脸
        
        Args:
            image: 输入图像，numpy数组，形状为 (height, width, channels)
            
        Returns:
            faces: 检测到的人脸区域列表，每个元素为 (x, y, w, h)
        """
        # 转换为灰度图像
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 检测人脸
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            maxSize=(200, 200)
        )
        
        return faces
    
    def extract_face(self, image, face_rect):
        """
        从图像中提取人脸区域
        
        Args:
            image: 输入图像，numpy数组
            face_rect: 人脸区域，格式为 (x, y, w, h)
            
        Returns:
            face: 提取的人脸图像，numpy数组
        """
        x, y, w, h = face_rect
        
        # 提取人脸区域
        face = image[y:y+h, x:x+w]
        
        return face
    
    def preprocess_single_face(self, face_image):
        """
        预处理单个人脸图像
        
        Args:
            face_image: 人脸图像，numpy数组
            
        Returns:
            processed_face: 预处理后的人脸图像，Tensor
        """
        # 将numpy数组转换为PIL图像
        if isinstance(face_image, np.ndarray):
            # 如果是BGR格式（OpenCV），转换为RGB
            if face_image.shape[-1] == 3:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            face_image = Image.fromarray(face_image)
        
        # 应用变换
        processed_face = self.transform(face_image)
        
        return processed_face
    
    def preprocess_image(self, image):
        """
        预处理完整图像，包括人脸检测和人脸区域预处理
        
        Args:
            image: 输入图像，numpy数组
            
        Returns:
            processed_faces: 预处理后的人脸图像列表，每个元素为Tensor
            face_rects: 检测到的人脸区域列表
        """
        # 检测人脸
        face_rects = self.detect_faces(image)
        
        processed_faces = []
        
        for face_rect in face_rects:
            # 提取人脸
            face = self.extract_face(image, face_rect)
            
            # 预处理人脸
            processed_face = self.preprocess_single_face(face)
            
            processed_faces.append(processed_face)
        
        return processed_faces, face_rects
    
    def augment_face(self, face_image, rotation_range=10, shift_range=0.1, zoom_range=0.1, flip_prob=0.5):
        """
        对人脸图像进行数据增强
        
        Args:
            face_image: 人脸图像，numpy数组
            rotation_range: 旋转角度范围
            shift_range: 平移范围
            zoom_range: 缩放范围
            flip_prob: 水平翻转概率
            
        Returns:
            augmented_face: 增强后的人脸图像，numpy数组
        """
        # 转换为PIL图像
        if isinstance(face_image, np.ndarray):
            face_image = Image.fromarray(face_image)
        
        # 定义增强变换
        augment_transform = transforms.Compose([
            transforms.RandomRotation(degrees=rotation_range),
            transforms.RandomAffine(degrees=0, translate=(shift_range, shift_range), scale=(1-zoom_range, 1+zoom_range)),
            transforms.RandomHorizontalFlip(p=flip_prob),
        ])
        
        # 应用增强
        augmented_face = augment_transform(face_image)
        
        # 转换回numpy数组
        augmented_face = np.array(augmented_face)
        
        return augmented_face
    
    def preprocess_batch(self, images):
        """
        预处理一批图像
        
        Args:
            images: 图像列表，每个元素为numpy数组
            
        Returns:
            processed_faces_batch: 预处理后的人脸图像批次，形状为 (batch_size, channels, height, width)
        """
        processed_faces = []
        
        for image in images:
            # 预处理图像
            faces, _ = self.preprocess_image(image)
            
            if faces:
                # 只取第一个检测到的人脸
                processed_faces.append(faces[0])
            else:
                # 如果没有检测到人脸，使用零填充
                processed_faces.append(torch.zeros(1, *self.target_size))
        
        # 堆叠成批次
        processed_faces_batch = torch.stack(processed_faces)
        
        return processed_faces_batch

# 测试代码
if __name__ == '__main__':
    # 创建预处理器实例
    preprocessor = FacePreprocessor(target_size=(48, 48), grayscale=True, normalize=True)
    
    # 加载测试图像
    import os
    test_image_path = './test_face.jpg' if os.path.exists('./test_face.jpg') else None
    
    if test_image_path:
        # 读取图像
        image = cv2.imread(test_image_path)
        
        # 检测人脸
        faces = preprocessor.detect_faces(image)
        print(f"检测到 {len(faces)} 个人脸")
        
        # 预处理人脸
        processed_faces, face_rects = preprocessor.preprocess_image(image)
        print(f"预处理后的人脸数量: {len(processed_faces)}")
        print(f"第一个人脸形状: {processed_faces[0].shape if processed_faces else 'None'}")
        
        # 数据增强测试
        if processed_faces:
            augmented_face = preprocessor.augment_face(np.array(image))
            print(f"增强后的人脸形状: {augmented_face.shape}")
    else:
        print("测试图像不存在，跳过测试")