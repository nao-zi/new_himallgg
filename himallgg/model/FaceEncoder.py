import torch.nn as nn
import torch.nn.functional as F


class FaceEncoder(nn.Module):
    """
    面部特征编码器，用于对提取的面部图像特征进行编码
    """
    def __init__(self, input_dim, hidden_dim, output_dim, args):
        super(FaceEncoder, self).__init__()
        self.device = args.device
        # 卷积层
        self.conv1 = nn.Conv2d(
            in_channels=input_dim, out_channels=32, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, padding=1
        )
        self.conv3 = nn.Conv2d(
            in_channels=64, out_channels=128, kernel_size=3, padding=1
        )
        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 全连接层
        self.fc1 = nn.Linear(128 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, output_dim)
        # dropout层
        self.dropout = nn.Dropout(args.drop_rate)

    def forward(self, face_images):
        """
        前向传播

        Args:
            face_images: 面部图像张量，形状为
                (batch_size, seq_len, channels, height, width)

        Returns:
            out: 编码后的面部特征
        """
        batch_size, seq_len, channels, height, width = face_images.size()
        # 将batch和seq_len合并，以便处理
        face_images = face_images.view(
            batch_size * seq_len, channels, height, width
        )
        # 卷积层+池化层
        x = self.pool(F.relu(self.conv1(face_images)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        # 展平
        x = x.view(x.size(0), -1)
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        # 恢复batch和seq_len维度
        x = x.view(batch_size, seq_len, -1)
        return x
