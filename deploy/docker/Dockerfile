# 使用官方的Python基础镜像
FROM python:3.8.16-slim-buster

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    libfreetype6 \
    && rm -rf /var/lib/apt/lists/*

# 安装Python依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 安装PyTorch和torchvision（根据CUDA版本调整）
RUN pip install --no-cache-dir torch==1.12.0+cu116 torchvision==0.13.0+cu116 -f https://download.pytorch.org/whl/torch_stable.html

# 安装PyTorch Geometric
RUN pip install --no-cache-dir torch-geometric==2.3.0
RUN pip install --no-cache-dir pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-1.12.0+cu116.html

# 复制项目文件
COPY . .

# 创建模型和日志目录
RUN mkdir -p save logs eval_results

# 设置环境变量
ENV PYTHONPATH=/app
ENV CUDA_VISIBLE_DEVICES=0

# 暴露端口（如果需要）
# EXPOSE 8000

# 命令行入口
CMD ["python", "train.py", "--help"]