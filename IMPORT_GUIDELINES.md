# 导入规范文档

## 1. 概述

本文档定义了项目中Python代码的导入规范，旨在确保代码的一致性、可读性和可维护性，同时避免常见的导入问题，如循环导入、模块路径错误等。

## 2. 导入类型

### 2.1 标准库导入

- 所有标准库导入应放在文件顶部，单独分组
- 按字母顺序排列

示例：
```python
import argparse
import logging
import os
import sys
```

### 2.2 第三方库导入

- 第三方库导入应放在标准库导入之后，单独分组
- 按字母顺序排列

示例：
```python
import numpy as np
import torch
from sklearn.metrics import f1_score
```

### 2.3 项目内部导入

- 项目内部导入应放在第三方库导入之后，单独分组
- 优先使用相对导入（同一包内），然后是绝对导入
- 按字母顺序排列

示例：
```python
# 绝对导入
import himallgg
from himallgg import Coach, Dataset

# 相对导入（同一包内）
from .utils import get_logger
```

## 3. 导入风格

### 3.1 单行导入

- 每个导入语句只导入一个模块或对象
- 避免在同一行导入多个对象

推荐：
```python
from himallgg import Coach
from himallgg import Dataset
```

不推荐：
```python
from himallgg import Coach, Dataset  # 不推荐
```

### 3.2 分组导入

- 对于同一模块的多个对象，可以使用分组导入
- 但每个组应按字母顺序排列

示例：
```python
from himallgg.model import (
    Classifier,
    ContextualEncoder,
    EdgeAtt,
    FaceEncoder,
    GCN,
    LGGCN
)
```

## 4. 包结构与导出

### 4.1 __init__.py 文件

- 每个包目录必须包含 __init__.py 文件
- __init__.py 文件应明确导出包内的公共API
- 使用 __all__ 列表定义公共API，确保明确性

示例：
```python
# 导出包内的主要模块和类
from himallgg.Coach import Coach
from himallgg.Dataset import Dataset

__all__ = [
    'Coach',
    'Dataset'
]
```

### 4.2 避免循环导入

- 设计模块时，应避免循环依赖
- 如果无法避免，考虑重构代码结构
- 或使用延迟导入（在函数内部导入）

## 5. 导入路径

- 所有导入路径应使用点号(.)分隔，不使用反斜杠(\)或斜杠(/)  
- 避免使用相对路径的父目录导入（如 `from .. import module`），除非必要
- 确保导入路径与文件系统结构一致

## 6. 依赖管理

### 6.1 requirements.txt

- 所有项目依赖应在 requirements.txt 文件中明确列出
- 每个依赖应指定确切版本
- 按字母顺序排列
- 分组管理不同类型的依赖

示例：
```txt
# 深度学习框架
torch==1.12.0+cu116
torchvision==0.13.0+cu116

# 自然语言处理
transformers==4.26.1
```

### 6.2 虚拟环境

- 推荐使用虚拟环境隔离项目依赖
- 确保开发环境与生产环境的依赖版本一致

## 7. 常见导入问题及解决方案

### 7.1 模块导入错误

- 检查模块路径是否正确
- 确保包目录包含 __init__.py 文件
- 检查 PYTHONPATH 是否包含项目根目录

### 7.2 循环导入

- 重构代码结构，将共享功能提取到独立模块
- 使用延迟导入（在函数内部导入）
- 调整导入顺序

### 7.3 依赖项缺失

- 运行 `pip install -r requirements.txt` 安装所有依赖
- 确保依赖版本与环境兼容

### 7.4 命名导出与默认导出混淆

- 明确区分命名导出和默认导出
- 在 __init__.py 文件中明确导出公共API
- 使用 __all__ 列表定义可导出的名称

## 8. 验证和测试

- 定期运行 `python -m pytest` 测试所有导入
- 使用静态分析工具（如 mypy、pylint）检查导入问题
- 在不同环境中测试导入，确保兼容性

## 9. 最佳实践

- 保持导入语句简洁明了
- 避免导入未使用的模块或对象
- 定期清理和优化导入语句
- 遵循PEP 8编码规范
- 为导入添加必要的注释，特别是对于复杂的导入路径

## 10. 结论

遵循本导入规范可以有效避免常见的导入问题，提高代码的可读性和可维护性。所有项目成员应严格遵守本规范，并在代码审查过程中检查导入语句是否符合要求。