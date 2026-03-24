#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
HiMul-LGG 项目的安装配置文件

该文件定义了项目的基本信息、依赖关系和安装选项，用于项目的安装和分发。
"""

from setuptools import setup, find_packages
import os

# 获取项目根目录
here = os.path.abspath(os.path.dirname(__file__))

# 读取项目版本信息
try:
    with open(os.path.join(here, 'VERSION')) as f:
        version = f.read().strip()
except FileNotFoundError:
    # 如果VERSION文件不存在，使用默认版本
    version = '0.1.0'

# 读取项目描述信息
try:
    with open(os.path.join(here, 'README.md'), encoding='utf-8') as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = ''

# 读取项目依赖
try:
    with open(os.path.join(here, 'requirements.txt'), encoding='utf-8') as f:
        requirements = f.read().splitlines()
except FileNotFoundError:
    requirements = []

# 过滤掉注释和空行
requirements = [req for req in requirements if req and not req.startswith('#')]

setup(
    name='himallgg',
    version=version,
    description='HiMul-LGG: A hierarchical decision fusion-based local-global graph neural network for multimodal emotion recognition in conversation',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='',
    author_email='',
    url='',
    packages=find_packages(),
    include_package_data=True,
    package_data={
        '': ['*.py', '*.md', '*.txt'],
    },
    python_requires='>=3.8',
    install_requires=requirements,
    entry_points={
        'console_scripts': [
            'himallgg-train = himallgg.train:main',
            'himallgg-predict = himallgg.prediction:main',
            'himallgg-evaluate = himallgg.evaluate:main',
            'himallgg-preprocess = himallgg.preprocess:main',
        ],
    },
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    keywords='multimodal emotion recognition, graph neural network, conversation',
)
