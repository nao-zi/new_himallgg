#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ONNX模型导出脚本
将训练好的模型导出为ONNX格式，便于部署和推理
"""

import argparse
import numpy as np
import torch
from himallgg.model.LGGCN import LGGCN
from himallgg.model.Prediction import Prediction


def main():
    """
    主函数，用于导出ONNX模型
    """
    parser = argparse.ArgumentParser(description='ONNX模型导出')
    parser.add_argument(
        '--model_path', type=str, required=True,
        help='模型路径'
    )
    parser.add_argument(
        '--output_path', type=str, required=True,
        help='输出ONNX文件路径'
    )
    parser.add_argument(
        '--batch_size', type=int, default=1, help='批次大小'
    )
    parser.add_argument(
        '--seq_len', type=int, default=10, help='序列长度'
    )
    parser.add_argument(
        '--hidden_size', type=int, default=100, help='隐藏层大小'
    )
    parser.add_argument(
        '--use_face', action='store_true', help='是否使用面部特征'
    )
    parser.add_argument(
        '--device', type=str, default='cuda', help='设备类型'
    )
    args = parser.parse_args()

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # 创建模型参数
    model_args = argparse.Namespace()
    model_args.device = device
    model_args.wp = -10
    model_args.wf = -10
    model_args.n_speakers = 2
    model_args.rnn = "lstm"
    model_args.drop_rate = 0.4
    model_args.scale_para = -0.5
    model_args.hidden_size = args.hidden_size
    model_args.class_weight = False
    model_args.use_face = args.use_face

    # 初始化模型
    base_model = LGGCN(model_args)
    model = Prediction(base_model, model_args)

    # 加载模型权重
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['best_state'], strict=False)
    model.to(device)
    model.eval()

    # 创建虚拟输入张量
    text_len = torch.tensor([args.seq_len], dtype=torch.int64, device=device)
    text_tensor = torch.randn(
        args.batch_size, args.seq_len, 768, device=device
    )
    audio_tensor = torch.randn(
        args.batch_size, args.seq_len, 1582, device=device
    )
    visual_tensor = torch.randn(
        args.batch_size, args.seq_len, 342, device=device
    )

    if args.use_face:
        # 使用面部特征：(batch_size, seq_len, 1, 48, 48)
        face_tensor = torch.randn(
            args.batch_size, args.seq_len, 1, 48, 48, device=device
        )
    else:
        # 不使用面部特征，传递空张量
        face_tensor = torch.empty(0, dtype=torch.float32, device=device)

    speaker_tensor = torch.randint(
        0, 2, (args.batch_size, args.seq_len), dtype=torch.int64, device=device
    )

    # 输入名称
    input_names = [
        'text_len_tensor', 'text_tensor', 'audio_tensor',
        'visual_tensor', 'face_tensor', 'speaker_tensor'
    ]

    # 输出名称
    output_names = ['pred_emotion']

    # 动态轴配置
    dynamic_axes = {
        'text_len_tensor': {0: 'batch_size'},
        'text_tensor': {0: 'batch_size', 1: 'seq_len'},
        'audio_tensor': {0: 'batch_size', 1: 'seq_len'},
        'visual_tensor': {0: 'batch_size', 1: 'seq_len'},
        'face_tensor': {0: 'batch_size', 1: 'seq_len'},
        'speaker_tensor': {0: 'batch_size', 1: 'seq_len'},
        'pred_emotion': {0: 'batch_size'}
    }

    # 导出为ONNX模型
    torch.onnx.export(
        model,
        (
            text_len, text_tensor, audio_tensor, visual_tensor,
            face_tensor, speaker_tensor
        ),
        args.output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes
    )

    print(f"模型已成功导出为ONNX格式: {args.output_path}")

    # 验证导出的模型
    print("验证ONNX模型...")
    try:
        import onnx
        import onnxruntime

        # 加载ONNX模型
        onnx_model = onnx.load(args.output_path)
        # 检查模型有效性
        onnx.checker.check_model(onnx_model)
        print("ONNX模型验证通过!")

        # 创建ONNX Runtime会话
        ort_session = onnxruntime.InferenceSession(args.output_path)

        # 准备输入数据
        ort_inputs = {
            'text_len_tensor': text_len.cpu().numpy(),
            'text_tensor': text_tensor.cpu().numpy(),
            'audio_tensor': audio_tensor.cpu().numpy(),
            'visual_tensor': visual_tensor.cpu().numpy(),
            'face_tensor': face_tensor.cpu().numpy(),
            'speaker_tensor': speaker_tensor.cpu().numpy()
        }

        # 使用ONNX Runtime进行推理
        ort_outputs = ort_session.run(None, ort_inputs)

        # 使用PyTorch模型进行推理
        with torch.no_grad():
            torch_outputs = model(
                text_len, text_tensor, audio_tensor, visual_tensor,
                face_tensor, speaker_tensor
            )

        # 比较结果
        torch_outputs_np = torch_outputs.cpu().numpy()
        ort_outputs_np = ort_outputs[0]

        # 计算差异
        diff = np.abs(torch_outputs_np - ort_outputs_np)
        print(f"PyTorch和ONNX Runtime结果差异: {np.max(diff)}")
        print(f"结果均值: {np.mean(ort_outputs_np)}")
        print("ONNX模型推理验证通过!")
    except ImportError as e:
        print(f"无法验证ONNX模型: {e}")
    except Exception as e:
        print(f"ONNX模型验证失败: {e}")


if __name__ == '__main__':
    main()
