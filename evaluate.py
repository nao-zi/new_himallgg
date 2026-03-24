import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

class Evaluator:
    def __init__(self, model, device, num_classes=6):
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.class_names = ['喜悦', '愤怒', '悲伤', '恐惧', '惊讶', '中性']
    
    def evaluate(self, dataloader):
        """
        评估模型在测试集上的性能
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                # 将数据移动到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # 获取预测结果
                outputs = self.model(batch)
                
                # 收集预测结果和真实标签
                all_preds.extend(outputs.cpu().numpy())
                all_labels.extend(batch['label_tensor'].cpu().numpy())
        
        # 计算评估指标
        metrics = self.calculate_metrics(all_preds, all_labels)
        
        return metrics, all_preds, all_labels
    
    def calculate_metrics(self, preds, labels):
        """
        计算各项评估指标
        """
        accuracy = accuracy_score(labels, preds)
        weighted_f1 = f1_score(labels, preds, average='weighted')
        macro_f1 = f1_score(labels, preds, average='macro')
        per_class_f1 = f1_score(labels, preds, average=None)
        
        metrics = {
            'accuracy': accuracy,
            'weighted_f1': weighted_f1,
            'macro_f1': macro_f1,
            'per_class_f1': per_class_f1
        }
        
        return metrics
    
    def generate_classification_report(self, preds, labels, output_file=None):
        """
        生成分类报告
        """
        report = classification_report(labels, preds, target_names=self.class_names)
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report)
        
        return report
    
    def plot_confusion_matrix(self, preds, labels, output_file=None):
        """
        绘制混淆矩阵
        """
        cm = confusion_matrix(labels, preds)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, 
                    yticklabels=self.class_names)
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.title('混淆矩阵')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return cm
    
    def analyze_performance(self, metrics):
        """
        分析模型性能
        """
        print("=== 模型性能分析 ===")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"加权F1分数: {metrics['weighted_f1']:.4f}")
        print(f"宏平均F1分数: {metrics['macro_f1']:.4f}")
        print("\n各类别F1分数:")
        for i, (class_name, f1) in enumerate(zip(self.class_names, metrics['per_class_f1'])):
            print(f"{class_name}: {f1:.4f}")
    
    def save_evaluation_results(self, metrics, preds, labels, output_dir):
        """
        保存评估结果
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存分类报告
        report_file = os.path.join(output_dir, 'classification_report.txt')
        self.generate_classification_report(preds, labels, report_file)
        
        # 保存混淆矩阵
        cm_file = os.path.join(output_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(preds, labels, cm_file)
        
        # 保存评估指标
        metrics_file = os.path.join(output_dir, 'metrics.json')
        import json
        with open(metrics_file, 'w', encoding='utf-8') as f:
            # 将numpy数组转换为列表
            metrics_dict = {k: float(v) if not isinstance(v, np.ndarray) else v.tolist() for k, v in metrics.items()}
            json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
        
        print(f"评估结果已保存到: {output_dir}")

def main():
    """
    主函数，用于测试评估器
    """
    import argparse
    from himallgg.Dataset import Dataset
    from himallgg.model.LGGCN import LGGCN
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='模型评估脚本')
    parser.add_argument('--model_path', type=str, required=True, help='模型文件路径')
    parser.add_argument('--data_path', type=str, required=True, help='测试数据路径')
    parser.add_argument('--batch_size', type=int, default=20, help='批次大小')
    parser.add_argument('--device', type=str, default='cuda', help='设备类型')
    parser.add_argument('--output_dir', type=str, default='./eval_results', help='评估结果保存目录')
    
    args = parser.parse_args()
    
    # 加载测试数据
    print(f"加载测试数据: {args.data_path}")
    test_samples = torch.load(args.data_path)
    test_dataset = Dataset(test_samples, args.batch_size)
    
    # 加载模型
    print(f"加载模型: {args.model_path}")
    model = LGGCN(args)
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    model.to(args.device)
    
    # 初始化评估器
    evaluator = Evaluator(model, args.device)
    
    # 执行评估
    print("开始评估...")
    metrics, preds, labels = evaluator.evaluate(test_dataset)
    
    # 分析性能
    evaluator.analyze_performance(metrics)
    
    # 保存评估结果
    evaluator.save_evaluation_results(metrics, preds, labels, args.output_dir)
    
    print("评估完成!")

if __name__ == '__main__':
    main()