"""评估模块"""

from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    accuracy_score
)
from loguru import logger
import pandas as pd


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(
        self,
        labels: Optional[Dict] = None,
        average_methods: List[str] = None
    ):
        """初始化评估器
        
        Args:
            labels: 标签体系字典（可选）
            average_methods: 平均方式列表
        """
        self.labels = labels
        self.average_methods = average_methods or ["macro", "micro", "weighted"]
        
        logger.info(f"ModelEvaluator initialized with {len(self.average_methods)} average methods")
    
    def evaluate(
        self,
        predictions: np.ndarray,
        true_labels: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> Dict:
        """评估模型性能
        
        Args:
            predictions: 预测标签
            true_labels: 真实标签
            target_names: 类别名称列表
        
        Returns:
            evaluation_results: 评估结果字典
        """
        logger.info(f"Evaluating {len(predictions)} predictions")
        
        # 过滤掉未知类别（-1）
        mask = predictions != -1
        filtered_preds = predictions[mask]
        filtered_true = true_labels[mask]
        
        # 计算覆盖率
        coverage = mask.sum() / len(predictions)
        
        # 基础指标
        results = {
            "coverage": coverage,
            "total_samples": len(predictions),
            "classified_samples": mask.sum(),
            "unclassified_samples": (~mask).sum()
        }
        
        # 计算准确率
        if mask.sum() > 0:
            results["accuracy"] = accuracy_score(filtered_true, filtered_preds)
        
            # 计算多种平均方式的P/R/F1
            for average in self.average_methods:
                results[f"precision_{average}"] = precision_score(
                    filtered_true, filtered_preds, average=average, zero_division=0
                )
                results[f"recall_{average}"] = recall_score(
                    filtered_true, filtered_preds, average=average, zero_division=0
                )
                results[f"f1_{average}"] = f1_score(
                    filtered_true, filtered_preds, average=average, zero_division=0
                )
        
            # 详细分类报告
            results["classification_report"] = classification_report(
                filtered_true, filtered_preds, target_names=target_names, zero_division=0
            )
            
            # 混淆矩阵
            results["confusion_matrix"] = confusion_matrix(filtered_true, filtered_preds)
        else:
            logger.warning("No samples classified (all below threshold)")
            results["accuracy"] = 0.0
            for average in self.average_methods:
                results[f"precision_{average}"] = 0.0
                results[f"recall_{average}"] = 0.0
                results[f"f1_{average}"] = 0.0
        
        logger.success(f"Evaluation complete: F1-macro={results.get('f1_macro', 0):.4f}, coverage={coverage:.4f}")
        
        return results
    
    def compare_models(
        self,
        model_results: Dict[str, Dict],
        metrics: List[str] = None
    ) -> pd.DataFrame:
        """比较多个模型的性能
        
        Args:
            model_results: {model_name: evaluation_results}
            metrics: 要比较的指标列表
        
        Returns:
            comparison_df: 比较结果DataFrame
        """
        if metrics is None:
            metrics = [f"f1_{avg}" for avg in self.average_methods]
            metrics.extend([f"precision_{avg}" for avg in self.average_methods])
            metrics.extend([f"recall_{avg}" for avg in self.average_methods])
            metrics.extend(["accuracy", "coverage"])
        
        comparison_data = []
        
        for model_name, results in model_results.items():
            row = {"model": model_name}
            for metric in metrics:
                if metric in results:
                    row[metric] = results[metric]
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        logger.info(f"Model comparison table:\n{df.to_string()}")
        
        return df
    
    def analyze_errors(
        self,
        predictions: np.ndarray,
        true_labels: np.ndarray,
        similarities: Optional[np.ndarray] = None
    ) -> Dict:
        """分析错误预测
        
        Args:
            predictions: 预测标签
            true_labels: 真实标签
            similarities: 相似度分数（可选）
        
        Returns:
            error_analysis: 错误分析结果
        """
        # 过滤有效预测
        mask = predictions != -1
        filtered_preds = predictions[mask]
        filtered_true = true_labels[mask]
        
        errors = filtered_preds != filtered_true
        error_indices = np.where(mask)[0][errors]
        
        analysis = {
            "total_errors": errors.sum(),
            "error_rate": errors.sum() / len(filtered_preds) if len(filtered_preds) > 0 else 0,
            "error_indices": error_indices
        }
        
        # 如果提供了相似度，分析错误样本的相似度分布
        if similarities is not None:
            error_sims = similarities[error_indices] if len(error_indices) > 0 else np.array([])
            correct_mask = (predictions != -1) & (predictions == true_labels)
            correct_sims = similarities[correct_mask]
            
            if len(error_sims) > 0:
                analysis["error_similarity"] = {
                    "mean": float(error_sims.mean()),
                    "std": float(error_sims.std()),
                    "min": float(error_sims.min()),
                    "max": float(error_sims.max())
                }
            
            if len(correct_sims) > 0:
                analysis["correct_similarity"] = {
                    "mean": float(correct_sims.mean()),
                    "std": float(correct_sims.std()),
                    "min": float(correct_sims.min()),
                    "max": float(correct_sims.max())
                }
        
        logger.info(f"Error analysis: {analysis['total_errors']} errors ({analysis['error_rate']:.2%})")
        
        return analysis
    
    def generate_report(
        self,
        evaluation_results: Dict,
        model_name: str,
        output_path: Optional[str] = None
    ) -> str:
        """生成评估报告
        
        Args:
            evaluation_results: 评估结果
            model_name: 模型名称
            output_path: 输出路径（可选）
        
        Returns:
            report: 报告文本
        """
        report_lines = [
            f"=" * 80,
            f"Model Evaluation Report: {model_name}",
            f"=" * 80,
            "",
            "Overall Metrics:",
            f"  Coverage: {evaluation_results.get('coverage', 0):.4f}",
            f"  Accuracy: {evaluation_results.get('accuracy', 0):.4f}",
            ""
        ]
        
        for average in self.average_methods:
            report_lines.extend([
                f"{average.upper()} Average:",
                f"  Precision: {evaluation_results.get(f'precision_{average}', 0):.4f}",
                f"  Recall: {evaluation_results.get(f'recall_{average}', 0):.4f}",
                f"  F1-Score: {evaluation_results.get(f'f1_{average}', 0):.4f}",
                ""
            ])
        
        report_lines.extend([
            f"Sample Statistics:",
            f"  Total samples: {evaluation_results.get('total_samples', 0)}",
            f"  Classified samples: {evaluation_results.get('classified_samples', 0)}",
            f"  Unclassified samples: {evaluation_results.get('unclassified_samples', 0)}",
            "",
            f"=" * 80,
            ""
        ])
        
        # 添加详细分类报告
        if "classification_report" in evaluation_results:
            report_lines.extend([
                "Detailed Classification Report:",
                evaluation_results["classification_report"],
                ""
            ])
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            logger.success(f"Report saved to {output_path}")
        
        return report
