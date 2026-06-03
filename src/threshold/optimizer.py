"""阈值优化模块"""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from loguru import logger
from sklearn.metrics import precision_score, recall_score, f1_score


class ThresholdOptimizer:
    """阈值优化器"""
    
    def __init__(
        self,
        min_threshold: float = 0.5,
        max_threshold: float = 0.95,
        step: float = 0.01,
        optimization_metric: str = "f1"
    ):
        """初始化阈值优化器
        
        Args:
            min_threshold: 最小阈值
            max_threshold: 最大阈值
            step: 搜索步长
            optimization_metric: 优化指标 (precision, recall, f1)
        """
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.step = step
        self.optimization_metric = optimization_metric
        self.best_threshold = None
        self.best_score = None
        
        logger.info(f"ThresholdOptimizer initialized: range=[{min_threshold}, {max_threshold}], step={step}, metric={optimization_metric}")
    
    def optimize(
        self,
        similarities: np.ndarray,
        predicted_labels: np.ndarray,
        true_labels: np.ndarray,
        average: str = "macro"
    ) -> Tuple[float, float]:
        """优化阈值
        
        Args:
            similarities: 相似度分数, shape=(n_samples,)
            predicted_labels: 阈值判定后的预测标签, shape=(n_samples,)
            true_labels: 真实标签, shape=(n_samples,)
            average: 多类别平均方式
        
        Returns:
            best_threshold: 最优阈值
            best_score: 最优分数
        """
        logger.info(f"Optimizing threshold with {len(similarities)} samples")
        
        thresholds = np.arange(self.min_threshold, self.max_threshold + self.step, self.step)
        best_threshold = self.min_threshold
        best_score = 0.0
        
        for threshold in thresholds:
            # 根据阈值调整预测
            adjusted_predictions = self._adjust_predictions(
                similarities, predicted_labels, true_labels, threshold
            )
            
            # 计算指标
            score = self._compute_score(adjusted_predictions, true_labels, average)
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        self.best_threshold = best_threshold
        self.best_score = best_score
        
        logger.success(f"Optimization complete: threshold={best_threshold:.4f}, {self.optimization_metric}={best_score:.4f}")
        
        return best_threshold, best_score
    
    def _adjust_predictions(
        self,
        similarities: np.ndarray,
        predicted_labels: np.ndarray,
        true_labels: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """根据阈值调整预测标签
        
        Args:
            similarities: 相似度分数
            predicted_labels: 原始预测标签
            true_labels: 真实标签
            threshold: 相似度阈值
        
        Returns:
            adjusted_labels: 调整后的预测标签
        """
        adjusted_labels = predicted_labels.copy()
        
        # 对于相似度低于阈值的样本，标记为-1（未知类别）
        adjusted_labels[similarities < threshold] = -1
        
        return adjusted_labels
    
    def _compute_score(
        self,
        predictions: np.ndarray,
        true_labels: np.ndarray,
        average: str
    ) -> float:
        """计算评估分数
        
        Args:
            predictions: 预测标签（可能包含-1表示未知）
            true_labels: 真实标签
            average: 平均方式
        
        Returns:
            score: 评估分数
        """
        # 过滤掉未知类别（-1）用于指标计算
        mask = predictions != -1
        
        if mask.sum() == 0:
            return 0.0
        
        filtered_preds = predictions[mask]
        filtered_true = true_labels[mask]
        
        # 计算指定指标
        if self.optimization_metric == "precision":
            score = precision_score(filtered_true, filtered_preds, average=average, zero_division=0)
        elif self.optimization_metric == "recall":
            score = recall_score(filtered_true, filtered_preds, average=average, zero_division=0)
        elif self.optimization_metric == "f1":
            score = f1_score(filtered_true, filtered_preds, average=average, zero_division=0)
        else:
            raise ValueError(f"Unsupported metric: {self.optimization_metric}")
        
        return score
    
    def optimize_per_class(
        self,
        similarities: np.ndarray,
        predicted_labels: np.ndarray,
        true_labels: np.ndarray,
        average: str = "macro"
    ) -> Dict[int, Tuple[float, float]]:
        """为每个类别优化独立阈值
        
        Args:
            similarities: 相似度分数
            predicted_labels: 预测标签
            true_labels: 真实标签
            average: 平均方式
        
        Returns:
            class_thresholds: {label_id: (threshold, score)}
        """
        unique_labels = np.unique(true_labels)
        class_thresholds = {}
        
        logger.info(f"Optimizing thresholds for {len(unique_labels)} classes")
        
        for label_id in unique_labels:
            # 获取该类别的数据
            mask = true_labels == label_id
            label_sims = similarities[mask]
            label_preds = predicted_labels[mask]
            label_true = true_labels[mask]
            
            # 优化该类别的阈值
            optimizer = ThresholdOptimizer(
                self.min_threshold,
                self.max_threshold,
                self.step,
                self.optimization_metric
            )
            
            threshold, score = optimizer.optimize(
                label_sims, label_preds, label_true, average
            )
            
            class_thresholds[label_id] = (threshold, score)
        
        logger.success(f"Per-class optimization complete for {len(class_thresholds)} classes")
        
        return class_thresholds
    
    def get_optimization_info(self) -> Dict:
        """获取优化信息"""
        return {
            "best_threshold": self.best_threshold,
            "best_score": self.best_score,
            "optimization_metric": self.optimization_metric,
            "search_range": [self.min_threshold, self.max_threshold],
            "search_step": self.step
        }
