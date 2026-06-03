"""种子样本阈值优化模块

基于大规模检索库的每样本阈值优化策略:
1. 搭建大规模文本检索库(百万-千万级)
2. 对每条种子样本做 top-k 召回
3. 分析召回样本的标签准确率
4. 当准确率 ≥ 95% 时扩大 k,直到降至 ~90% 时确定阈值
"""

from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from pathlib import Path
import json
from loguru import logger
from tqdm import tqdm


class SeedThresholdOptimizer:
    """种子样本阈值优化器
    
    为每条种子样本独立优化阈值,而非为整个类别设置统一阈值。
    """
    
    def __init__(
        self,
        target_precision_high: float = 0.95,
        target_precision_low: float = 0.90,
        min_k: int = 10,
        max_k: int = 1000,
        k_step: int = 10,
        min_threshold: float = 0.3,
        max_threshold: float = 0.99
    ):
        """初始化种子样本阈值优化器
        
        Args:
            target_precision_high: 高准确率目标(继续扩大k的阈值)
            target_precision_low: 低准确率目标(停止搜索的阈值)
            min_k: 最小检索数量
            max_k: 最大检索数量
            k_step: k的增长步长
            min_threshold: 最小相似度阈值
            max_threshold: 最大相似度阈值
        """
        self.target_precision_high = target_precision_high
        self.target_precision_low = target_precision_low
        self.min_k = min_k
        self.max_k = max_k
        self.k_step = k_step
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        
        logger.info(
            f"SeedThresholdOptimizer initialized: "
            f"precision_target=[{target_precision_low}, {target_precision_high}], "
            f"k_range=[{min_k}, {max_k}], threshold_range=[{min_threshold}, {max_threshold}]"
        )
    
    def optimize_seed_threshold(
        self,
        seed_embedding: np.ndarray,
        seed_label: int,
        index_search_fn: Callable,
        corpus_labels: np.ndarray,
        progress_callback: Optional[Callable] = None
    ) -> Dict:
        """为单条种子样本优化阈值
        
        Args:
            seed_embedding: 种子样本的嵌入向量, shape=(dimension,)
            seed_label: 种子样本的标签ID
            index_search_fn: 检索函数 (query, top_k) -> (distances, indices)
            corpus_labels: 检索库样本的标签数组
            progress_callback: 进度回调函数
        
        Returns:
            optimization_result: {
                'threshold': 最优阈值,
                'precision': 达到的准确率,
                'recall_k': 使用的k值,
                'search_history': 搜索历史记录
            }
        """
        seed_embedding = seed_embedding.reshape(1, -1).astype('float32')
        
        search_history = []
        current_k = self.min_k
        best_threshold = self.max_threshold
        best_precision = 1.0
        best_k = self.min_k
        
        logger.debug(f"Optimizing threshold for seed with label {seed_label}")
        
        while current_k <= self.max_k:
            # 检索 top-k 最相似的样本
            distances, indices = index_search_fn(seed_embedding, current_k)
            distances = distances[0]  # shape=(k,)
            indices = indices[0]  # shape=(k,)
            
            # 获取召回样本的标签
            retrieved_labels = corpus_labels[indices]
            
            # 计算准确率(召回样本中与种子标签相同的比例)
            correct_mask = retrieved_labels == seed_label
            
            # 从前往后累计,找到准确率刚好降到 target_precision_low 的位置
            precision_at_k = self._compute_precision_at_k(
                correct_mask, distances, current_k
            )
            
            # 记录搜索历史
            search_history.append({
                'k': current_k,
                'precision@k': precision_at_k['overall_precision'],
                'threshold@k': precision_at_k['threshold_at_k']
            })
            
            overall_precision = precision_at_k['overall_precision']
            threshold_at_k = precision_at_k['threshold_at_k']
            
            logger.debug(
                f"k={current_k}, precision={overall_precision:.3f}, "
                f"threshold={threshold_at_k:.3f}"
            )
            
            # 判断是否满足条件
            if overall_precision >= self.target_precision_high:
                # 准确率足够高,继续扩大 k
                best_threshold = threshold_at_k
                best_precision = overall_precision
                best_k = current_k
                current_k += self.k_step
                
                if progress_callback:
                    progress_callback(current_k, overall_precision, threshold_at_k)
                    
            elif overall_precision >= self.target_precision_low:
                # 准确率在目标区间,找到最优阈值
                best_threshold = threshold_at_k
                best_precision = overall_precision
                best_k = current_k
                break
                
            else:
                # 准确率过低,停止搜索,使用上一次的阈值
                break
        
        # 如果整个检索过程准确率都 > target_precision_high,使用 max_k 的阈值
        if best_k == self.max_k and overall_precision >= self.target_precision_high:
            logger.warning(
                f"Precision still high ({overall_precision:.3f}) at max_k={self.max_k}, "
                f"consider increasing max_k"
            )
        
        # 确保阈值在合理范围内
        best_threshold = max(self.min_threshold, min(self.max_threshold, best_threshold))
        
        result = {
            'threshold': float(best_threshold),
            'precision': float(best_precision),
            'recall_k': int(best_k),
            'search_history': search_history
        }
        
        logger.debug(
            f"Seed optimization complete: threshold={best_threshold:.4f}, "
            f"precision={best_precision:.3f}, k={best_k}"
        )
        
        return result
    
    def _compute_precision_at_k(
        self,
        correct_mask: np.ndarray,
        distances: np.ndarray,
        k: int
    ) -> Dict:
        """计算 top-k 的准确率和阈值
        
        Args:
            correct_mask: 布尔数组,表示每个召回样本是否标签正确
            distances: 相似度分数数组
            k: 当前检索的 k 值
        
        Returns:
            {
                'overall_precision': 整体准确率,
                'threshold_at_k': 第k个样本的相似度(作为阈值)
            }
        """
        # 整体准确率
        overall_precision = correct_mask.sum() / k
        
        # 第 k 个样本的相似度作为阈值
        threshold_at_k = distances[k - 1] if k <= len(distances) else distances[-1]
        
        return {
            'overall_precision': float(overall_precision),
            'threshold_at_k': float(threshold_at_k)
        }
    
    def optimize_all_seeds(
        self,
        seed_embeddings: np.ndarray,
        seed_labels: np.ndarray,
        index_search_fn: Callable,
        corpus_labels: np.ndarray,
        show_progress: bool = True
    ) -> Dict[int, Dict]:
        """为所有种子样本优化阈值
        
        Args:
            seed_embeddings: 种子样本嵌入矩阵, shape=(n_seeds, dimension)
            seed_labels: 种子样本标签数组, shape=(n_seeds,)
            index_search_fn: 检索函数
            corpus_labels: 检索库标签数组
            show_progress: 是否显示进度条
        
        Returns:
            seed_thresholds: {seed_index: optimization_result}
        """
        n_seeds = len(seed_labels)
        logger.info(f"Optimizing thresholds for {n_seeds} seed samples")
        
        seed_thresholds = {}
        
        iterator = tqdm(range(n_seeds), desc="Optimizing seed thresholds") if show_progress else range(n_seeds)
        
        for idx in iterator:
            seed_embedding = seed_embeddings[idx]
            seed_label = seed_labels[idx]
            
            result = self.optimize_seed_threshold(
                seed_embedding=seed_embedding,
                seed_label=seed_label,
                index_search_fn=index_search_fn,
                corpus_labels=corpus_labels
            )
            
            seed_thresholds[idx] = result
        
        # 统计优化结果
        thresholds = [r['threshold'] for r in seed_thresholds.values()]
        precisions = [r['precision'] for r in seed_thresholds.values()]
        
        logger.success(
            f"All seeds optimized: "
            f"threshold_mean={np.mean(thresholds):.4f}, "
            f"threshold_std={np.std(thresholds):.4f}, "
            f"precision_mean={np.mean(precisions):.3f}"
        )
        
        return seed_thresholds
    
    def get_optimizer_info(self) -> Dict:
        """获取优化器信息"""
        return {
            'target_precision_high': self.target_precision_high,
            'target_precision_low': self.target_precision_low,
            'k_range': [self.min_k, self.max_k],
            'threshold_range': [self.min_threshold, self.max_threshold]
        }
