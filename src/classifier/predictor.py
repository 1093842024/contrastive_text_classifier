"""分类预测模块"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from loguru import logger

from ..retrieval.faiss_index import FaissIndexManager
from ..data.corpus_builder import CorpusBuilder
from ..threshold.optimizer import ThresholdOptimizer


class ContrastiveClassifier:
    """对比学习分类器"""
    
    def __init__(
        self,
        index_manager: FaissIndexManager,
        corpus_labels: np.ndarray,
        threshold: Optional[float] = None
    ):
        """初始化分类器
        
        Args:
            index_manager: FAISS索引管理器
            corpus_labels: 语料库标签ID数组
            threshold: 相似度阈值（可选）
        """
        self.index_manager = index_manager
        self.corpus_labels = corpus_labels
        self.threshold = threshold
        
        logger.info(f"ContrastiveClassifier initialized with {len(corpus_labels)} corpus samples")
    
    def predict(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
        n_probe: int = 10,
        return_similarity: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """预测查询向量的类别
        
        Args:
            query_embeddings: 查询向量, shape=(n_queries, dimension)
            top_k: 检索的最近邻数量
            n_probe: 搜索的倒排列表数量
            return_similarity: 是否返回相似度分数
        
        Returns:
            predictions: 预测标签, shape=(n_queries,)
            similarities: 相似度分数（如果return_similarity=True）
        """
        logger.info(f"Predicting {len(query_embeddings)} queries")
        
        # 检索最近的向量
        distances, indices = self.index_manager.search(
            query_embeddings, top_k=top_k, n_probe=n_probe
        )
        
        # 获取检索结果的标签
        retrieved_labels = self.corpus_labels[indices]  # shape=(n_queries, top_k)
        
        # 投票决定最终类别
        predictions = self._vote_labels(retrieved_labels, distances)
        
        # 计算平均相似度（取最高相似度）
        max_similarities = distances[:, 0]  # 最近邻的相似度
        
        # 应用阈值过滤
        if self.threshold is not None:
            predictions[max_similarities < self.threshold] = -1
        
        logger.success(f"Prediction complete: {len(predictions)} labels predicted")
        
        if return_similarity:
            return predictions, max_similarities
        else:
            return predictions, None
    
    def _vote_labels(self, retrieved_labels: np.ndarray, distances: np.ndarray) -> np.ndarray:
        """对检索结果进行投票
        
        Args:
            retrieved_labels: 检索到的标签, shape=(n_queries, top_k)
            distances: 相似度分数, shape=(n_queries, top_k)
        
        Returns:
            predictions: 最终预测标签
        """
        n_queries = retrieved_labels.shape[0]
        predictions = np.zeros(n_queries, dtype=int)
        
        for i in range(n_queries):
            labels = retrieved_labels[i]
            sims = distances[i]
            
            # 加权投票（相似度作为权重）
            label_weights = {}
            for label, sim in zip(labels, sims):
                label_weights[label] = label_weights.get(label, 0) + sim
            
            # 选择权重最高的标签
            if label_weights:
                predictions[i] = max(label_weights.items(), key=lambda x: x[1])[0]
        
        return predictions
    
    def predict_with_threshold_optimization(
        self,
        query_embeddings: np.ndarray,
        val_embeddings: np.ndarray,
        val_labels: np.ndarray,
        top_k: int = 10,
        n_probe: int = 10,
        optimization_metric: str = "f1"
    ) -> Tuple[np.ndarray, float, Dict]:
        """带阈值优化的预测
        
        Args:
            query_embeddings: 查询向量
            val_embeddings: 验证集向量
            val_labels: 验证集标签
            top_k: 检索数量
            n_probe: 搜索的倒排列表数
            optimization_metric: 优化指标
        
        Returns:
            predictions: 预测标签
            best_threshold: 最优阈值
            optimization_info: 优化信息
        """
        logger.info("Predicting with threshold optimization")
        
        # 在验证集上预测
        val_predictions, val_similarities = self.predict(
            val_embeddings, top_k=top_k, n_probe=n_probe, return_similarity=True
        )
        
        # 优化阈值（使用配置文件中的阈值范围）
        from ..utils.config import load_config
        config = load_config()
        threshold_config = config.get("threshold", {})
        optimizer = ThresholdOptimizer(
            min_threshold=threshold_config.get("min_threshold", 0.3),
            max_threshold=threshold_config.get("max_threshold", 0.9),
            step=threshold_config.get("optimization_step", 0.01),
            optimization_metric=optimization_metric
        )
        best_threshold, best_score = optimizer.optimize(
            val_similarities, val_predictions, val_labels
        )
        
        # 使用最优阈值在查询集上预测
        self.threshold = best_threshold
        predictions, similarities = self.predict(
            query_embeddings, top_k=top_k, n_probe=n_probe, return_similarity=True
        )
        
        optimization_info = {
            "best_threshold": best_threshold,
            "best_score": best_score,
            "optimization_metric": optimization_metric
        }
        
        return predictions, best_threshold, optimization_info
    
    def get_classifier_info(self) -> Dict:
        """获取分类器信息"""
        return {
            "corpus_size": len(self.corpus_labels),
            "index_info": self.index_manager.get_index_info(),
            "threshold": self.threshold
        }
