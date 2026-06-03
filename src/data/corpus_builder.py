"""语料库构建模块 - K-means聚类"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.cluster import KMeans
from loguru import logger


class CorpusBuilder:
    """语料库构建器 - 使用K-means聚类"""
    
    def __init__(self, n_clusters_per_class: int = 200, random_seed: int = 42):
        """初始化语料库构建器
        
        Args:
            n_clusters_per_class: 每个类别的聚类数
            random_seed: 随机种子
        """
        self.n_clusters_per_class = n_clusters_per_class
        self.random_seed = random_seed
        self.cluster_models: Dict[int, KMeans] = {}
        self.cluster_centers: Dict[int, np.ndarray] = {}
        self.cluster_label_ids: Dict[int, List[int]] = {}  # 聚类到类别ID的映射
        
        logger.info(f"CorpusBuilder initialized: {n_clusters_per_class} clusters per class")
    
    def build_corpus(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        perplexity_scores: Optional[np.ndarray] = None,
        min_perplexity: float = 0.0,
        max_perplexity: float = 100.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """构建语料库
        
        Args:
            embeddings: 文本嵌入向量, shape=(n_samples, dimension)
            labels: 标签ID数组, shape=(n_samples,)
            perplexity_scores: 困惑度分数（可选）
            min_perplexity: 最小困惑度阈值
            max_perplexity: 最大困惑度阈值
        
        Returns:
            corpus_embeddings: 语料库向量, shape=(n_clusters, dimension)
            corpus_labels: 语料库标签ID, shape=(n_clusters,)
        """
        unique_labels = np.unique(labels)
        logger.info(f"Building corpus for {len(unique_labels)} classes")
        
        # 过滤困惑度
        if perplexity_scores is not None:
            mask = (perplexity_scores >= min_perplexity) & (perplexity_scores <= max_perplexity)
            embeddings = embeddings[mask]
            labels = labels[mask]
            perplexity_scores = perplexity_scores[mask]
            logger.info(f"Filtered to {len(labels)} samples by perplexity")
        
        all_centers = []
        all_label_ids = []
        
        # 为每个类别单独聚类
        for label_id in unique_labels:
            # 获取该类别的数据
            mask = labels == label_id
            class_embeddings = embeddings[mask]
            
            n_samples = len(class_embeddings)
            n_clusters = min(self.n_clusters_per_class, n_samples)
            n_clusters = max(n_clusters, 1)
            
            logger.info(f"Clustering label {label_id}: {n_samples} samples -> {n_clusters} clusters")
            
            # K-means聚类
            kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=self.random_seed,
                n_init=10,
                max_iter=300
            )
            
            kmeans.fit(class_embeddings)
            
            # 保存聚类中心和标签
            centers = kmeans.cluster_centers_
            all_centers.append(centers)
            all_label_ids.extend([label_id] * n_clusters)
            
            # 保存模型和映射
            self.cluster_models[label_id] = kmeans
            self.cluster_centers[label_id] = centers
            self.cluster_label_ids[label_id] = [label_id] * n_clusters
        
        # 合并所有聚类中心
        corpus_embeddings = np.vstack(all_centers)
        corpus_labels = np.array(all_label_ids)
        
        logger.success(f"Corpus built: {len(corpus_labels)} total clusters across {len(unique_labels)} classes")
        
        return corpus_embeddings, corpus_labels
    
    def predict_cluster(self, embeddings: np.ndarray, label_id: int) -> np.ndarray:
        """预测向量所属的聚类
        
        Args:
            embeddings: 查询向量, shape=(n_queries, dimension)
            label_id: 类别ID
        
        Returns:
            cluster_ids: 聚类ID数组, shape=(n_queries,)
        """
        if label_id not in self.cluster_models:
            raise ValueError(f"Label {label_id} not in corpus")
        
        return self.cluster_models[label_id].predict(embeddings)
    
    def get_corpus_stats(self) -> Dict:
        """获取语料库统计信息"""
        stats = {
            "n_classes": len(self.cluster_models),
            "n_clusters_per_class": self.n_clusters_per_class,
            "total_clusters": sum(len(ids) for ids in self.cluster_label_ids.values()),
            "clusters_per_label": {
                label_id: len(ids) 
                for label_id, ids in self.cluster_label_ids.items()
            }
        }
        
        return stats
