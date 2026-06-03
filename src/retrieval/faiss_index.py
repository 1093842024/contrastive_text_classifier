"""FAISS向量检索模块"""

from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import faiss
faiss.omp_set_num_threads(1)  # Disable parallelism for stability
from loguru import logger


class FaissIndexManager:
    """FAISS索引管理器"""
    
    def __init__(self, dimension: int, index_type: str = "IVFFlat", n_list: int = 100):
        """初始化FAISS索引
        
        Args:
            dimension: 向量维度
            index_type: 索引类型 (Flat, IVFFlat, IVFPQ)
            n_list: 倒排列表数量（仅IVF类型）
        """
        self.dimension = dimension
        self.index_type = index_type
        self.n_list = n_list
        self.index = None
        self.is_trained = False
        
        logger.info(f"Initializing FAISS index: type={index_type}, dimension={dimension}, n_list={n_list}")
    
    def build_index(self, embeddings: np.ndarray) -> None:
        """构建索引
        
        Args:
            embeddings: 向量数组, shape=(n_samples, dimension)
        """
        n_samples = embeddings.shape[0]
        logger.info(f"Building {self.index_type} index with {n_samples} vectors")
        
        # 确保数据类型正确
        embeddings = embeddings.astype('float32')
        
        if self.index_type == "Flat":
            # 朴素搜索，精确但较慢
            self.index = faiss.IndexFlatIP(self.dimension)
            self.is_trained = True
            
        elif self.index_type == "IVFFlat":
            # 倒排索引，速度和精度的平衡
            quantizer = faiss.IndexFlatIP(self.dimension)
            # FAISS recommends at least 39 * n_list training points
            # Use sqrt(n_samples) as a good default, capped by config
            import math
            max_n_list = n_samples // 39  # FAISS recommendation
            default_n_list = int(math.sqrt(n_samples))  # sqrt heuristic
            n_list = min(self.n_list, max_n_list, default_n_list)
            n_list = max(n_list, 1)  # 至少为1
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, n_list, faiss.METRIC_INNER_PRODUCT)
            
            # 训练索引
            logger.info(f"Training IVF index with {n_list} clusters (max={max_n_list}, samples={n_samples})")
            self.index.train(embeddings)
            self.is_trained = True
            
        elif self.index_type == "IVFPQ":
            # 乘积量化，更节省内存
            quantizer = faiss.IndexFlatIP(self.dimension)
            n_list = min(self.n_list, n_samples // 10)
            n_list = max(n_list, 1)
            m = 8  # 子向量数量
            n_bits = 8  # 每个子向量的比特数
            self.index = faiss.IndexIVFPQ(quantizer, self.dimension, n_list, m, n_bits)
            
            logger.info(f"Training IVF-PQ index with {n_list} clusters, m={m}")
            self.index.train(embeddings)
            self.is_trained = True
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        # 添加向量
        self.index.add(embeddings)
        logger.success(f"Index built successfully, total vectors: {self.index.ntotal}")
    
    def search(self, query_embeddings: np.ndarray, top_k: int = 10, n_probe: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """搜索最相似的向量
        
        Args:
            query_embeddings: 查询向量, shape=(n_queries, dimension)
            top_k: 返回的最相似向量数量
            n_probe: 搜索的倒排列表数量（仅IVF类型）
        
        Returns:
            distances: 相似度分数, shape=(n_queries, top_k)
            indices: 向量索引, shape=(n_queries, top_k)
        """
        if self.index is None or not self.is_trained:
            raise RuntimeError("Index not built or trained")
        
        query_embeddings = query_embeddings.astype('float32')
        
        # 设置搜索参数（IVF类型）
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = min(n_probe, self.n_list)
        
        distances, indices = self.index.search(query_embeddings, top_k)
        
        return distances, indices
    
    def save(self, path: Path | str) -> None:
        """保存索引到文件"""
        if self.index is None:
            raise RuntimeError("No index to save")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, str(path))
        logger.success(f"Index saved to {path}")
    
    def load(self, path: Path | str) -> None:
        """从文件加载索引"""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Index file not found: {path}")
        
        self.index = faiss.read_index(str(path))
        self.is_trained = True
        
        logger.success(f"Index loaded from {path}, total vectors: {self.index.ntotal}")
    
    def get_index_info(self) -> dict:
        """获取索引信息"""
        info = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "is_trained": self.is_trained,
        }
        
        if self.index is not None:
            info["ntotal"] = self.index.ntotal
        
        return info
