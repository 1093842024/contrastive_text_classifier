"""大规模文本检索库管理器

支持百万至千万级文本样本的索引构建和检索。
"""

from pathlib import Path
from typing import List, Optional, Tuple, Dict
import numpy as np
import faiss
faiss.omp_set_num_threads(1)  # Disable parallelism for stability
from loguru import logger


class LargeScaleIndexManager:
    """大规模FAISS索引管理器
    
    支持百万级-千万级样本的高效索引构建和检索。
    使用IVF（倒排索引）+ PQ（乘积量化）以平衡速度和内存。
    """
    
    def __init__(
        self,
        dimension: int,
        index_type: str = "IVFPQ",
        n_list: int = 4096,
        n_probe: int = 128,
        m: int = 64,
        n_bits: int = 8,
        use_gpu: bool = False
    ):
        """初始化大规模索引管理器
        
        Args:
            dimension: 向量维度
            index_type: 索引类型 (IVFPQ, IVFFlat, HNSW)
            n_list: 倒排列表数量（IVF）
            n_probe: 搜索时访问的倒排列表数（IVF）
            m: 子向量数量（PQ）
            n_bits: 每个子向量的比特数（PQ）
            use_gpu: 是否使用GPU
        """
        self.dimension = dimension
        self.index_type = index_type
        self.n_list = n_list
        self.n_probe = n_probe
        self.m = m
        self.n_bits = n_bits
        self.use_gpu = use_gpu
        self.index = None
        self.is_trained = False
        
        logger.info(
            f"LargeScaleIndexManager initialized: type={index_type}, "
            f"dimension={dimension}, n_list={n_list}, n_probe={n_probe}"
        )
    
    def build_index(
        self,
        embeddings: np.ndarray,
        train_size: Optional[int] = None,
        show_progress: bool = True
    ) -> None:
        """构建大规模索引
        
        Args:
            embeddings: 向量数组, shape=(n_samples, dimension)
            train_size: 训练集大小（None=自动选择）
            show_progress: 是否显示进度
        """
        n_samples = embeddings.shape[0]
        embeddings = embeddings.astype('float32')
        
        logger.info(f"Building {self.index_type} index with {n_samples:,} vectors")
        
        # 训练集大小（FAISS推荐至少 39 * n_list）
        if train_size is None:
            train_size = max(39 * self.n_list, n_samples // 10)
            train_size = min(train_size, n_samples)
        
        logger.info(f"Using {train_size:,} samples for training")
        
        # 采样训练数据
        if train_size < n_samples:
            train_indices = np.random.choice(n_samples, train_size, replace=False)
            train_data = embeddings[train_indices]
        else:
            train_data = embeddings
        
        # 构建索引
        if self.index_type == "IVFPQ":
            # IVF + PQ，内存效率最高
            quantizer = faiss.IndexFlatIP(self.dimension)
            
            # 确保参数合法
            actual_n_list = min(self.n_list, n_samples // 39)
            actual_n_list = max(actual_n_list, 1)
            actual_m = self.m
            
            # M 必须能整除 dimension
            while self.dimension % actual_m != 0:
                actual_m -= 1
            
            logger.info(
                f"Creating IVF-PQ index: n_list={actual_n_list}, "
                f"m={actual_m}, n_bits={self.n_bits}"
            )
            
            self.index = faiss.IndexIVFPQ(
                quantizer, self.dimension, actual_n_list,
                actual_m, self.n_bits, faiss.METRIC_INNER_PRODUCT
            )
            
            # 训练
            logger.info("Training IVF-PQ index...")
            self.index.train(train_data)
            self.is_trained = True
            
        elif self.index_type == "IVFFlat":
            # IVF + Flat，精度更高但内存占用大
            quantizer = faiss.IndexFlatIP(self.dimension)
            actual_n_list = min(self.n_list, n_samples // 39)
            actual_n_list = max(actual_n_list, 1)
            
            logger.info(f"Creating IVF-Flat index: n_list={actual_n_list}")
            
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, actual_n_list,
                faiss.METRIC_INNER_PRODUCT
            )
            
            # 训练
            logger.info("Training IVF-Flat index...")
            self.index.train(train_data)
            self.is_trained = True
            
        elif self.index_type == "HNSW":
            # HNSW，速度最快但内存占用最大
            logger.info("Creating HNSW index...")
            
            # HNSW参数
            M = 64  # 每个节点的连接数
            efConstruction = 200  # 构建时的搜索宽度
            
            self.index = faiss.IndexHNSWFlat(self.dimension, M)
            self.index.hnsw.efConstruction = efConstruction
            self.index.hnsw.metric_type = faiss.METRIC_INNER_PRODUCT
            
            self.is_trained = True  # HNSW不需要训练
            
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        # 添加向量（分批添加以避免内存溢出）
        batch_size = 100000
        logger.info(f"Adding vectors in batches of {batch_size:,}...")
        
        for i in range(0, n_samples, batch_size):
            end = min(i + batch_size, n_samples)
            batch = embeddings[i:end]
            self.index.add(batch)
            
            if show_progress and (i // batch_size) % 10 == 0:
                logger.info(f"  Progress: {end:,} / {n_samples:,} vectors added")
        
        logger.success(
            f"Index built successfully: {self.index.ntotal:,} total vectors"
        )
    
    def search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """搜索最相似的向量
        
        Args:
            query_embeddings: 查询向量, shape=(n_queries, dimension)
            top_k: 返回的最相似向量数量
        
        Returns:
            distances: 相似度分数, shape=(n_queries, top_k)
            indices: 向量索引, shape=(n_queries, top_k)
        """
        if self.index is None or not self.is_trained:
            raise RuntimeError("Index not built or trained")
        
        query_embeddings = query_embeddings.astype('float32')
        
        # 设置搜索参数
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = min(self.n_probe, self.n_list)
        
        distances, indices = self.index.search(query_embeddings, top_k)
        
        return distances, indices
    
    def create_search_function(self, corpus_labels: np.ndarray):
        """创建检索函数（用于种子样本阈值优化）
        
        Args:
            corpus_labels: 检索库样本的标签数组
        
        Returns:
            search_fn: 检索函数 (query_embedding, top_k) -> (distances, indices)
        """
        def search_fn(query_embedding: np.ndarray, top_k: int):
            return self.search(query_embedding, top_k)
        
        return search_fn
    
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
        
        logger.success(
            f"Index loaded from {path}, total vectors: {self.index.ntotal:,}"
        )
    
    def get_index_info(self) -> Dict:
        """获取索引信息"""
        info = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "is_trained": self.is_trained,
            "n_list": self.n_list,
            "n_probe": self.n_probe,
        }
        
        if self.index is not None:
            info["ntotal"] = self.index.ntotal
        
        return info
    
    def optimize_for_speed(self) -> None:
        """优化索引以提升搜索速度（牺牲一些精度）"""
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = max(self.n_probe // 2, 16)
            logger.info(f"Optimized for speed: nprobe={self.index.nprobe}")
    
    def optimize_for_accuracy(self) -> None:
        """优化索引以提升搜索精度（降低速度）"""
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = min(self.n_probe * 2, self.n_list)
            logger.info(f"Optimized for accuracy: nprobe={self.index.nprobe}")
