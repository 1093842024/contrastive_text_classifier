"""快速测试种子样本阈值优化

简化版本，直接测试核心算法
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.threshold.seed_optimizer import SeedThresholdOptimizer
from src.threshold.registry import SeedThresholdRegistry


def quick_test():
    """快速测试阈值优化算法"""
    logger.info("=" * 80)
    logger.info("种子样本阈值优化快速测试")
    logger.info("=" * 80)
    
    # 模拟检索库（100个样本，每个512维向量）
    np.random.seed(42)
    corpus_size = 1000
    dimension = 512
    
    # 生成检索库的向量和标签
    logger.info("\n生成模拟检索库...")
    corpus_embeddings = np.random.randn(corpus_size, dimension).astype('float32')
    # 对向量做归一化（模拟余弦相似度）
    corpus_embeddings = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)
    
    # 生成标签（10个类别）
    n_labels = 10
    corpus_labels = np.random.randint(0, n_labels, corpus_size)
    
    # 模拟种子样本（更高质量的向量）
    logger.info("\n生成种子样本...")
    seed_size = 50
    seed_embeddings = []
    seed_labels = []
    
    for i in range(seed_size):
        # 选择一个标签
        label = i % n_labels
        
        # 从该标签的样本中选取一个作为种子
        label_indices = np.where(corpus_labels == label)[0]
        if len(label_indices) > 0:
            # 选择该标签下的一个样本，加上一些噪声
            base_idx = label_indices[0]
            noise = np.random.randn(dimension).astype('float32') * 0.3
            seed_emb = corpus_embeddings[base_idx] + noise
            seed_emb = seed_emb / np.linalg.norm(seed_emb)
            seed_embeddings.append(seed_emb)
            seed_labels.append(label)
    
    seed_embeddings = np.array(seed_embeddings)
    seed_labels = np.array(seed_labels)
    
    logger.info(f"检索库: {corpus_size} 样本")
    logger.info(f"种子样本: {seed_size} 样本")
    
    # 创建简单的索引（使用暴力搜索）
    logger.info("\n构建检索函数...")
    def simple_search(query_embedding, top_k):
        """简单的暴力搜索"""
        query = query_embedding.reshape(1, -1)
        # 计算内积（相似度）
        similarities = np.dot(corpus_embeddings, query.T).flatten()
        # 返回 top-k
        top_indices = np.argsort(-similarities)[:top_k]
        top_distances = similarities[top_indices]
        
        return top_distances.reshape(1, -1), top_indices.reshape(1, -1)
    
    # 运行阈值优化
    logger.info("\n开始阈值优化...")
    optimizer = SeedThresholdOptimizer(
        target_precision_high=0.95,
        target_precision_low=0.90,
        min_k=10,
        max_k=100,
        k_step=10,
        min_threshold=0.3,
        max_threshold=0.99
    )
    
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        index_search_fn=simple_search,
        corpus_labels=corpus_labels,
        show_progress=True
    )
    
    # 注册阈值
    logger.info("\n注册阈值...")
    registry = SeedThresholdRegistry()
    
    for idx, result in seed_thresholds.items():
        registry.register(
            seed_index=idx,
            label=seed_labels[idx],
            threshold=result['threshold'],
            precision=result['precision'],
            recall_k=result['recall_k'],
            search_history=result.get('search_history', [])
        )
    
    # 打印统计信息
    logger.info("\n" + "=" * 80)
    logger.info("实验结果:")
    stats = registry.get_statistics()
    logger.info(f"种子样本数: {stats['total_seeds']}")
    logger.info(f"标签数: {stats['n_labels']}")
    logger.info(f"阈值: mean={stats['threshold_mean']:.4f}, std={stats['threshold_std']:.4f}")
    logger.info(f"准确率: mean={stats['precision_mean']:.3f}, std={stats['precision_std']:.3f}")
    
    # 按标签统计
    for label, label_stats in stats['labels'].items():
        logger.info(
            f"  标签 {label}: {label_stats['n_seeds']} 样本, "
            f"threshold={label_stats['threshold_mean']:.4f}±{label_stats['threshold_std']:.4f}, "
            f"precision={label_stats['precision_mean']:.3f}±{label_stats['precision_std']:.3f}"
        )
    
    logger.success("\n快速测试完成!")
    
    return registry, seed_thresholds


if __name__ == "__main__":
    quick_test()
