"""迭代种子扩充模块

核心思想：
1. 初始种子 → 阈值优化 → 评估 → 发现低覆盖类别 → 增补种子 → 重新优化 → 迭代
2. 种子选择策略：聚类中心 + 多样性采样，确保覆盖类内不同子模式
3. 每轮增补后重新优化阈值，保证精度约束

与现有 select_seed_samples 的区别：
- 现有方法：均匀随机抽样，不考虑类内分布
- 本模块：基于聚类覆盖 + 迭代增补低覆盖类别
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from loguru import logger
from tqdm import tqdm


class IterativeSeedExpander:
    """迭代种子扩充器

    工作流程：
    1. 初始种子选择（聚类中心 + 多样性采样）
    2. 阈值优化 + 评估
    3. 识别低覆盖类别
    4. 对低覆盖类别增补种子（从训练集剩余样本中选择）
    5. 重新优化阈值
    6. 重复 3-5 直到满足停止条件
    """

    def __init__(
        self,
        initial_seeds_per_label: int = 20,
        n_subclusters: int = 5,
        target_coverage: float = 0.85,
        max_iterations: int = 5,
        boost_factor: float = 1.5,
        min_cluster_size: int = 3,
        random_state: int = 42,
    ):
        """初始化

        Args:
            initial_seeds_per_label: 每个标签的初始种子数
            n_subclusters: 类内子聚类数（用于多样性采样）
            target_coverage: 目标覆盖率（低于此值的类别将被增补）
            max_iterations: 最大迭代次数
            boost_factor: 每轮增补的种子倍数
            min_cluster_size: 最小聚类大小
            random_state: 随机种子
        """
        self.initial_seeds_per_label = initial_seeds_per_label
        self.n_subclusters = n_subclusters
        self.target_coverage = target_coverage
        self.max_iterations = max_iterations
        self.boost_factor = boost_factor
        self.min_cluster_size = min_cluster_size
        self.random_state = random_state

        logger.info(
            f"IterativeSeedExpander: initial_seeds_per_label={initial_seeds_per_label}, "
            f"n_subclusters={n_subclusters}, target_coverage={target_coverage}, "
            f"max_iterations={max_iterations}, boost_factor={boost_factor}"
        )

    def select_initial_seeds(
        self,
        train_df: pd.DataFrame,
        embeddings: np.ndarray,
    ) -> pd.DataFrame:
        """选择初始种子：基于聚类中心 + 多样性采样

        对每个标签：
        1. 在类内做 n_subclusters 个子聚类
        2. 从每个子聚类中心附近选择种子
        3. 确保覆盖类内不同子模式

        Args:
            train_df: 训练集 DataFrame（需包含 'text' 和 'labels' 列）
            embeddings: 对应的嵌入矩阵

        Returns:
            seed_df: 选出的种子 DataFrame
        """
        selected_indices = []
        n_labels = train_df['labels'].nunique()
        seeds_per_label = self.initial_seeds_per_label
        per_cluster = max(1, seeds_per_label // self.n_subclusters)

        for label in train_df['labels'].unique():
            label_mask = (train_df['labels'].values == label)
            label_embs = embeddings[label_mask]
            label_indices = np.where(label_mask)[0]

            if len(label_embs) == 0:
                continue

            if len(label_embs) < seeds_per_label:
                # 样本不够，全选
                selected_indices.extend(label_indices)
                continue

            # 类内子聚类
            actual_clusters = min(self.n_subclusters, len(label_embs))
            kmeans = MiniBatchKMeans(
                n_clusters=actual_clusters,
                random_state=self.random_state,
                batch_size=256,
            )
            cluster_labels = kmeans.fit_predict(label_embs)

            for cluster_id in range(actual_clusters):
                cluster_mask = (cluster_labels == cluster_id)
                cluster_embs = label_embs[cluster_mask]
                cluster_local_indices = np.where(cluster_mask)[0]

                if len(cluster_embs) < self.min_cluster_size:
                    continue

                # 计算到簇中心的距离，选最近的
                center = kmeans.cluster_centers_[cluster_id].reshape(1, -1)
                # 归一化后计算余弦相似度
                cluster_norm = cluster_embs / (np.linalg.norm(cluster_embs, axis=1, keepdims=True) + 1e-8)
                center_norm = center / (np.linalg.norm(center) + 1e-8)
                sims = np.dot(cluster_norm, center_norm.T).flatten()

                top_k = min(per_cluster, len(cluster_local_indices))
                top_local = np.argsort(sims)[-top_k:]
                selected_indices.extend(label_indices[cluster_local_indices[top_local]])

        seed_df = train_df.iloc[selected_indices].reset_index(drop=True)
        logger.info(
            f"Initial seed selection: {len(seed_df)} seeds from {n_labels} labels "
            f"(target {seeds_per_label}/label, {self.n_subclusters} subclusters)"
        )
        return seed_df

    def expand_seeds(
        self,
        train_df: pd.DataFrame,
        embeddings: np.ndarray,
        current_seed_df: pd.DataFrame,
        per_label_metrics: Dict[int, Dict],
    ) -> pd.DataFrame:
        """对低覆盖类别增补种子

        Args:
            train_df: 训练集 DataFrame
            embeddings: 训练集嵌入矩阵
            current_seed_df: 当前种子 DataFrame
            per_label_metrics: {label: {coverage, accuracy, n_samples}}

        Returns:
            new_seed_df: 增补后的种子 DataFrame
        """
        # 找出低覆盖类别
        low_coverage_labels = []
        for label, metrics in per_label_metrics.items():
            if metrics.get('coverage', 0) < self.target_coverage:
                low_coverage_labels.append(label)

        if not low_coverage_labels:
            logger.info("All labels meet target coverage, no expansion needed")
            return current_seed_df

        logger.info(f"Low coverage labels (<{self.target_coverage}): {low_coverage_labels}")

        # 对低覆盖类别增补种子
        current_seed_texts = set(current_seed_df['text'].tolist())
        new_seed_dfs = [current_seed_df]

        for label in low_coverage_labels:
            label_mask = (train_df['labels'].values == label)
            label_df = train_df[label_mask]
            # 排除已经是种子的
            remaining = label_df[~label_df['text'].isin(current_seed_texts)]

            if len(remaining) == 0:
                continue

            # 计算需要增补的数量
            current_count = len(current_seed_df[current_seed_df['labels'] == label])
            target_count = int(current_count * self.boost_factor)
            n_add = max(1, target_count - current_count)
            n_add = min(n_add, len(remaining))

            # 从剩余样本中选择：优先选择聚类中心附近的
            remaining_indices = remaining.index.tolist()
            remaining_embs = embeddings[remaining_indices]

            if len(remaining_embs) > self.n_subclusters:
                # 用子聚类选择多样性种子
                actual_clusters = min(self.n_subclusters, len(remaining_embs))
                kmeans = MiniBatchKMeans(
                    n_clusters=actual_clusters,
                    random_state=self.random_state,
                    batch_size=256,
                )
                cluster_labels = kmeans.fit_predict(remaining_embs)

                per_cluster = max(1, n_add // actual_clusters)
                add_indices = []
                for cluster_id in range(actual_clusters):
                    cluster_mask = (cluster_labels == cluster_id)
                    cluster_embs = remaining_embs[cluster_mask]
                    cluster_local_indices = np.where(cluster_mask)[0]

                    if len(cluster_embs) == 0:
                        continue

                    center = kmeans.cluster_centers_[cluster_id].reshape(1, -1)
                    cluster_norm = cluster_embs / (np.linalg.norm(cluster_embs, axis=1, keepdims=True) + 1e-8)
                    center_norm = center / (np.linalg.norm(center) + 1e-8)
                    sims = np.dot(cluster_norm, center_norm.T).flatten()

                    top_k = min(per_cluster, len(cluster_local_indices))
                    top_local = np.argsort(sims)[-top_k:]
                    add_indices.extend([remaining_indices[i] for i in cluster_local_indices[top_local]])

                new_seed_dfs.append(train_df.iloc[add_indices])
            else:
                # 样本太少，直接全选
                n_sample = min(n_add, len(remaining))
                new_seed_dfs.append(remaining.sample(n=n_sample, random_state=self.random_state))

        new_seed_df = pd.concat(new_seed_dfs, ignore_index=True)
        n_added = len(new_seed_df) - len(current_seed_df)
        logger.info(f"Expanded seeds: {len(current_seed_df)} → {len(new_seed_df)} (+{n_added})")

        return new_seed_df

    def get_expander_info(self) -> Dict:
        """获取扩充器信息"""
        return {
            'initial_seeds_per_label': self.initial_seeds_per_label,
            'n_subclusters': self.n_subclusters,
            'target_coverage': self.target_coverage,
            'max_iterations': self.max_iterations,
            'boost_factor': self.boost_factor,
        }
