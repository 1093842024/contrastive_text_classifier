# 种子样本扩充与迭代优化设计文档

**文档版本**: 1.0  
**创建时间**: 2026-05-29  
**作者**: Codex CLI  

---

## 1. 概述

### 1.1 背景

在对比特征文本分类系统中，种子样本的质量和多样性直接影响模型的召回能力：
- 标签下的种子样本越多 → 文本库越丰富 → 识别多样性越高 → 召回率越高
- 当前系统已有种子样本阈值优化（`SeedThresholdOptimizer`），但缺乏种子样本本身的扩充机制

### 1.2 目标

设计并实现一套种子样本扩充与迭代优化系统：
1. **方案一**：基于聚类的种子样本自动选择（覆盖高频模式）
2. **方案二**：对漏识别样本二次聚类，降低成簇条件（覆盖长尾类型）
3. **方案三**：持续迭代优化，动态调整种子库（保证精度前提下提升召回）

### 1.3 设计原则

- **复用现有组件**：充分利用 `CorpusBuilder`、`SeedThresholdOptimizer`、`SeedThresholdRegistry`
- **分层管理**：核心种子 + 扩展种子，平衡精度与召回
- **渐进式优化**：先实现基础功能，再增强迭代机制
- **可追溯性**：每个种子样本都有明确的来源（聚类ID、原始文本）

---

## 2. 系统架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                    种子样本扩充与迭代系统                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │         SeedExpansionPipeline (总调度器)                    │  │
│  └──────────────────────────────────────────────────────────┘  │
│                          │                                       │
│         ┌────────────────┼────────────────┐                   │
│         ▼                ▼                ▼                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │ CoreSeed    │  │ Expansion   │  │ Iteration   │          │
│  │ Selector    │  │ SeedBuilder │  │ Manager     │          │
│  │ (方案一)     │  │ (方案二)     │  │ (方案三)     │          │
│  └─────────────┘  └─────────────┘  └─────────────┘          │
│         │                │                │                   │
│         └────────────────┴────────────────┘                   │
│                          │                                       │
│                          ▼                                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │          LayeredSeedRegistry (分层种子库)                   │  │
│  │  ┌────────────────┐  ┌────────────────┐                 │  │
│  │  │ Core Seeds     │  │ Expansion Seeds │                 │  │
│  │  │ (高成簇条件)   │  │ (低成簇条件)     │                 │  │
│  │  └────────────────┘  └────────────────┘                 │  │
│  └──────────────────────────────────────────────────────────┘  │
│                          │                                       │
│                          ▼                                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │           现有组件复用                                      │  │
│  │  - SeedThresholdOptimizer (阈值优化)                       │  │
│  │  - SeedThresholdRegistry (阈值注册)                         │  │
│  │  - CorpusBuilder (聚类构建)                                 │  │
│  │  - LargeScaleIndexManager (检索库)                          │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件

#### 2.2.1 SeedExpansionPipeline（总调度器）
- **职责**：协调整个种子扩充流程
- **输入**：训练数据（embeddings + labels + texts）
- **输出**：完整的分层种子库
- **流程**：
  1. 构建核心种子库
  2. 在验证集上识别漏识别样本
  3. 构建扩展种子库
  4. 注册所有种子样本并计算阈值
  5. 触发迭代优化循环

#### 2.2.2 CoreSeedSelector（核心种子选择器 - 方案一）
- **职责**：从训练样本中选择高质量的核心种子样本
- **策略**：
  - 复用 `CorpusBuilder` 的 K-means 聚类
  - 高成簇条件：最小样本数 ≥ 10
  - 选择策略：距离聚类中心最近的 K 个实际样本
- **输出**：核心种子样本列表

#### 2.2.3 ExpansionSeedBuilder（扩展种子构建器 - 方案二）
- **职责**：从漏识别样本中构建扩展种子
- **策略**：
  - 识别漏识别样本（未召回或错误分类）
  - 对漏识别样本按标签分组聚类
  - 降低成簇条件：最小样本数 ≥ 3
  - 选择策略：聚类中心向量或簇内代表样本
- **输出**：扩展种子样本列表

#### 2.2.4 IterationManager（迭代管理器 - 方案三）
- **职责**：管理种子库的持续迭代优化
- **策略**：
  - 定期批量迭代（每周/每月）
  - 或手动触发迭代
  - 动态调整种子优先级（扩展→核心）
  - 清理表现不佳的种子
- **输出**：优化后的种子库

#### 2.2.5 LayeredSeedRegistry（分层种子库）
- **职责**：管理核心种子和扩展种子的注册与查询
- **数据结构**：
  ```python
  {
    "core_seeds": {
      seed_id: {
        "embedding": np.ndarray,
        "text": str,  # 原始文本（如适用）
        "label": int,
        "threshold": float,
        "precision": float,
        "cluster_id": int,
        "source": "core",  # 来源标记
        "created_at": timestamp,
        "performance": {...}  # 表现统计
      }
    },
    "expansion_seeds": {
      # 同 core_seeds 结构
    },
    "metadata": {
      "iteration_count": int,
      "last_updated": timestamp
    }
  }
  ```

---

## 3. 详细设计

### 3.1 CoreSeedSelector（方案一实现）

#### 3.1.1 类设计

```python
class CoreSeedSelector:
    """核心种子样本选择器 - 方案一
    
    基于聚类选择高频模式的代表样本作为核心种子。
    """
    
    def __init__(
        self,
        n_clusters_per_label: int = 50,
        min_samples_per_cluster: int = 10,
        seeds_per_cluster: int = 1,
        selection_strategy: str = "nearest_to_center",  # "center_vector" | "nearest_to_center" | "top_k_nearest"
        random_seed: int = 42
    ):
        """
        Args:
            n_clusters_per_label: 每个标签的聚类数
            min_samples_per_cluster: 成簇的最小样本数（高条件）
            seeds_per_cluster: 每个聚类选择的种子数
            selection_strategy: 种子选择策略
        """
        pass
    
    def select_seeds(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        texts: Optional[np.ndarray] = None
    ) -> List[SeedSample]:
        """
        选择核心种子样本
        
        Args:
            embeddings: 训练样本嵌入向量 (n_samples, dimension)
            labels: 训练样本标签 (n_samples,)
            texts: 原始文本（可选，用于追溯）
        
        Returns:
            core_seeds: 核心种子样本列表
        """
        pass
```

#### 3.1.2 选择策略详解

| 策略 | 描述 | 适用场景 |
|------|------|---------|
| `center_vector` | 直接使用聚类中心向量作为种子（虚拟样本） | 大规模自动化构建，无文本追溯需求 |
| `nearest_to_center` | 选择距离中心最近的实际样本 | 需要文本追溯，推荐使用 |
| `top_k_nearest` | 选择聚类内 top-k 个靠近中心的样本 | 增加多样性覆盖 |

#### 3.1.3 输出数据结构

```python
@dataclass
class SeedSample:
    """种子样本数据类"""
    seed_id: int
    label: int
    embedding: np.ndarray
    text: Optional[str]
    cluster_id: int
    source: str  # "core" | "expansion"
    is_virtual: bool  # 是否为虚拟样本（聚类中心）
    distance_to_center: float
    created_at: datetime
```

---

### 3.2 ExpansionSeedBuilder（方案二实现）

#### 3.2.1 类设计

```python
class ExpansionSeedBuilder:
    """扩展种子构建器 - 方案二
    
    从漏识别样本中构建扩展种子，降低成簇条件以覆盖长尾类型。
    """
    
    def __init__(
        self,
        min_samples_per_cluster: int = 3,  # 降低成簇条件
        max_intra_cluster_distance: Optional[float] = None,  # 紧凑度阈值（可选）
        selection_strategy: str = "cluster_center_or_nearest",
        threshold_target_range: Tuple[float, float] = (0.85, 0.90)  # 降低阈值目标
    ):
        """
        Args:
            min_samples_per_cluster: 最小成簇样本数（降低条件）
            max_intra_cluster_distance: 簇内最大距离阈值（可选）
            selection_strategy: 种子选择策略
            threshold_target_range: 阈值优化目标范围（降低要求）
        """
        pass
    
    def identify_missed_samples(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        seed_registry: LayeredSeedRegistry,
        index_manager: LargeScaleIndexManager,
        corpus_labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        识别漏识别样本
        
        Args:
            embeddings: 验证集嵌入向量
            labels: 验证集标签
            seed_registry: 当前种子库
            index_manager: 检索索管里器
            corpus_labels: 检索库标签
        
        Returns:
            missed_embeddings: 漏识别样本嵌入向量
            missed_labels: 漏识别样本标签
            missed_indices: 漏识别样本在验证集中的索引
        """
        pass
    
    def build_expansion_seeds(
        self,
        missed_embeddings: np.ndarray,
        missed_labels: np.ndarray,
        missed_texts: Optional[np.ndarray] = None
    ) -> List[SeedSample]:
        """
        从漏识别样本构建扩展种子
        
        流程：
        1. 按标签分组
        2. 对每组样本聚类（降低成簇条件）
        3. 选择代表样本（聚类中心或最近的实际样本）
        4. 标记为扩展种子
        """
        pass
```

#### 3.2.2 漏识别样本识别逻辑

```python
def identify_missed_samples(...):
    """识别漏识别样本"""
    missed_embeddings = []
    missed_labels = []
    missed_indices = []
    
    for idx in range(len(embeddings)):
        query_emb = embeddings[idx:idx+1]
        true_label = labels[idx]
        
        # 检索最相似的种子样本
        distances, seed_indices = index_manager.search(query_emb, top_k=5)
        
        # 检查是否被正确召回
        is_recalled = False
        for dist, seed_idx in zip(distances[0], seed_indices[0]):
            seed_info = seed_registry.get_seed_info(seed_idx)
            seed_threshold = seed_info['threshold']
            seed_label = seed_info['label']
            
            # 检查是否超过阈值且标签匹配
            if dist >= seed_threshold and seed_label == true_label:
                is_recalled = True
                break
        
        # 如果未被召回，标记为漏识别样本
        if not is_recalled:
            missed_embeddings.append(embeddings[idx])
            missed_labels.append(labels[idx])
            missed_indices.append(idx)
    
    return (
        np.array(missed_embeddings),
        np.array(missed_labels),
        np.array(missed_indices)
    )
```

#### 3.2.3 降低成簇条件的聚类

```python
def cluster_missed_samples(
    self,
    missed_embeddings: np.ndarray,
    missed_labels: np.ndarray
):
    """对漏识别样本降低成簇条件进行聚类"""
    
    unique_labels = np.unique(missed_labels)
    all_clusters = []
    
    for label in unique_labels:
        label_embeddings = missed_embeddings[missed_labels == label]
        n_samples = len(label_embeddings)
        
        # 自适应聚类数（降低条件）
        n_clusters = max(1, n_samples // self.min_samples_per_cluster)
        
        # 如果样本数太少，直接作为一个"微型簇"
        if n_samples < self.min_samples_per_cluster:
            # 允许小簇存在（降低条件）
            cluster_center = np.mean(label_embeddings, axis=0)
            all_clusters.append({
                'center': cluster_center,
                'label': label,
                'count': n_samples,
                'is_small_cluster': True
            })
        else:
            # 正常聚类
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            kmeans.fit(label_embeddings)
            
            for cluster_id in range(n_clusters):
                cluster_mask = kmeans.labels_ == cluster_id
                cluster_embeddings = label_embeddings[cluster_mask]
                
                # 应用紧凑度检查（如果有设置）
                if self.max_intra_cluster_distance:
                    distances = cdist(
                        cluster_embeddings,
                        [kmeans.cluster_centers_[cluster_id]]
                    )
                    if np.mean(distances) > self.max_intra_cluster_distance:
                        continue  # 跳过不够紧凑的簇
                
                all_clusters.append({
                    'center': kmeans.cluster_centers_[cluster_id],
                    'label': label,
                    'count': cluster_embeddings.shape[0],
                    'is_small_cluster': False,
                    'cluster_id': cluster_id
                })
    
    return all_clusters
```

---

### 3.3 IterationManager（方案三实现）

#### 3.3.1 类设计

```python
class IterationManager:
    """迭代管理器 - 方案三
    
    管理种子库的持续迭代优化。
    """
    
    def __init__(
        self,
        iteration_trigger: str = "periodic",  # "periodic" | "manual" | "threshold_based"
        periodic_interval_days: int = 7,
        min_missed_samples_to_trigger: int = 100
    ):
        """
        Args:
            iteration_trigger: 触发策略
            periodic_interval_days: 定期迭代间隔（天）
            min_missed_samples_to_trigger: 阈值触发时的最小漏识别样本数
        """
        pass
    
    def run_iteration(
        self,
        seed_registry: LayeredSeedRegistry,
        train_data: Dict,
        val_data: Dict,
        model_config: Dict
    ) -> IterationResult:
        """
        执行一次迭代优化
        
        流程：
        1. 评估当前种子库表现
        2. 识别新的漏识别样本
        3. 构建新的扩展种子
        4. 注册并计算阈值
        5. 清理表现不佳的种子
        6. 尝试将扩展种子升级为核心种子
        """
        pass
    
    def promote_expansion_seeds(
        self,
        seed_registry: LayeredSeedRegistry,
        performance_threshold: float = 0.90
    ):
        """将表现好的扩展种子升级为核心种子"""
        pass
    
    def cleanup_underperforming_seeds(
        self,
        seed_registry: LayeredSeedRegistry,
        min_recall_count: int = 5,
        min_precision: float = 0.80
    ):
        """清理表现不佳的种子"""
        pass
```

#### 3.3.2 迭代流程详解

```python
def run_iteration(...):
    """完整迭代流程"""
    
    # 1. 评估当前种子库
    evaluation_result = self.evaluate_seed_performance(
        seed_registry, val_data
    )
    
    # 2. 识别新的漏识别样本
    missed_samples = self.identify_missed_samples(
        val_data['embeddings'],
        val_data['labels'],
        seed_registry
    )
    
    # 3. 构建新的扩展种子
    expansion_builder = ExpansionSeedBuilder()
    new_expansion_seeds = expansion_builder.build_expansion_seeds(
        missed_samples['embeddings'],
        missed_samples['labels'],
        missed_samples['texts']
    )
    
    # 4. 为新种子计算阈值
    optimizer = SeedThresholdOptimizer(
        target_precision_high=0.90,  # 扩展种子降低目标
        target_precision_low=0.85
    )
    thresholds = optimizer.optimize_all_seeds(
        new_expansion_seeds['embeddings'],
        new_expansion_seeds['labels'],
        ...
    )
    
    # 5. 注册新种子
    for seed_id, seed_data in enumerate(new_expansion_seeds):
        seed_registry.register_expansion_seed(
            seed_id=seed_id,
            embedding=seed_data['embedding'],
            label=seed_data['label'],
            threshold=thresholds[seed_id]['threshold'],
            ...
        )
    
    # 6. 清理表现不佳的种子
    self.cleanup_underperforming_seeds(seed_registry)
    
    # 7. 尝试升级扩展种子
    self.promote_expansion_seeds(seed_registry)
    
    return IterationResult(...)
```

---

### 3.4 LayeredSeedRegistry（分层种子库）

#### 3.4.1 类设计

```python
class LayeredSeedRegistry:
    """分层种子库管理器
    
    管理核心种子和扩展种子，提供统一查询接口。
    """
    
    def __init__(self):
        self.core_seeds: Dict[int, SeedInfo] = {}
        self.expansion_seeds: Dict[int, SeedInfo] = {}
        self.seed_counter: int = 0
        
    def register_core_seed(self, ...):
        """注册核心种子"""
        pass
    
    def register_expansion_seed(self, ...):
        """注册扩展种子"""
        pass
    
    def get_all_seeds(self) -> Dict[int, SeedInfo]:
        """获取所有种子（核心优先）"""
        all_seeds = {}
        all_seeds.update(self.core_seeds)
        all_seeds.update(self.expansion_seeds)
        return all_seeds
    
    def get_seeds_by_label(self, label: int) -> List[SeedInfo]:
        """获取某标签下的所有种子"""
        pass
    
    def promote_to_core(self, seed_id: int):
        """将扩展种子升级为核心种子"""
        pass
    
    def remove_seed(self, seed_id: int):
        """移除种子"""
        pass
    
    def save(self, path: str):
        """保存种子库"""
        pass
    
    def load(self, path: str):
        """加载种子库"""
        pass
```

#### 3.4.2 SeedInfo 数据结构

```python
@dataclass
class SeedInfo:
    """种子样本完整信息"""
    # 基本信息
    seed_id: int
    label: int
    embedding: np.ndarray
    text: Optional[str]
    
    # 聚类信息
    cluster_id: int
    is_virtual: bool  # 是否为虚拟样本
    distance_to_center: float
    
    # 来源信息
    source: str  # "core" | "expansion"
    created_at: datetime
    iteration_id: int  # 创建时的迭代轮次
    
    # 阈值信息
    threshold: float
    precision: float
    recall_k: int
    
    # 表现统计（用于迭代优化）
    performance: PerformanceStats
    
@dataclass
class PerformanceStats:
    """种子表现统计"""
    total_recall_count: int = 0  # 累计召回次数
    correct_recall_count: int = 0  # 正确召回次数
    last_recall_timestamp: Optional[datetime] = None
    avg_similarity: float = 0.0
    
    @property
    def actual_precision(self) -> float:
        if self.total_recall_count == 0:
            return 0.0
        return self.correct_recall_count / self.total_recall_count
```

---

### 3.5 SeedExpansionPipeline（总调度器）

#### 3.5.1 完整工作流

```python
class SeedExpansionPipeline:
    """种子扩充总管线"""
    
    def __init__(self, config: SeedExpansionConfig):
        self.config = config
        self.core_selector = CoreSeedSelector(...)
        self.expansion_builder = ExpansionSeedBuilder(...)
        self.iteration_manager = IterationManager(...)
        self.seed_registry = LayeredSeedRegistry()
        self.threshold_optimizer = SeedThresholdOptimizer(...)
    
    def run_full_pipeline(
        self,
        train_embeddings: np.ndarray,
        train_labels: np.ndarray,
        train_texts: np.ndarray,
        val_embeddings: np.ndarray,
        val_labels: np.ndarray,
        val_texts: np.ndarray
    ):
        """执行完整流程"""
        
        # 阶段1：构建核心种子库（方案一）
        logger.info("Phase 1: Building core seed library...")
        core_seeds = self.core_selector.select_seeds(
            train_embeddings, train_labels, train_texts
        )
        
        # 为核心种子计算阈值
        core_thresholds = self.threshold_optimizer.optimize_all_seeds(
            [s.embedding for s in core_seeds],
            [s.label for s in core_seeds],
            ...
        )
        
        # 注册核心种子
        for seed in core_seeds:
            self.seed_registry.register_core_seed(
                seed_id=seed.seed_id,
                embedding=seed.embedding,
                label=seed.label,
                threshold=core_thresholds[seed.seed_id]['threshold'],
                ...
            )
        
        # 构建检索库
        self._build_retrieval_index()
        
        # 阶段2：构建扩展种子库（方案二）
        logger.info("Phase 2: Building expansion seed library...")
        missed_samples = self.expansion_builder.identify_missed_samples(
            val_embeddings, val_labels, ...
        )
        
        expansion_seeds = self.expansion_builder.build_expansion_seeds(
            missed_samples['embeddings'],
            missed_samples['labels'],
            missed_samples['texts']
        )
        
        # 为扩展种子计算阈值（降低目标）
        expansion_optimizer = SeedThresholdOptimizer(
            target_precision_high=0.90,
            target_precision_low=0.85
        )
        expansion_thresholds = expansion_optimizer.optimize_all_seeds(
            [s.embedding for s in expansion_seeds],
            [s.label for s in expansion_seeds],
            ...
        )
        
        # 注册扩展种子
        for seed in expansion_seeds:
            self.seed_registry.register_expansion_seed(
                seed_id=seed.seed_id,
                embedding=seed.embedding,
                label=seed.label,
                threshold=expansion_thresholds[seed.seed_id]['threshold'],
                ...
            )
        
        # 阶段3：迭代优化（方案三）
        logger.info("Phase 3: Starting iteration loop...")
        for iteration_id in range(self.config.max_iterations):
            iteration_result = self.iteration_manager.run_iteration(
                self.seed_registry,
                train_data={'embeddings': train_embeddings, ...},
                val_data={'embeddings': val_embeddings, ...},
                model_config=self.config.model_config
            )
            
            if iteration_result.converged:
                logger.info(f"Iteration converged at round {iteration_id}")
                break
        
        # 保存最终种子库
        self.seed_registry.save(self.config.output_path)
        
        return PipelineResult(...)
```

---

## 4. 与现有系统集成

### 4.1 复用现有组件映射

| 现有组件 | 新系统中的角色 | 复用方式 |
|---------|---------------|---------|
| `CorpusBuilder` | 核心种子聚类 | 继承或组合，复用 K-means 逻辑 |
| `SeedThresholdOptimizer` | 种子阈值计算 | 直接使用，参数差异化（核心/扩展） |
| `SeedThresholdRegistry` | 种子阈值存储 | 扩展为 `LayeredSeedRegistry` |
| `LargeScaleIndexManager` | 检索库管理 | 直接使用，用于漏识别样本识别 |

### 4.2 新增文件结构

```
src/
├── seed_expansion/
│   ├── __init__.py
│   ├── core_selector.py         # CoreSeedSelector
│   ├── expansion_builder.py     # ExpansionSeedBuilder
│   ├── iteration_manager.py     # IterationManager
│   ├── layered_registry.py      # LayeredSeedRegistry
│   ├── pipeline.py              # SeedExpansionPipeline
│   └── data_structures.py       # SeedSample, SeedInfo等数据类
├── threshold/
│   ├── seed_optimizer.py        # 现有，复用
│   └── registry.py              # 现有，复用
├── retrieval/
│   └── large_scale_index.py     # 现有，复用
└── data/
    └── corpus_builder.py        # 现有，复用聚类逻辑
```

---

## 5. 配置与参数

### 5.1 核心参数表

#### CoreSeedSelector 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_clusters_per_label` | 50 | 每个标签的聚类数 |
| `min_samples_per_cluster` | 10 | 成簇最小样本数（高条件） |
| `seeds_per_cluster` | 1 | 每个聚类选择的种子数 |
| `selection_strategy` | "nearest_to_center" | 种子选择策略 |

#### ExpansionSeedBuilder 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `min_samples_per_cluster` | 3 | 成簇最小样本数（低条件） |
| `max_intra_cluster_distance` | None | 紧凑度阈值（可选） |
| `threshold_target_range` | (0.85, 0.90) | 阈值优化目标（降低） |

#### IterationManager 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `iteration_trigger` | "periodic" | 触发策略 |
| `periodic_interval_days` | 7 | 定期迭代间隔 |
| `min_missed_samples_to_trigger` | 100 | 阈值触发的最小样本数 |

#### SeedThresholdOptimizer 参数（现有，差异化使用）

| 参数 | 核心种子 | 扩展种子 | 说明 |
|------|---------|---------|------|
| `target_precision_high` | 0.95 | 0.90 | 高准确率目标 |
| `target_precision_low` | 0.90 | 0.85 | 低准确率目标 |

---

## 6. 数据流与API

### 6.1 主要数据流

```
训练数据 (embeddings + labels + texts)
    │
    ▼
CoreSeedSelector.select_seeds()
    │
    ▼
核心种子列表 [SeedSample, ...]
    │
    ▼
SeedThresholdOptimizer.optimize_all_seeds() (目标90%-95%)
    │
    ▼
LayeredSeedRegistry.register_core_seed()
    │
    ▼
构建检索库 (LargeScaleIndexManager)
    │
    ▼
在验证集识别漏识别样本
    │
    ▼
ExpansionSeedBuilder.build_expansion_seeds()
    │
    ▼
扩展种子列表 [SeedSample, ...]
    │
    ▼
SeedThresholdOptimizer.optimize_all_seeds() (目标85%-90%)
    │
    ▼
LayeredSeedRegistry.register_expansion_seed()
    │
    ▼
IterationManager.run_iteration()
    │
    ▼
持续优化循环
```

### 6.2 主要API接口

#### 6.2.1 初始化并运行完整流程

```python
from src.seed_expansion import SeedExpansionPipeline, SeedExpansionConfig

# 配置
config = SeedExpansionConfig(
    n_core_clusters_per_label=50,
    min_core_cluster_samples=10,
    min_expansion_cluster_samples=3,
    max_iterations=5,
    output_path="experiments/layered_seeds"
)

# 初始化管线
pipeline = SeedExpansionPipeline(config)

# 运行完整流程
result = pipeline.run_full_pipeline(
    train_embeddings=train_emb,
    train_labels=train_labels,
    train_texts=train_texts,
    val_embeddings=val_emb,
    val_labels=val_labels,
    val_texts=val_texts
)

# 输出
print(f"核心种子数: {result.n_core_seeds}")
print(f"扩展种子数: {result.n_expansion_seeds}")
print(f"整体召回率提升: {result.recall_improvement:.2%}")
```

#### 6.2.2 加载并使用种子库

```python
from src.seed_expansion import LayeredSeedRegistry

# 加载种子库
registry = LayeredSeedRegistry()
registry.load("experiments/layered_seeds.json")

# 获取某标签下的所有种子
seeds = registry.get_seeds_by_label(label_id=5)

# 获取所有种子（核心优先）
all_seeds = registry.get_all_seeds()

# 查看统计信息
stats = registry.get_statistics()
print(stats.summary())
```

#### 6.2.3 执行迭代优化

```python
from src.seed_expansion import IterationManager

# 初始化迭代管理器
iter_manager = IterationManager(
    iteration_trigger="periodic",
    periodic_interval_days=7
)

# 执行一次迭代
iteration_result = iter_manager.run_iteration(
    seed_registry=registry,
    train_data={'embeddings': train_emb, 'labels': train_labels, 'texts': train_texts},
    val_data={'embeddings': val_emb, 'labels': val_labels, 'texts': val_texts},
    model_config={'model_name': 'bge-small-zh'}
)

print(f"新增扩展种子: {iteration_result.n_new_seeds}")
print(f"升级为核心种子: {iteration_result.n_promoted_seeds}")
print(f"清理的种子: {iteration_result.n_removed_seeds}")
```

---

## 7. 测试与验证

### 7.1 单元测试清单

#### CoreSeedSelector 测试
- [ ] 测试聚类后种子选择逻辑
- [ ] 测试不同选择策略的输出
- [ ] 测试成簇条件过滤
- [ ] 测试虚拟样本vs实际样本

#### ExpansionSeedBuilder 测试
- [ ] 测试漏识别样本识别逻辑
- [ ] 测试降低成簇条件的聚类
- [ ] 测试小簇处理逻辑
- [ ] 测试簇质量检查

#### IterationManager 测试
- [ ] 测试迭代触发条件
- [ ] 测试种子升级逻辑
- [ ] 测试种子清理逻辑
- [ ] 测试收敛判断

#### LayeredSeedRegistry 测试
- [ ] 测试核心/扩展种子注册
- [ ] 测试种子优先级查询
- [ ] 测试种子升级/降级
- [ ] 测试保存/加载

### 7.2 集成测试清单

- [ ] 测试完整流程：核心种子构建→扩展种子构建→迭代优化
- [ ] 测试与现有检索库的集成
- [ ] 测试阈值优化器的差异化参数
- [ ] 测试大规模数据的性能

### 7.3 验收标准

| 指标 | 目标值 | 测量方法 |
|------|--------|---------|
| 核心种子准确率 | ≥ 90% | 在验证集上计算召回样本的标签准确率 |
| 扩展种子准确率 | ≥ 85% | 同上 |
| 整体召回率提升 | ≥ 10% | 对比仅使用核心种子的召回率 |
| 漏识别样本覆盖率 | ≥ 50% | 扩展种子对验证集漏识别样本的覆盖比例 |
| 迭代收敛速度 | ≤ 5轮 | 达到稳定召回率所需的迭代轮次 |

---

## 8. 风险与缓解

### 8.1 潜在风险

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| 扩展种子引入噪音 | 降低整体准确率 | 设置更低的阈值目标，增加表现监控 |
| 聚类质量不稳定 | 种子代表性差 | 增加紧凑度检查，动态调整聚类数 |
| 迭代不收敛 | 资源浪费 | 设置最大迭代轮次，监控性能阈值 |
| 检索库更新延迟 | 漏识别样本识别不准 | 每轮迭代后重建检索索引 |

### 8.2 监控指标

- **核心种子准确率趋势**：监控核心种子库的准确率变化
- **扩展种子召回统计**：监控扩展种子的实际召回效果
- **漏识别样本数量趋势**：监控每轮迭代后的漏识别样本变化
- **种子库大小增长**：监控种子库规模，防止无限制增长

---

## 9. 实施计划

### 9.1 分阶段实施

#### 阶段一：基础功能（方案一）
- 实现 `CoreSeedSelector`
- 实现 `LayeredSeedRegistry` 基础功能
- 集成现有 `SeedThresholdOptimizer`
- 编写单元测试和快速测试脚本
- **预计时间**: 2-3天

#### 阶段二：扩展功能（方案二）
- 实现 `ExpansionSeedBuilder`
- 实现漏识别样本识别逻辑
- 实现降低成簇条件的聚类
- 集成到 `SeedExpansionPipeline`
- 编写集成测试
- **预计时间**: 3-4天

#### 阶段三：迭代优化（方案三）
- 实现 `IterationManager`
- 实现种子升级/降级逻辑
- 实现迭代触发机制
- 性能监控和清理机制
- 端到端测试
- **预计时间**: 2-3天

#### 阶段四：优化与文档
- 性能优化和GPU加速
- 完整文档和示例脚本
- 生产环境部署检查
- **预计时间**: 1-2天

### 9.2 依赖关系

```
阶段一（基础）
    ↓
阶段二（扩展）← 可并行：测试编写
    ↓
阶段三（迭代）
    ↓
阶段四（优化）
```

---

## 10. 总结

本设计文档详细描述了种子样本扩充与迭代优化系统的完整架构，整合了三种方案：

1. **方案一**：通过聚类选择高频模式的代表样本作为核心种子，保证高质量
2. **方案二**：对漏识别样本降低成簇条件进行二次聚类，捕获长尾类型
3. **方案三**：持续迭代优化，动态调整种子库，保证精度前提下提升召回

系统采用分层架构（核心种子 + 扩展种子），充分复用现有组件，支持渐进式实施和迭代优化。

**下一步行动**：
1. 用户审阅本文档
2. 确认设计方案
3. 启动阶段一实现：`CoreSeedSelector` 和 `LayeredSeedRegistry`

---

## 附录

### A. 配置示例

```yaml
# config/seed_expansion.yaml
core_seed:
  n_clusters_per_label: 50
  min_samples_per_cluster: 10
  seeds_per_cluster: 1
  selection_strategy: "nearest_to_center"
  threshold_target:
    high: 0.95
    low: 0.90

expansion_seed:
  min_samples_per_cluster: 3
  max_intra_cluster_distance: null
  threshold_target:
    high: 0.90
    low: 0.85

iteration:
  trigger: "periodic"
  periodic_interval_days: 7
  min_missed_samples_to_trigger: 100
  max_iterations: 5
  performance_threshold_for_promotion: 0.90

output:
  path: "experiments/layered_seeds"
  save_format: "json"
```

### B. 示例输出

```json
{
  "metadata": {
    "created_at": "2026-05-29T14:30:00",
    "last_updated": "2026-06-05T10:15:00",
    "iteration_count": 3,
    "config": {...}
  },
  "statistics": {
    "total_seeds": 1250,
    "core_seeds": 750,
    "expansion_seeds": 500,
    "labels": 15,
    "overall_recall_rate": 0.87,
    "overall_precision": 0.91
  },
  "core_seeds": {
    "0": {
      "seed_id": 0,
      "label": 5,
      "text": "这是一条实际文本样本...",
      "threshold": 0.78,
      "precision": 0.92,
      "source": "core",
      "cluster_id": 3,
      "performance": {
        "total_recall_count": 1250,
        "correct_recall_count": 1150,
        "actual_precision": 0.92
      }
    }
  },
  "expansion_seeds": {
    "750": {
      "seed_id": 750,
      "label": 5,
      "is_virtual": true,
      "threshold": 0.65,
      "precision": 0.88,
      "source": "expansion",
      "iteration_id": 2,
      "performance": {...}
    }
  }
}
```

---

**文档结束**
