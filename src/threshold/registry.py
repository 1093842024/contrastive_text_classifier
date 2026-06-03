"""阈值注册表与持久化模块

管理每条种子样本的阈值,支持保存和加载。
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import json
from loguru import logger


class SeedThresholdRegistry:
    """种子样本阈值注册表
    
    管理每条种子样本的独立阈值,而非为整个类别设置统一阈值。
    """
    
    def __init__(self):
        """初始化阈值注册表"""
        self.thresholds: Dict[int, Dict] = {}
        self.label_to_seeds: Dict[int, List[int]] = {}
        logger.info("SeedThresholdRegistry initialized")
    
    def register(
        self,
        seed_index: int,
        label: int,
        threshold: float,
        precision: float,
        recall_k: int,
        search_history: Optional[List[Dict]] = None
    ) -> None:
        """注册一条种子样本的阈值"""
        self.thresholds[seed_index] = {
            'threshold': float(threshold),
            'precision': float(precision),
            'recall_k': int(recall_k),
            'label': int(label),
            'search_history': search_history or []
        }
        
        if label not in self.label_to_seeds:
            self.label_to_seeds[label] = []
        self.label_to_seeds[label].append(seed_index)
    
    def get_threshold(self, seed_index: int) -> Optional[float]:
        """获取指定种子样本的阈值"""
        if seed_index in self.thresholds:
            return self.thresholds[seed_index]['threshold']
        return None
    
    def get_seed_info(self, seed_index: int) -> Optional[Dict]:
        """获取种子样本的完整信息"""
        return self.thresholds.get(seed_index)
    
    def get_seeds_by_label(self, label: int) -> List[int]:
        """获取指定标签的所有种子样本索引"""
        return self.label_to_seeds.get(label, [])
    
    def get_label_thresholds(self, label: int) -> List[float]:
        """获取指定标签的所有种子样本阈值"""
        seed_indices = self.get_seeds_by_label(label)
        return [
            self.thresholds[idx]['threshold']
            for idx in seed_indices
        ]
    
    def get_statistics(self) -> Dict:
        """获取注册表统计信息"""
        if not self.thresholds:
            return {
                'total_seeds': 0,
                'labels': {}
            }
        
        all_thresholds = [info['threshold'] for info in self.thresholds.values()]
        all_precisions = [info['precision'] for info in self.thresholds.values()]
        
        label_stats = {}
        for label, seed_indices in self.label_to_seeds.items():
            label_thresholds = [self.thresholds[idx]['threshold'] for idx in seed_indices]
            label_precisions = [self.thresholds[idx]['precision'] for idx in seed_indices]
            
            label_key = int(label) if hasattr(label, 'item') else label
            label_stats[label_key] = {
                'n_seeds': len(seed_indices),
                'threshold_mean': float(np.mean(label_thresholds)),
                'threshold_std': float(np.std(label_thresholds)),
                'precision_mean': float(np.mean(label_precisions)),
                'precision_std': float(np.std(label_precisions))
            }
        
        return {
            'total_seeds': len(self.thresholds),
            'n_labels': len(self.label_to_seeds),
            'threshold_mean': float(np.mean(all_thresholds)),
            'threshold_std': float(np.std(all_thresholds)),
            'threshold_min': float(np.min(all_thresholds)),
            'threshold_max': float(np.max(all_thresholds)),
            'precision_mean': float(np.mean(all_precisions)),
            'precision_std': float(np.std(all_precisions)),
            'labels': label_stats
        }
    
    def save(self, path: Path | str) -> None:
        """保存注册表到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert all numpy types to Python types
        thresholds_serializable = {}
        for idx, data in self.thresholds.items():
            idx_key = str(int(idx) if hasattr(idx, 'item') else idx)
            thresholds_serializable[idx_key] = data
        
        # Convert label_to_seeds keys to str
        label_to_seeds_str = {}
        for label, indices in self.label_to_seeds.items():
            label_key = str(int(label) if hasattr(label, 'item') else label)
            label_to_seeds_str[label_key] = indices
        
        # Get statistics and convert label keys to str
        stats = self.get_statistics()
        labels_stats_str = {}
        for label, label_data in stats.get('labels', {}).items():
            label_key = str(int(label) if hasattr(label, 'item') else label)
            labels_stats_str[label_key] = label_data
        stats['labels'] = labels_stats_str
        
        data = {
            'thresholds': thresholds_serializable,
            'label_to_seeds': label_to_seeds_str,
            'statistics': stats
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.success(f"Threshold registry saved to {path}")
    
    def load(self, path: Path | str) -> None:
        """从文件加载注册表"""
        path = Path(path)
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Restore thresholds (convert str keys back to int)
        self.thresholds = {int(idx): info for idx, info in data['thresholds'].items()}
        
        # Restore label_to_seeds
        self.label_to_seeds = {int(label): indices for label, indices in data['label_to_seeds'].items()}
        
        logger.success(f"Threshold registry loaded from {path}")
    
    def export_thresholds_array(self) -> np.ndarray:
        """导出阈值为numpy数组"""
        if not self.thresholds:
            return np.array([])
        
        thresholds_array = np.array([
            self.thresholds[idx]['threshold']
            for idx in sorted(self.thresholds.keys())
        ])
        
        logger.info(
            f"Exported thresholds array: shape={thresholds_array.shape}, "
            f"{len(self.thresholds)} seeds, {len(self.label_to_seeds)} labels"
        )
        
        return thresholds_array
    
    def get_threshold_matrix(self, n_seeds: int) -> np.ndarray:
        """获取阈值矩阵
        
        Args:
            n_seeds: 种子样本总数
        
        Returns:
            threshold_matrix: shape=(n_seeds,), 每个种子样本的阈值
        """
        threshold_matrix = np.ones(n_seeds) * 0.5  # 默认阈值0.5
        
        for idx, info in self.thresholds.items():
            if idx < n_seeds:
                threshold_matrix[idx] = info['threshold']
        
        logger.info(f"Generated threshold matrix for {n_seeds} seeds")
        
        return threshold_matrix
    
    def clear(self) -> None:
        """清空注册表"""
        self.thresholds.clear()
        self.label_to_seeds.clear()
        logger.info("Threshold registry cleared")
    
    def summary(self) -> str:
        """生成注册表摘要"""
        stats = self.get_statistics()
        
        summary_text = f"Seed Threshold Registry Summary\n"
        summary_text += f"{'='*50}\n"
        summary_text += f"Total seeds: {stats['total_seeds']}\n"
        summary_text += f"Number of labels: {stats['n_labels']}\n"
        summary_text += f"Threshold stats:\n"
        summary_text += f"  Mean: {stats['threshold_mean']:.4f}\n"
        summary_text += f"  Std: {stats['threshold_std']:.4f}\n"
        summary_text += f"  Min: {stats['threshold_min']:.4f}\n"
        summary_text += f"  Max: {stats['threshold_max']:.4f}\n"
        summary_text += f"Precision stats:\n"
        summary_text += f"  Mean: {stats['precision_mean']:.3f}\n"
        summary_text += f"  Std: {stats['precision_std']:.3f}\n"
        
        return summary_text
