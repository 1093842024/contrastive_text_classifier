"""快速实验脚本 - 使用全部数据构建检索库

快速验证种子样本阈值优化效果
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from scripts.05_seed_threshold_optimization import run_seed_threshold_experiment


def main():
    """快速实验"""
    logger.info("=" * 80)
    logger.info("快速实验：使用全部训练集构建检索库")
    logger.info("=" * 80)
    
    # 运行实验（默认使用全部训练集）
    registry, stats = run_seed_threshold_experiment(
        model_name="bge-small-zh",
        seed_size=500,  # 较少的种子样本以加快速度
        use_full_corpus=True,  # 使用全部训练集
        target_precision_high=0.95,
        target_precision_low=0.90,
        output_dir="experiments/seed_threshold_quick"
    )
    
    logger.success("\n" + "=" * 80)
    logger.success("快速实验完成！")
    logger.success("=" * 80)
    
    # 打印关键结果
    logger.info(f"\n关键结果:")
    logger.info(f"  平均阈值: {stats['threshold_mean']:.4f}")
    logger.info(f"  平均准确率: {stats['precision_mean']:.3f}")
    logger.info(f"  检索库大小: {stats['total_seeds']} 条种子样本")
    
    return registry, stats


if __name__ == "__main__":
    main()
