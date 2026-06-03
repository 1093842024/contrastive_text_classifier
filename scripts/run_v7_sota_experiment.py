"""V7 SOTA模型对比实验：Qwen3-Embedding-0.6B / BGE-M3 / Dmeta-embedding-zh-small

优化要点：
1. MPS (M4 GPU) 加速推理，避免 CPU 计算
2. 特征缓存：同模型同文本只推理一次，多次实验复用已保存的特征
3. 与 v6 基线模型 bge-small-zh 对比
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
import gc
import torch
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

from src.models.embeddings import ModelRegistry, SentenceTransformerModel, get_best_device, EmbeddingCache
from src.data.dataset import download_tnews_dataset, prepare_dataset
from src.data.preprocessing import split_dataset
from src.retrieval.faiss_index import FaissIndexManager
from src.threshold.seed_optimizer_v2 import SeedThresholdOptimizerV2
from src.threshold.registry import SeedThresholdRegistry
from collections import Counter


# ============================================================
# 通用工具函数（复用 v6 逻辑）
# ============================================================

def select_seed_samples(train_df, seed_size, random_state=42):
    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)
    seed_dfs = []
    for label in train_df['labels'].unique():
        label_df = train_df[train_df['labels'] == label]
        seed_dfs.append(label_df.sample(n=min(samples_per_label, len(label_df)), random_state=random_state))
    seed_df = pd.concat(seed_dfs, ignore_index=True)
    if len(seed_df) < seed_size:
        remaining = seed_size - len(seed_df)
        remaining_df = train_df[~train_df.index.isin(seed_df.index)].sample(
            n=min(remaining, len(train_df) - len(seed_df)), random_state=random_state)
        seed_df = pd.concat([seed_df, remaining_df], ignore_index=True)
    return seed_df


def evaluate(predictions, true_labels):
    coverage = (predictions != -1).sum() / len(predictions)
    classified = predictions != -1
    accuracy = (predictions[classified] == true_labels[classified]).sum() / max(classified.sum(), 1)
    f1 = 2 * accuracy * coverage / (accuracy + coverage) if (accuracy + coverage) > 0 else 0
    return {'coverage': float(coverage), 'accuracy': float(accuracy), 'f1': float(f1),
            'n_classified': int(classified.sum()), 'n_total': int(len(predictions))}


def evaluate_per_label(predictions, true_labels, n_labels):
    per_label = {}
    for label in range(n_labels):
        mask = true_labels == label
        if mask.sum() == 0:
            continue
        pred_sub = predictions[mask]
        coverage = (pred_sub != -1).sum() / len(pred_sub)
        classified = pred_sub != -1
        accuracy = (pred_sub[classified] == label).sum() / max(classified.sum(), 1)
        per_label[int(label)] = {'coverage': float(coverage), 'accuracy': float(accuracy), 'n_samples': int(mask.sum())}
    return per_label


def predict_multi_seed_voting(test_embeddings, seed_index, seed_labels, registry,
                               top_k_seeds=10, default_threshold=0.5):
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=top_k_seeds, n_probe=50)
        votes = Counter()
        for j in range(top_k_seeds):
            sim = float(dists[0, j])
            seed_idx = int(indices[0, j])
            threshold = registry.get_threshold(seed_idx) or default_threshold
            if sim >= threshold:
                label = int(seed_labels[seed_idx])
                votes[label] += sim
        predictions.append(votes.most_common(1)[0][0] if votes else -1)
    return np.array(predictions)


def build_and_evaluate(model, train_df, seed_df, test_embeddings, test_labels,
                       target_precision=0.35, search_k=300, vote_k=10):
    """构建索引并评估 — 核心优化：corpus/seed embeddings 通过缓存复用"""
    dimension = model.get_model_info()["dimension"]

    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    logger.info(f"  编码检索库 ({len(corpus_texts):,} 条)...")
    t0 = time.time()
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True, use_cache=True)
    corpus_time = time.time() - t0
    logger.info(f"  检索库编码耗时: {corpus_time:.1f}s (含缓存命中则极快)")

    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    logger.info(f"  编码种子 ({len(seed_texts):,} 条)...")
    t0 = time.time()
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True, use_cache=True)
    seed_time = time.time() - t0
    logger.info(f"  种子编码耗时: {seed_time:.1f}s")

    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    optimizer = SeedThresholdOptimizerV2(
        target_precision=target_precision, search_k=search_k,
        min_correct=3, fallback_strategy="percentile"
    )
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings, seed_labels=seed_labels,
        index_search_fn=search_fn, corpus_labels=corpus_labels,
        show_progress=True
    )

    registry = SeedThresholdRegistry()
    for idx, result in seed_thresholds.items():
        registry.register(seed_index=idx, label=int(seed_labels[idx]),
                         threshold=result['threshold'], precision=result['precision'],
                         recall_k=result['recall_k'])

    predictions = predict_multi_seed_voting(
        test_embeddings, seed_index, seed_labels, registry,
        top_k_seeds=vote_k
    )

    v = evaluate(predictions, test_labels)
    thresholds = [r['threshold'] for r in seed_thresholds.values()]
    precisions = [r['precision'] for r in seed_thresholds.values()]

    return {
        'predictions': predictions,
        'vote': v,
        'threshold_stats': {
            'mean': float(np.mean(thresholds)),
            'std': float(np.std(thresholds)),
            'precision_mean': float(np.mean(precisions)),
        },
        'timing': {
            'corpus_encode_s': round(corpus_time, 1),
            'seed_encode_s': round(seed_time, 1),
        }
    }


# ============================================================
# 主实验
# ============================================================

def main():
    logger.info("=" * 80)
    logger.info("V7 SOTA模型对比实验")
    logger.info(f"推理设备: {get_best_device()}")
    logger.info("=" * 80)

    # 数据加载
    raw_path = Path("data/raw/tnews_raw.csv")
    if not raw_path.exists():
        download_tnews_dataset(output_dir="data/raw")
    df = pd.read_csv(raw_path)
    df = prepare_dataset(df, min_length=5, max_length=512)
    train_df, val_df, test_df = split_dataset(df, test_ratio=0.2, val_ratio=0.25, random_seed=42)
    logger.info(f"数据: train={len(train_df)}, test={len(test_df)}")

    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    n_labels = test_df['labels'].nunique()

    # 实验配置
    seed_size = 3000
    target_prec = 0.35
    search_k = 300
    vote_k_list = [10, 15]

    # V7 新增模型 + 基线对比
    models_config = {
        "bge-small-zh": {
            "family": "BGE", "dim": 512, "desc": "BAAI BGE small (基线)",
        },
        "Qwen3-Embedding-0.6B": {
            "family": "Qwen3", "dim": 1024, "desc": "Qwen3-Embedding 0.6B (Decoder-only, SOTA轻量)",
        },
        "BGE-M3": {
            "family": "BGE-M3", "dim": 1024, "desc": "BGE-M3 多功能 (dense+sparse+ColBERT)",
        },
        "Dmeta-embedding-zh-small": {
            "family": "DMetaSoul", "dim": 768, "desc": "Dmeta-embedding-zh-small (中文专用轻量, 768维)",
        },
    }

    # 启用特征缓存目录
    cache_dir = "data/embeddings_cache"

    all_results = {}

    for model_name, model_cfg in models_config.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"模型: {model_name} ({model_cfg['desc']})")
        logger.info(f"{'='*60}")

        # 创建模型实例（自动选择 MPS 加速 + 启用缓存）
        try:
            model = ModelRegistry.create(model_name, cache_dir=cache_dir)
        except Exception as e:
            logger.error(f"  模型加载失败: {e}")
            all_results[model_name] = {
                "model_name": model_name,
                "family": model_cfg["family"],
                "dimension": model_cfg["dim"],
                "description": model_cfg["desc"],
                "device": "N/A",
                "error": str(e),
                "experiments": {}
            }
            continue

        model_info = model.get_model_info()
        logger.info(f"  设备: {model_info['device']}, 缓存: {model_info['cache_enabled']}")

        # 编码测试集（缓存复用：同模型同数据只推理一次）
        logger.info(f"  编码测试集 ({len(test_texts)} 条)...")
        t0 = time.time()
        test_embeddings = model.encode(test_texts, batch_size=64, show_progress=True, use_cache=True)
        test_encode_time = time.time() - t0
        logger.info(f"  测试集编码耗时: {test_encode_time:.1f}s")

        model_results = {
            "model_name": model_name,
            "family": model_cfg["family"],
            "dimension": model_cfg["dim"],
            "description": model_cfg["desc"],
            "device": model_info["device"],
            "seed_size": seed_size,
            "test_set_size": len(test_texts),
            "experiments": {}
        }

        for vote_k in vote_k_list:
            exp_key = f"vote_k{vote_k}"
            logger.info(f"\n--- {model_name} | vote_k={vote_k} ---")

            seed_df = select_seed_samples(train_df, seed_size)

            try:
                result = build_and_evaluate(
                    model, train_df, seed_df, test_embeddings, test_labels_arr,
                    target_precision=target_prec, search_k=search_k, vote_k=vote_k
                )

                v = result['vote']
                ts = result['threshold_stats']
                per_label = evaluate_per_label(result['predictions'], test_labels_arr, n_labels)

                logger.info(f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, F1={v['f1']:.4f}")
                logger.info(f"  阈值: mean={ts['mean']:.4f}, std={ts['std']:.4f}")
                logger.info(f"  编码耗时: corpus={result['timing']['corpus_encode_s']}s, seed={result['timing']['seed_encode_s']}s")

                model_results["experiments"][exp_key] = {
                    "vote_k": vote_k,
                    "target_precision": target_prec,
                    "search_k": search_k,
                    "coverage": v['coverage'],
                    "accuracy": v['accuracy'],
                    "f1": v['f1'],
                    "n_classified": v['n_classified'],
                    "n_total": v['n_total'],
                    "threshold_mean": ts['mean'],
                    "threshold_std": ts['std'],
                    "precision_mean": ts['precision_mean'],
                    "timing": result['timing'],
                    "per_label": {str(k): v for k, v in per_label.items()}
                }

            except Exception as e:
                logger.error(f"  实验失败: {e}")
                import traceback; traceback.print_exc()
                model_results["experiments"][exp_key] = {"error": str(e)}

        all_results[model_name] = model_results

        # 释放模型显存
        del model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 保存结果
    output_path = Path("experiments/v7_sota_models")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # ============================================================
    # 汇总
    # ============================================================
    logger.success("\n" + "=" * 100)
    logger.success("V7 SOTA模型对比实验汇总")
    logger.success("=" * 100)
    logger.success(f"配置: 种子数={seed_size}, target_prec={target_prec}, search_k={search_k}")
    logger.success(f"推理设备: {get_best_device()}")

    baseline_f1 = None
    logger.success(f"\n{'模型':<28} {'家族':<8} {'维度':>4} {'vote_k':>6} {'覆盖率':>7} {'准确率':>7} {'F1':>7} {'ΔF1':>8} {'设备':>5}")
    logger.success("-" * 90)

    for model_name, md in all_results.items():
        if "error" in md and "experiments" not in md:
            continue
        for ek, ed in md.get("experiments", {}).items():
            if "error" in ed:
                continue
            f1 = ed['f1']
            if model_name == "bge-small-zh" and ed['vote_k'] == 10:
                baseline_f1 = f1
            delta = f"{(f1 - (baseline_f1 or 0)):+.4f}" if baseline_f1 else "—"
            device = md.get("device", "?")
            logger.success(
                f"{model_name:<28} {md['family']:<8} {md['dimension']:>4} "
                f"{ed['vote_k']:>6} {ed['coverage']:>7.4f} {ed['accuracy']:>7.4f} "
                f"{f1:>7.4f} {delta:>8} {device:>5}"
            )

    # Per-label对比表 (vote_k=15)
    logger.success("\n--- Per-Label 准确率对比 (vote_k=15) ---")
    header = f"{'标签':>4}"
    models_with_results = []
    for mn, md in all_results.items():
        if "experiments" not in md:
            continue
        ed = md["experiments"].get("vote_k15", md["experiments"].get("vote_k10"))
        if ed and "per_label" in ed:
            header += f"  {mn:<20}"
            models_with_results.append((mn, md))
    logger.success(header)
    logger.success("-" * len(header))

    all_labels = set()
    for mn, md in models_with_results:
        ed = md["experiments"].get("vote_k15", md["experiments"].get("vote_k10"))
        all_labels.update(int(k) for k in ed["per_label"].keys())

    for label in sorted(all_labels):
        row = f"{label:>4}"
        for mn, md in models_with_results:
            ed = md["experiments"].get("vote_k15", md["experiments"].get("vote_k10"))
            acc = ed["per_label"].get(str(label), {}).get("accuracy", 0)
            row += f"  {acc:<20.3f}"
        logger.success(row)

    logger.success(f"\n结果已保存到: {output_path / 'results.json'}")
    return all_results


if __name__ == "__main__":
    main()
