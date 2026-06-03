"""数据集加载模块"""
import pandas as pd
from pathlib import Path
from typing import Optional
from loguru import logger


def download_tnews_dataset(
    output_dir: Path | str = "data/raw",
    dataset_name: str = "C-MTEB/TNews-classification"
) -> pd.DataFrame:
    """下载TNews新闻分类数据集
    
    数据集来源：HuggingFace - C-MTEB/TNews-classification
    今日头条新闻分类，15个类别，53360条训练样本
    
    Args:
        output_dir: 输出目录
        dataset_name: HuggingFace数据集名称
    
    Returns:
        数据集DataFrame（合并train+validation，test标签已脱敏不使用）
    """
    from datasets import load_dataset
    
    logger.info(f"Downloading dataset: {dataset_name}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        dataset = load_dataset(dataset_name)
        
        # 合并train和validation（test标签为-1已脱敏）
        train_df = pd.DataFrame(dataset["train"])
        val_df = pd.DataFrame(dataset["validation"])
        
        # 统一列名：label -> labels
        train_df = train_df.rename(columns={"label": "labels"})
        val_df = val_df.rename(columns={"label": "labels"})
        
        # 去掉idx列
        if "idx" in train_df.columns:
            train_df = train_df.drop(columns=["idx"])
        if "idx" in val_df.columns:
            val_df = val_df.drop(columns=["idx"])
        
        # 过滤掉标签为-1的样本
        train_df = train_df[train_df["labels"] != -1]
        val_df = val_df[val_df["labels"] != -1]
        
        # 合并
        df = pd.concat([train_df, val_df], ignore_index=True)
        
        # 保存原始数据
        output_file = output_dir / "tnews_raw.csv"
        df.to_csv(output_file, index=False, encoding="utf-8")
        logger.info(f"Dataset saved to: {output_file} ({len(df)} samples)")
        
        return df
    
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


def download_sensitiveness_dataset(
    output_dir: Path | str = "data/raw",
    dataset_name: str = "dirtycomputer/sensitiveness-classification"
) -> pd.DataFrame:
    """下载敏感文本分类数据集
    
    数据集来源：HuggingFace - dirtycomputer/sensitiveness-classification
    
    Args:
        output_dir: 输出目录
        dataset_name: HuggingFace数据集名称
    
    Returns:
        数据集DataFrame
    """
    from datasets import load_dataset
    
    logger.info(f"Downloading dataset: {dataset_name}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        dataset = load_dataset(dataset_name)
        df = pd.DataFrame(dataset["train"])
        
        # 保存原始数据
        output_file = output_dir / "sensitiveness_raw.csv"
        df.to_csv(output_file, index=False, encoding="utf-8")
        logger.info(f"Dataset saved to: {output_file}")
        
        return df
    
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


def load_raw_dataset(data_path: Path | str) -> pd.DataFrame:
    """加载原始数据集
    
    Args:
        data_path: 数据文件路径
    
    Returns:
        数据集DataFrame
    """
    data_path = Path(data_path)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} samples from {data_path}")
    
    return df


def prepare_dataset(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "labels",
    min_length: int = 5,
    max_length: int = 512
) -> pd.DataFrame:
    """准备数据集：清洗、过滤
    
    Args:
        df: 原始DataFrame
        text_column: 文本列名
        label_column: 标签列名
        min_length: 最小文本长度
        max_length: 最大文本长度
    
    Returns:
        处理后的DataFrame
    """
    from src.data.preprocessing import clean_text
    
    logger.info(f"Preparing dataset, original size: {len(df)}")
    
    # 清洗文本
    df = df.copy()
    df["text_cleaned"] = df[text_column].apply(clean_text)
    
    # 过滤长度
    df = df[
        (df["text_cleaned"].str.len() >= min_length) &
        (df["text_cleaned"].str.len() <= max_length)
    ].copy()
    
    # 使用清洗后的文本（先删原列再重命名，避免列名重复）
    df = df.drop(columns=[text_column])
    df = df.rename(columns={"text_cleaned": "text"})
    df = df[["text", label_column]].dropna()
    
    logger.info(f"Dataset after preparation: {len(df)} samples")
    
    return df.reset_index(drop=True)
