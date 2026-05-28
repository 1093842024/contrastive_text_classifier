"""数据集加载模块"""
import pandas as pd
from pathlib import Path
from typing import Optional
from loguru import logger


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
    
    # 使用清洗后的文本
    df = df.rename(columns={"text_cleaned": "text"})
    df = df[["text", label_column]].dropna()
    
    logger.info(f"Dataset after preparation: {len(df)} samples")
    
    return df.reset_index(drop=True)
