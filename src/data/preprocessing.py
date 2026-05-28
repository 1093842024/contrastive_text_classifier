"""数据预处理模块"""
import re
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer


def clean_text(text: str) -> str:
    """清洗文本
    
    Args:
        text: 原始文本
    
    Returns:
        清洗后的文本
    """
    if not text or not isinstance(text, str):
        return ""
    
    # 去除多余空白和控制字符
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    
    # 去除特殊控制字符
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    
    return text


def split_dataset(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    val_ratio: float = 0.25,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """划分数据集：训练、验证、测试
    
    策略：
    1. 先切出测试集（test_ratio）
    2. 在剩余数据中切出验证集（val_ratio）
    3. 剩余为训练集
    
    防止数据泄露：测试集最先切分，永不参与训练环节
    
    Args:
        df: 原始DataFrame
        test_ratio: 测试集比例
        val_ratio: 验证集比例（在剩余数据中）
        random_seed: 随机种子
    
    Returns:
        (train_df, val_df, test_df)
    """
    # 第一层：切出测试集
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_seed,
        shuffle=True
    )
    
    # 第二层：切分训练集和验证集
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        random_state=random_seed,
        shuffle=True
    )
    
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def check_data_leakage(df1: pd.DataFrame, df2: pd.DataFrame, column: str = "text") -> int:
    """检查数据泄露：两个数据集之间重复的样本数
    
    Args:
        df1: 第一个DataFrame
        df2: 第二个DataFrame
        column: 检查的列名
    
    Returns:
        重复样本数量
    """
    set1 = set(df1[column])
    set2 = set(df2[column])
    
    return len(set1.intersection(set2))


class MultiLabelEncoder:
    """多标签编码器"""
    
    def __init__(self):
        self.mlb = MultiLabelBinarizer()
        self.classes_ = None
    
    def fit(self, labels_list: List[List[str]]) -> "MultiLabelEncoder":
        """拟合编码器
        
        Args:
            labels_list: 标签列表的列表
        
        Returns:
            self
        """
        self.mlb.fit(labels_list)
        self.classes_ = self.mlb.classes_
        return self
    
    def transform(self, labels_list: List[List[str]]) -> np.ndarray:
        """转换标签为二进制矩阵
        
        Args:
            labels_list: 标签列表的列表
        
        Returns:
            二进制矩阵 (N, C)
        """
        return self.mlb.transform(labels_list)
    
    def fit_transform(self, labels_list: List[List[str]]) -> np.ndarray:
        """拟合并转换
        
        Args:
            labels_list: 标签列表的列表
        
        Returns:
            二进制矩阵 (N, C)
        """
        return self.fit(labels_list).transform(labels_list)
    
    def inverse_transform(self, y: np.ndarray) -> List[List[str]]:
        """逆向转换：从二进制矩阵还原标签
        
        Args:
            y: 二进制矩阵
        
        Returns:
            标签列表的列表
        """
        return [list(labels) for labels in self.mlb.inverse_transform(y)]
    
    def get_label_names(self) -> List[str]:
        """获取所有标签名称
        
        Returns:
            标签名称列表
        """
        return list(self.classes_)
