"""数据预处理模块测试"""
import pytest
import pandas as pd
import numpy as np
from src.data.preprocessing import (
    clean_text,
    split_dataset,
    check_data_leakage,
    MultiLabelEncoder
)


def test_clean_text():
    """测试文本清洗"""
    text = "  这是一条测试文本！！！  \n\n"
    cleaned = clean_text(text)
    
    assert cleaned == "这是一条测试文本！！！"
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_split_dataset():
    """测试数据集划分"""
    df = pd.DataFrame({
        "text": [f"text_{i}" for i in range(100)],
        "labels": [["normal"] if i < 50 else ["political"] for i in range(100)]
    })
    
    train_df, val_df, test_df = split_dataset(
        df,
        test_ratio=0.2,
        val_ratio=0.25,
        random_seed=42
    )
    
    # 检查比例
    assert len(test_df) == 20  # 20% test
    assert len(val_df) == 20   # 25% of remaining 80 = 20
    assert len(train_df) == 60  # remaining 60
    
    # 检查无交集
    assert not set(test_df["text"]).intersection(set(train_df["text"]))
    assert not set(test_df["text"]).intersection(set(val_df["text"]))


def test_check_data_leakage():
    """测试数据泄露检测"""
    df1 = pd.DataFrame({"text": ["a", "b", "c"]})
    df2 = pd.DataFrame({"text": ["c", "d", "e"]})
    
    # 有泄露
    leakage = check_data_leakage(df1, df2)
    assert leakage > 0
    
    # 无泄露
    df3 = pd.DataFrame({"text": ["x", "y", "z"]})
    leakage = check_data_leakage(df1, df3)
    assert leakage == 0


def test_multilabel_encoder():
    """测试多标签编码器"""
    encoder = MultiLabelEncoder()
    
    labels_list = [
        ["正常"],
        ["涉政", "色情"],
        ["广告"]
    ]
    
    # Fit and transform
    y = encoder.fit_transform(labels_list)
    
    assert y.shape[0] == 3
    assert isinstance(y, np.ndarray)
    
    # Inverse transform
    decoded = encoder.inverse_transform(y)
    
    assert len(decoded) == 3
    assert set(decoded[1]).issuperset({"涉政", "色情"})


def test_multilabel_encoder_classes():
    """测试多标签编码器类别"""
    encoder = MultiLabelEncoder()
    
    labels_list = [["A", "B"], ["B", "C"], ["A"]]
    
    encoder.fit(labels_list)
    
    classes = encoder.get_label_names()
    
    assert set(classes) == {"A", "B", "C"}
