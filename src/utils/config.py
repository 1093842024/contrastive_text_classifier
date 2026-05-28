"""配置管理模块"""
from pathlib import Path
from typing import Any, Dict
import yaml


DEFAULT_CONFIG_PATH = Path("config/settings.yaml")
DEFAULT_LABELS_PATH = Path("config/labels.yaml")


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """加载配置文件
    
    Args:
        config_path: 配置文件路径，默认为 config/settings.yaml
    
    Returns:
        配置字典
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config


def load_labels(labels_path: Path | str | None = None) -> Dict[str, Any]:
    """加载标签体系
    
    Args:
        labels_path: 标签配置文件路径，默认为 config/labels.yaml
    
    Returns:
        标签体系字典
    """
    labels_path = Path(labels_path) if labels_path else DEFAULT_LABELS_PATH
    
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = yaml.safe_load(f)
    
    return labels


def get_model_config(config: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """获取指定模型的配置
    
    Args:
        config: 配置字典
        model_name: 模型名称
    
    Returns:
        模型配置字典
    
    Raises:
        ValueError: 模型名称不存在
    """
    models = config.get("models", [])
    
    for model in models:
        if model["name"] == model_name:
            return model
    
    raise ValueError(f"Model not found in config: {model_name}")


def get_label_name(labels: Dict[str, Any], label_id: int) -> str:
    """根据标签ID获取标签名称
    
    Args:
        labels: 标签体系字典
        label_id: 标签ID
    
    Returns:
        标签名称
    
    Raises:
        ValueError: 标签ID不存在
    """
    for label in labels.get("labels", []):
        if label["id"] == label_id:
            return label["name"]
        
        # 检查子类别
        for sub in label.get("subcategories", []):
            if sub["id"] == label_id:
                return sub["name"]
    
    raise ValueError(f"Label ID not found: {label_id}")


def get_all_label_names(labels: Dict[str, Any]) -> list[str]:
    """获取所有标签名称列表
    
    Args:
        labels: 标签体系字典
    
    Returns:
        标签名称列表
    """
    label_names = []
    
    for label in labels.get("labels", []):
        label_names.append(label["name"])
        
        # 添加子类别
        for sub in label.get("subcategories", []):
            label_names.append(sub["name"])
    
    return label_names
