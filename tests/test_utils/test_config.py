"""配置模块测试"""
import pytest
from pathlib import Path
import yaml
from src.utils.config import load_config, load_labels, get_model_config, get_label_name


def test_load_config():
    """测试配置文件加载"""
    config = load_config()
    
    assert "models" in config
    assert len(config["models"]) == 5
    assert config["data"]["test_ratio"] == 0.2


def test_load_labels():
    """测试标签体系加载"""
    labels = load_labels()
    
    assert "labels" in labels
    assert len(labels["labels"]) == 8
    assert labels["multi_label"] == True


def test_get_model_config():
    """测试获取模型配置"""
    config = load_config()
    
    model_config = get_model_config(config, "bge-small-zh")
    
    assert model_config["dimension"] == 512
    assert model_config["path"] == "BAAI/bge-small-zh"
    
    with pytest.raises(ValueError, match="Model not found"):
        get_model_config(config, "non-existent-model")


def test_get_label_name():
    """测试获取标签名称"""
    labels = load_labels()
    
    assert get_label_name(labels, 0) == "正常"
    assert get_label_name(labels, 1) == "涉政"
    assert get_label_name(labels, 101) == "涉政-独立"
    
    with pytest.raises(ValueError, match="Label ID not found"):
        get_label_name(labels, 999)


def test_config_types():
    """测试配置类型正确"""
    config = load_config()
    
    assert isinstance(config["models"], list)
    assert isinstance(config["data"], dict)
    assert isinstance(config["corpus"], dict)
    assert isinstance(config["threshold"], dict)
