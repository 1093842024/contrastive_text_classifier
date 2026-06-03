"""测试核心模块"""

import pytest
import numpy as np
from pathlib import Path


class TestEmbeddings:
    """测试模型模块"""
    
    def test_model_registry(self):
        """测试模型注册"""
        from src.models import ModelRegistry
        
        models = ModelRegistry.list_models()
        assert len(models) == 5
        assert "bge-small-zh" in models
        assert "m3e-base" in models


class TestFaissIndex:
    """测试FAISS索引"""
    
    def test_flat_index(self):
        """测试Flat索引"""
        from src.retrieval import FaissIndexManager
        
        dimension = 128
        n_samples = 100
        
        # 创建测试数据
        embeddings = np.random.randn(n_samples, dimension).astype('float32')
        
        # 构建索引
        index_manager = FaissIndexManager(dimension=dimension, index_type="Flat")
        index_manager.build_index(embeddings)
        
        # 搜索
        query = np.random.randn(1, dimension).astype('float32')
        distances, indices = index_manager.search(query, top_k=10)
        
        assert distances.shape == (1, 10)
        assert indices.shape == (1, 10)
    
    @pytest.mark.skip(reason="IVF index causes segfault in some environments")
    def test_ivf_index(self):
        """测试IVF索引"""
        from src.retrieval import FaissIndexManager
        
        dimension = 128
        n_samples = 1000
        
        embeddings = np.random.randn(n_samples, dimension).astype('float32')
        
        index_manager = FaissIndexManager(dimension=dimension, index_type="IVFFlat", n_list=10)
        index_manager.build_index(embeddings)
        
        query = np.random.randn(1, dimension).astype('float32')
        distances, indices = index_manager.search(query, top_k=10, n_probe=5)
        
        assert distances.shape == (1, 10)
        assert indices.shape == (1, 10)


class TestCorpusBuilder:
    """测试语料库构建"""
    
    def test_corpus_building(self):
        """测试语料库构建"""
        from src.data.corpus_builder import CorpusBuilder
        
        # 创建测试数据
        embeddings = np.random.randn(200, 128).astype('float32')
        labels = np.array([0] * 100 + [1] * 100)
        
        # 构建语料库
        builder = CorpusBuilder(n_clusters_per_class=20)
        corpus_embeddings, corpus_labels = builder.build_corpus(embeddings, labels)
        
        assert corpus_embeddings.shape[0] == 40  # 20 clusters per class
        assert len(corpus_labels) == 40
        assert set(corpus_labels) == {0, 1}


class TestThresholdOptimizer:
    """测试阈值优化"""
    
    def test_threshold_optimization(self):
        """测试阈值优化"""
        from src.threshold import ThresholdOptimizer
        
        # 创建测试数据
        similarities = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        predictions = np.array([0, 0, 1, 1, 2, 2])
        true_labels = np.array([0, 0, 1, 1, 2, 2])
        
        # 优化阈值
        optimizer = ThresholdOptimizer(min_threshold=0.4, max_threshold=0.9, step=0.1)
        threshold, score = optimizer.optimize(similarities, predictions, true_labels)
        
        assert 0.4 <= threshold <= 0.9
        assert 0.0 <= score <= 1.0


class TestModelEvaluator:
    """测试评估模块"""
    
    def test_evaluation(self):
        """测试评估"""
        from src.evaluation import ModelEvaluator
        
        predictions = np.array([0, 0, 1, 1, 2, 2, -1, -1])
        true_labels = np.array([0, 0, 1, 1, 2, 2, 0, 1])
        
        evaluator = ModelEvaluator()
        results = evaluator.evaluate(predictions, true_labels)
        
        assert "coverage" in results
        assert "accuracy" in results
        assert "f1_macro" in results
        assert results["coverage"] == 0.75
        assert results["accuracy"] == 1.0  # 过滤后的准确率


class TestTextCNNBaseline:
    """测试TextCNN基线"""
    
    def test_textcnn_mock(self):
        """测试TextCNN初始化（不实际训练）"""
        from src.models import TextCNNClassifier
        
        classifier = TextCNNClassifier(embedding_dim=100, epochs=5)
        info = classifier.get_model_info()
        
        assert info["embedding_dim"] == 100
        assert info["epochs"] == 5
