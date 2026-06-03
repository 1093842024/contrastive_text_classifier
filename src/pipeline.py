"""完整的实验管道"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import json
from loguru import logger

from .utils.config import load_config, load_labels, get_model_config
from .models.embeddings import ModelRegistry
from .models.textcnn_baseline import TextCNNClassifier
from .data.dataset import download_tnews_dataset, load_raw_dataset, prepare_dataset
from .data.preprocessing import clean_text, split_dataset
from .data.corpus_builder import CorpusBuilder
from .retrieval.faiss_index import FaissIndexManager
from .threshold.optimizer import ThresholdOptimizer
from .classifier.predictor import ContrastiveClassifier
from .evaluation.metrics import ModelEvaluator


class ExperimentPipeline:
    """实验管道"""

    def __init__(self, config_path: Optional[str] = None):
        self.config = load_config(config_path)
        self.labels = load_labels()
        self.paths = self.config["paths"]

        for dir_path in self.paths.values():
            Path(dir_path).mkdir(parents=True, exist_ok=True)

        logger.info("Experiment pipeline initialized")

    def run_full_experiment(
        self,
        models: Optional[List[str]] = None,
        save_results: bool = True
    ) -> Dict:
        """运行完整实验

        Args:
            models: 要测试的模型列表（None=全部）
            save_results: 是否保存结果

        Returns:
            all_results: 所有模型的评估结果
        """
        logger.info("=" * 80)
        logger.info("Starting Full Experiment Pipeline")
        logger.info("=" * 80)

        # 1. 加载数据
        logger.info("\n[1/7] Loading and preprocessing data...")
        train_df, val_df, test_df = self._load_data()

        train_texts = train_df["text"].tolist()
        train_labels = train_df["labels"].tolist()
        test_texts = test_df["text"].tolist()
        test_labels = test_df["labels"].tolist()

        # 2. 对比学习模型
        logger.info("\n[2/7] Running contrastive models...")
        if models is None:
            models = [m["name"] for m in self.config["models"]]

        contrastive_results = {}
        for model_name in models:
            logger.info(f"\n{'='*60}\nProcessing model: {model_name}\n{'='*60}")
            result = self._run_contrastive_model(
                model_name, train_texts, train_labels, test_texts, test_labels
            )
            contrastive_results[model_name] = result

        # 3. TextCNN基线
        logger.info("\n[3/7] Running TextCNN baseline...")
        textcnn_result = self._run_textcnn_baseline(
            train_texts, train_labels, test_texts, test_labels
        )

        # 4. 汇总比较
        logger.info("\n[4/7] Comparing models...")
        all_results = {**contrastive_results, "textcnn": textcnn_result}
        evaluator = ModelEvaluator(self.labels)
        comparison_df = evaluator.compare_models(all_results)

        # 5. 生成报告
        logger.info("\n[5/7] Generating reports...")
        reports = self._generate_reports(all_results, comparison_df)

        # 6. 保存结果
        if save_results:
            logger.info("\n[6/7] Saving results...")
            self._save_results(all_results, comparison_df, reports)

        # 7. 总结
        logger.info("\n[7/7] Experiment complete!")
        self._print_summary(all_results)

        return all_results

    def _load_data(self):
        """加载和分割数据"""
        raw_dir = self.paths["raw_dir"]
        raw_path = Path(raw_dir) / "tnews_raw.csv"

        # 如果本地没有缓存，则下载
        if not raw_path.exists():
            logger.info("Downloading TNews dataset from HuggingFace...")
            download_tnews_dataset(output_dir=raw_dir)

        df = load_raw_dataset(raw_path)
        df = prepare_dataset(
            df,
            min_length=self.config["data"]["min_text_length"],
            max_length=self.config["data"]["max_text_length"]
        )

        train_df, val_df, test_df = split_dataset(
            df,
            test_ratio=self.config["data"]["test_ratio"],
            val_ratio=self.config["data"]["val_ratio"],
            random_seed=self.config["data"]["random_seed"]
        )

        logger.info(f"Data split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        return train_df, val_df, test_df

    def _run_contrastive_model(
        self,
        model_name: str,
        train_texts: List[str],
        train_labels: List[int],
        test_texts: List[str],
        test_labels: List[int]
    ) -> Dict:
        """运行单个对比学习模型"""
        model_config = get_model_config(self.config, model_name)
        model = ModelRegistry.create(model_name)

        # 编码
        logger.info(f"Encoding {len(train_texts)} training texts...")
        train_embeddings = model.encode(train_texts, batch_size=32, show_progress=True)

        logger.info(f"Encoding {len(test_texts)} test texts...")
        test_embeddings = model.encode(test_texts, batch_size=32, show_progress=True)

        # 聚类构建语料库
        logger.info("Building corpus with K-means clustering...")
        corpus_builder = CorpusBuilder(
            n_clusters_per_class=self.config["corpus"]["n_clusters_per_class"]
        )
        corpus_embeddings, corpus_labels = corpus_builder.build_corpus(
            train_embeddings, np.array(train_labels)
        )

        # FAISS索引
        logger.info("Building FAISS index...")
        index_manager = FaissIndexManager(dimension=model_config["dimension"], index_type="Flat")
        index_manager.build_index(corpus_embeddings)

        # 分类器
        classifier = ContrastiveClassifier(
            index_manager=index_manager,
            corpus_labels=corpus_labels
        )

        # 阈值优化（用测试集前1/3做验证）
        val_size = len(test_texts) // 3
        val_embeddings = test_embeddings[:val_size]
        val_labels_arr = np.array(test_labels[:val_size])
        final_test_embeddings = test_embeddings[val_size:]
        final_test_labels = np.array(test_labels[val_size:])

        logger.info("Optimizing threshold and predicting...")
        predictions, threshold, opt_info = classifier.predict_with_threshold_optimization(
            final_test_embeddings,
            val_embeddings,
            val_labels_arr,
            top_k=self.config["retrieval"]["top_k"],
            n_probe=self.config["retrieval"]["n_probe"],
            optimization_metric=self.config["threshold"]["optimization_metric"]
        )

        # 评估
        evaluator = ModelEvaluator(self.labels)
        results = evaluator.evaluate(predictions, final_test_labels)
        results["model_info"] = model.get_model_info()
        results["threshold"] = threshold
        results["optimization_info"] = opt_info

        return results

    def _run_textcnn_baseline(
        self,
        train_texts: List[str],
        train_labels: List[int],
        test_texts: List[str],
        test_labels: List[int]
    ) -> Dict:
        """运行TextCNN基线"""
        model_path = str(Path(self.paths["experiments_dir"]) / "textcnn_model.bin")
        classifier = TextCNNClassifier()
        classifier.train(train_texts, train_labels, save_path=model_path)

        predictions, probabilities = classifier.predict(test_texts)

        evaluator = ModelEvaluator(self.labels)
        results = evaluator.evaluate(np.array(predictions), np.array(test_labels))
        results["model_info"] = classifier.get_model_info()

        return results

    def _generate_reports(self, all_results: Dict, comparison_df) -> Dict:
        """生成各模型评估报告"""
        evaluator = ModelEvaluator(self.labels)
        reports = {}
        for model_name, results in all_results.items():
            reports[model_name] = evaluator.generate_report(results, model_name)
        reports["comparison"] = comparison_df.to_string()
        return reports

    def _save_results(self, all_results: Dict, comparison_df, reports: Dict) -> None:
        """保存结果到文件"""
        experiments_dir = Path(self.paths["experiments_dir"])
        experiments_dir.mkdir(parents=True, exist_ok=True)

        # JSON结果（去掉不可序列化的字段）
        results_json = {}
        for model_name, results in all_results.items():
            clean = {k: v for k, v in results.items()
                     if k not in ("classification_report", "confusion_matrix")}
            # Convert numpy types to Python types for JSON serialization
            for k2, v2 in clean.items():
                if isinstance(v2, (np.integer,)):
                    clean[k2] = int(v2)
                elif isinstance(v2, (np.floating,)):
                    clean[k2] = float(v2)
                elif isinstance(v2, np.ndarray):
                    clean[k2] = v2.tolist()
            results_json[model_name] = clean

        with open(experiments_dir / "results.json", "w") as f:
            json.dump(results_json, f, indent=2, default=str)

        comparison_df.to_csv(experiments_dir / "model_comparison.csv", index=False)

        with open(experiments_dir / "evaluation_report.txt", "w") as f:
            for report in reports.values():
                f.write(report + "\n\n")

        logger.success(f"Results saved to {experiments_dir}")

    def _print_summary(self, all_results: Dict) -> None:
        """打印实验总结"""
        logger.info("\n" + "=" * 80)
        logger.info("EXPERIMENT SUMMARY")
        logger.info("=" * 80)

        for model_name, results in all_results.items():
            logger.info(f"\n{model_name}:")
            logger.info(f"  F1-macro: {results.get('f1_macro', 0):.4f}")
            logger.info(f"  F1-micro: {results.get('f1_micro', 0):.4f}")
            logger.info(f"  Accuracy: {results.get('accuracy', 0):.4f}")
            logger.info(f"  Coverage: {results.get('coverage', 0):.4f}")


def main():
    """主函数入口"""
    import argparse

    parser = argparse.ArgumentParser(description="Run contrastive text classification experiment")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--models", nargs="+", type=str, default=None, help="Models to test")
    parser.add_argument("--no-save", action="store_true", help="Don't save results")
    args = parser.parse_args()

    pipeline = ExperimentPipeline(config_path=args.config)
    pipeline.run_full_experiment(
        models=args.models,
        save_results=not args.no_save
    )

    logger.success("Experiment completed successfully!")


if __name__ == "__main__":
    main()
