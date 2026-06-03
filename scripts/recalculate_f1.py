#!/usr/bin/env python3
"""重新计算所有实验的真实F1值

当前F1 = 2 × accuracy × coverage / (accuracy + coverage) 是错误的。
正确F1应基于Precision和Recall计算：

投票制方案：
- Precision = accuracy（已分类样本中正确分类的比例）
- Recall = coverage × accuracy（所有真实样本中被正确分类的比例）
- F1 = 2 × Precision × Recall / (Precision + Recall)

标签命中制方案：
- Precision = accuracy（已分类样本中正确分类的比例）
- Recall = hit_eval.recall（至少有一个正确标签种子命中的样本比例）
- F1 = 2 × Precision × Recall / (Precision + Recall)

TextCNN基线：
- 使用sklearn标准计算：Precision_macro, Recall_macro, F1_macro
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict

BASE = Path("/Users/glennge/work/github/codex_coding/contrastive-text-classifier/experiments")

LABEL_NAMES = {
    0: "故事", 1: "文化", 2: "娱乐", 3: "体育", 4: "财经",
    5: "房产", 6: "汽车", 7: "教育", 8: "科技", 9: "军事",
    10: "旅游", 11: "世界", 12: "股票", 13: "农业", 14: "游戏"
}


def compute_true_f1_from_per_label(per_label):
    """从per_label数据计算真实F1_macro"""
    f1s, precs, recalls = [], [], []
    for label_key, label_data in per_label.items():
        acc = label_data.get('accuracy', 0)
        cov = label_data.get('coverage', 0)
        p = acc
        r = cov * acc
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        f1s.append(f1)
        precs.append(p)
        recalls.append(r)
    return {
        'f1_macro': float(np.mean(f1s)),
        'precision_macro': float(np.mean(precs)),
        'recall_macro': float(np.mean(recalls)),
    }


def compute_true_f1_aggregate(accuracy, coverage):
    """从aggregate accuracy和coverage计算真实F1"""
    precision = accuracy
    recall = coverage * accuracy
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {'f1': float(f1), 'precision': float(precision), 'recall': float(recall)}


def compute_label_hit_f1(accuracy, hit_recall):
    """标签命中制F1计算"""
    precision = accuracy
    recall = hit_recall
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {'f1': float(f1), 'precision': float(precision), 'recall': float(recall)}


def process_v2():
    with open(BASE / "v2_sweep/results.json") as f:
        d = json.load(f)
    results = []
    for item in d:
        config = item['config']
        for method in ['independent', 'unified']:
            if method in item:
                m = item[method]
                old_f1 = m.get('f1', 0)
                new = compute_true_f1_aggregate(m['accuracy'], m['coverage'])
                results.append({
                    'version': 'V2', 'strategy': f"tp={config['target_precision']}, k={config['search_k']}, {method}",
                    'coverage': m['coverage'], 'accuracy': m['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1'],
                    'precision': new['precision'], 'recall': new['recall'],
                    'has_per_label': False,
                })
    return results


def process_v3():
    with open(BASE / "v3_results/results.json") as f:
        d = json.load(f)
    results = []
    for item in d:
        config = item['config']
        for method in ['single_seed', 'vote_k5', 'vote_k10', 'unified']:
            if method in item:
                m = item[method]
                old_f1 = m.get('f1', 0)
                new = compute_true_f1_aggregate(m['accuracy'], m['coverage'])
                results.append({
                    'version': 'V3', 'strategy': f"s={config['seed_size']}, tp={config['target_precision']}, {method}",
                    'coverage': m['coverage'], 'accuracy': m['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1'],
                    'precision': new['precision'], 'recall': new['recall'],
                    'has_per_label': False,
                })
    return results


def process_v4():
    with open(BASE / "v4_finetune/results.json") as f:
        d = json.load(f)
    results = []
    for item in d:
        config = item['config']
        for method in ['vote', 'unified']:
            if method in item:
                m = item[method]
                old_f1 = m.get('f1', 0)
                new = compute_true_f1_aggregate(m['accuracy'], m['coverage'])
                results.append({
                    'version': 'V4', 'strategy': f"lr={config.get('learning_rate', '?')}, ep={config.get('epochs', '?')}, {method}",
                    'coverage': m['coverage'], 'accuracy': m['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1'],
                    'precision': new['precision'], 'recall': new['recall'],
                    'has_per_label': False,
                })
    return results


def process_v5():
    with open(BASE / "v5_optimization/results.json") as f:
        d = json.load(f)
    results = []
    for section in ['P1', 'P2', 'P4', 'P5']:
        for item in d.get(section, []):
            m = item.get('vote', item)
            if 'vote' in item:
                m = item['vote']
            old_f1 = m.get('f1', 0)
            new = compute_true_f1_aggregate(m.get('accuracy', 0), m.get('coverage', 0))
            results.append({
                'version': f'V5-{section}', 'strategy': item.get('strategy', item.get('model_name', '?')),
                'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                'old_f1': old_f1, 'new_f1': new['f1'],
                'precision': new['precision'], 'recall': new['recall'],
                'has_per_label': False,
            })
    if 'P6' in d:
        p6 = d['P6']
        m = p6.get('vote', {})
        old_f1 = m.get('f1', 0)
        if 'per_label' in p6:
            new = compute_true_f1_from_per_label(p6['per_label'])
            results.append({
                'version': 'V5-P6', 'strategy': 'gte-base-zh, vote_k=15',
                'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                'old_f1': old_f1, 'new_f1': new['f1_macro'],
                'precision': new['precision_macro'], 'recall': new['recall_macro'],
                'has_per_label': True,
            })
    return results


def process_v6():
    with open(BASE / "v6_cross_model/results.json") as f:
        d = json.load(f)
    results = []
    for model_name in d:
        model = d[model_name]
        for vk in model['experiments']:
            exp = model['experiments'][vk]
            old_f1 = exp.get('f1', 0)
            if 'per_label' in exp:
                new = compute_true_f1_from_per_label(exp['per_label'])
                results.append({
                    'version': 'V6', 'strategy': f"{model_name}, {vk}",
                    'coverage': exp['coverage'], 'accuracy': exp['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1_macro'],
                    'precision': new['precision_macro'], 'recall': new['recall_macro'],
                    'has_per_label': True,
                })
            else:
                new = compute_true_f1_aggregate(exp['accuracy'], exp['coverage'])
                results.append({
                    'version': 'V6', 'strategy': f"{model_name}, {vk}",
                    'coverage': exp['coverage'], 'accuracy': exp['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1'],
                    'precision': new['precision'], 'recall': new['recall'],
                    'has_per_label': False,
                })
    return results


def process_v7():
    with open(BASE / "v7_sota_models/results.json") as f:
        d = json.load(f)
    results = []
    for model_name in d:
        model = d[model_name]
        for vk in model['experiments']:
            exp = model['experiments'][vk]
            old_f1 = exp.get('f1', 0)
            if 'per_label' in exp:
                new = compute_true_f1_from_per_label(exp['per_label'])
                results.append({
                    'version': 'V7', 'strategy': f"{model_name}, {vk}",
                    'coverage': exp['coverage'], 'accuracy': exp['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1_macro'],
                    'precision': new['precision_macro'], 'recall': new['recall_macro'],
                    'has_per_label': True,
                })
            else:
                new = compute_true_f1_aggregate(exp['accuracy'], exp['coverage'])
                results.append({
                    'version': 'V7', 'strategy': f"{model_name}, {vk}",
                    'coverage': exp['coverage'], 'accuracy': exp['accuracy'],
                    'old_f1': old_f1, 'new_f1': new['f1'],
                    'precision': new['precision'], 'recall': new['recall'],
                    'has_per_label': False,
                })
    return results


def process_v8():
    with open(BASE / "v8_seed_threshold_optimization/results.json") as f:
        d = json.load(f)
    results = []
    for model_name in d:
        model = d[model_name]
        for section in ['A', 'B', 'C']:
            if section in model and isinstance(model[section], list):
                for item in model[section]:
                    for method in ['vote', 'unified']:
                        if method in item:
                            m = item[method]
                            old_f1 = m.get('f1', 0)
                            new = compute_true_f1_aggregate(m['accuracy'], m['coverage'])
                            results.append({
                                'version': f'V8-{section}',
                                'strategy': f"{model_name}, {item.get('strategy', '?')}, {method}",
                                'coverage': m['coverage'], 'accuracy': m['accuracy'],
                                'old_f1': old_f1, 'new_f1': new['f1'],
                                'precision': new['precision'], 'recall': new['recall'],
                                'has_per_label': False,
                            })
    return results


def process_v9():
    with open(BASE / "v9_plan_ab/results.json") as f:
        d = json.load(f)
    results = []
    for plan in ['plan_a', 'plan_b']:
        if plan in d:
            for item in d[plan]['results']:
                m = item.get('vote', {})
                old_f1 = m.get('f1', 0)
                if 'per_label' in item:
                    new = compute_true_f1_from_per_label(item['per_label'])
                    results.append({
                        'version': f'V9-{plan.replace("plan_", "").upper()}',
                        'strategy': item.get('strategy', '?'),
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1_macro'],
                        'precision': new['precision_macro'], 'recall': new['recall_macro'],
                        'has_per_label': True,
                    })
                else:
                    new = compute_true_f1_aggregate(m.get('accuracy', 0), m.get('coverage', 0))
                    results.append({
                        'version': f'V9-{plan.replace("plan_", "").upper()}',
                        'strategy': item.get('strategy', '?'),
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1'],
                        'precision': new['precision'], 'recall': new['recall'],
                        'has_per_label': False,
                    })
    return results


def process_v10():
    with open(BASE / "v10_seed_expansion/results.json") as f:
        d = json.load(f)
    results = []
    for model_key in ['gte_seed_expansion', 'dmeta_seed_expansion']:
        if model_key in d:
            for item in d[model_key]['results']:
                m = item.get('vote', {})
                old_f1 = m.get('f1', 0)
                if 'per_label' in item:
                    new = compute_true_f1_from_per_label(item['per_label'])
                    results.append({
                        'version': 'V10',
                        'strategy': f"{model_key.replace('_seed_expansion', '')}, {item.get('strategy', '?')}",
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1_macro'],
                        'precision': new['precision_macro'], 'recall': new['recall_macro'],
                        'has_per_label': True,
                    })
                else:
                    new = compute_true_f1_aggregate(m.get('accuracy', 0), m.get('coverage', 0))
                    results.append({
                        'version': 'V10',
                        'strategy': f"{model_key.replace('_seed_expansion', '')}, {item.get('strategy', '?')}",
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1'],
                        'precision': new['precision'], 'recall': new['recall'],
                        'has_per_label': False,
                    })
    return results


def process_v11():
    with open(BASE / "v11_label_hit/results.json") as f:
        d = json.load(f)
    results = []
    for section in ['A', 'B', 'C']:
        if section in d and isinstance(d[section], list):
            for item in d[section]:
                m = item.get('vote', {})
                he = item.get('hit_eval') or {}
                old_f1 = m.get('f1', 0)
                prediction_method = item.get('prediction_method', 'voting')
                
                if 'per_label' in item and item['per_label']:
                    # V11-C: has vote per_label
                    new = compute_true_f1_from_per_label(item['per_label'])
                    results.append({
                        'version': f'V11-{section}',
                        'strategy': item.get('strategy', '?'),
                        'method': prediction_method,
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1_macro'],
                        'precision': new['precision_macro'], 'recall': new['recall_macro'],
                        'has_per_label': True,
                    })
                elif prediction_method == 'label_hit' and he.get('recall'):
                    # V11-A/B label_hit: use hit_eval.recall as true recall
                    new = compute_label_hit_f1(m.get('accuracy', 0), he['recall'])
                    results.append({
                        'version': f'V11-{section}',
                        'strategy': item.get('strategy', '?'),
                        'method': prediction_method,
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1'],
                        'precision': new['precision'], 'recall': new['recall'],
                        'has_per_label': False,
                        'note': 'Uses hit_eval.recall as true Recall',
                    })
                else:
                    # V11-A/B voting: no per_label, use aggregate
                    new = compute_true_f1_aggregate(m.get('accuracy', 0), m.get('coverage', 0))
                    results.append({
                        'version': f'V11-{section}',
                        'strategy': item.get('strategy', '?'),
                        'method': prediction_method,
                        'coverage': m.get('coverage', 0), 'accuracy': m.get('accuracy', 0),
                        'old_f1': old_f1, 'new_f1': new['f1'],
                        'precision': new['precision'], 'recall': new['recall'],
                        'has_per_label': False,
                    })
    return results


def process_textcnn():
    with open(BASE / "results.json") as f:
        d = json.load(f)
    textcnn = d.get('textcnn', {})
    return [{
        'version': 'TextCNN', 'strategy': 'TextCNN基线（传统监督）',
        'coverage': 1.0, 'accuracy': textcnn.get('accuracy', 0),
        'old_f1': 2 * textcnn.get('accuracy', 0) * 1.0 / (textcnn.get('accuracy', 0) + 1.0),
        'new_f1': textcnn.get('f1_macro', 0),
        'precision': textcnn.get('precision_macro', 0),
        'recall': textcnn.get('recall_macro', 0),
        'has_per_label': True,
        'note': 'TextCNN uses sklearn f1_macro directly',
    }]


def main():
    all_results = []
    
    print("=" * 120)
    print("重新计算所有实验的真实F1值")
    print("=" * 120)
    
    processors = [
        ("TextCNN", process_textcnn), ("V2", process_v2), ("V3", process_v3),
        ("V4", process_v4), ("V5", process_v5), ("V6", process_v6),
        ("V7", process_v7), ("V8", process_v8), ("V9", process_v9),
        ("V10", process_v10), ("V11", process_v11),
    ]
    
    for name, processor in processors:
        try:
            results = processor()
            all_results.extend(results)
            print(f"\n{'='*100}")
            print(f"  {name} 实验结果")
            print(f"{'='*100}")
            print(f"{'策略':<60} {'Cov':>6} {'Acc':>6} {'旧F1':>7} {'新F1':>7} {'Prec':>7} {'Recall':>7}")
            print("-" * 120)
            for r in results:
                print(f"{r['strategy']:<60} {r['coverage']:>6.4f} {r['accuracy']:>6.4f} "
                      f"{r['old_f1']:>7.4f} {r['new_f1']:>7.4f} {r['precision']:>7.4f} {r['recall']:>7.4f}")
        except Exception as e:
            print(f"\n{name} 处理失败: {e}")
            import traceback; traceback.print_exc()
    
    output_path = BASE / "f1_recalculation.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n结果已保存到: {output_path}")
    
    # Top 30 by new F1
    sorted_results = sorted(all_results, key=lambda x: x['new_f1'], reverse=True)
    print(f"\n{'='*120}")
    print("  全局排名（按新F1降序）")
    print(f"{'='*120}")
    print(f"{'#':>4} {'版本':<10} {'策略':<55} {'Cov':>6} {'Acc':>6} {'旧F1':>7} {'新F1':>7} {'Prec':>7} {'Rec':>7}")
    print("-" * 120)
    for i, r in enumerate(sorted_results[:30], 1):
        print(f"{i:>4} {r['version']:<10} {r['strategy']:<55} {r['coverage']:>6.4f} {r['accuracy']:>6.4f} "
              f"{r['old_f1']:>7.4f} {r['new_f1']:>7.4f} {r['precision']:>7.4f} {r['recall']:>7.4f}")


if __name__ == "__main__":
    main()
