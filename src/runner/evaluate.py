'''
    评估脚本
'''
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

from common.config import *
from preprocess.dataset import get_dataset
from runner.train import Trainer


def evaluate():
    # 1. 定义设备
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    # 2. 定义分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH)

    # 3. 定义模型
    model = AutoModelForSequenceClassification.from_pretrained(MODELS_DIR / 'best')

    # 4. 创建训练集和函数
    test_dataset = get_dataset(type='test')
    collate_fn = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors='pt'
    )

    def compute_metrics_fn(all_predictions, all_labels) -> dict:
        accuracy = accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        return {'accuracy': accuracy, 'f1': f1}

    # 5. 创建训练器
    trainer = Trainer(
        model=model,
        train_dataset=None,
        valid_dataset=test_dataset,
        collate_fn=collate_fn,
        compute_metrics_fn=compute_metrics_fn,
        device=device,
    )

    # 6. 评估
    metrics = trainer.evaluate()
    print("评估结果：", metrics)

if __name__ == '__main__':
    evaluate()