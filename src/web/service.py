import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.config import MODEL_NAME_OR_PATH, MODELS_DIR
from runner.predict import Predictor

# 定义一个标题分类预测服务
class TitlePredictionService:
    # 初始化
    def __init__(self):
        # 1. 定义设备
        device = self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

        # 2. 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH)

        # 3. 定义、加载最佳模型
        model = AutoModelForSequenceClassification.from_pretrained(MODELS_DIR / 'best')

        # 创建一个预测器
        self.predictor = Predictor(model, tokenizer, device)

    # 预测标题分类
    def predict(self, title: str) -> str:
        return self.predictor.predict(title)
