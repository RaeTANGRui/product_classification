'''
    推理预测脚本（定义预测器类）
'''

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from common.config import *

class Predictor():
    # 初始化
    def __init__(self, model, tokenizer, device):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device

    # 核心方法：预测（传入文本，返回预测分类）
    def predict(self, text: str | list[str]) -> str | list[str]:
        # 判断输入是否为单句话（str），统一成列表形式
        is_str = isinstance(text, str)
        if is_str:
            text = [text]

        # 1. 分词，得到模型输入
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )

        # 2. 前向传播
        self.model.eval()
        inputs = { k:v.to(self.device) for k,v in inputs.items() }
        with torch.no_grad():
            outputs = self.model(**inputs)

        # 3. 根据输出，预测分类标签
        pred_ids = outputs.logits.argmax(dim=-1).tolist()
        pred_labels = [ self.model.config.id2label[pred_id] for pred_id in pred_ids ]

        # 如果是单句话，降维返回
        if is_str:
            return pred_labels[0]
        return pred_labels

# 预测脚本
def predict():
    # 1. 定义设备
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    # 2. 定义分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH)

    # 3. 定义并加载最佳模型
    model = AutoModelForSequenceClassification.from_pretrained(MODELS_DIR / 'best')

    # 创建预测器
    predictor = Predictor(model, tokenizer, device)

    # 预测
    text = '好奇心钻装纸尿裤L40片9-14kg'
    print('-------1--------')
    print(predictor.predict(text))

    texts = ['瓦伦丁Wurenbacher小麦西柚啤酒500ml*12听整箱装德国原装进口果啤', '三鲜狮子头200g/2只 内含两枚Q弹大肉丸 送清汤料包 加热即食 半成品方便', '齐心Comix40ml红色快干清洁印油办公文具B3713']
    print(predictor.predict(texts))
    print('-------2--------')


if __name__ == '__main__':
    predict()