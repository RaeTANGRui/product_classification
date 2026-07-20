'''
    训练脚本（定义训练器类）
'''
import time
from dataclasses import dataclass
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

from common.config import *
from preprocess.dataset import get_dataset

@dataclass
class TrainConfig:
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    save_steps: int = SAVE_STEPS

    # 保存目录
    output_dir: str = MODELS_DIR
    log_dir: str = LOGS_DIR

    # 早停相关配置
    early_stopping_metric: str = 'loss'
    early_stopping_patience: int = 2

# 定义训练器类，训练模型并保存最佳模型
class Trainer:
    # 初始化
    def __init__(self, model, train_dataset, valid_dataset, collate_fn, compute_metrics_fn, device, train_config=TrainConfig()):

        # 保存训练相关配置
        self.train_config = train_config
        # 设备和模型
        self.device = device
        self.model = model.to(device)

        # 数据集和函数
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        # 把长短不一的数据 padding 成等长，才能组成 batch
        self.collate_fn = collate_fn
        # 计算 accuracy/f1 等指标，判断模型好坏
        self.compute_metrics_fn = compute_metrics_fn

        # 优化器
        self.optimizer = optim.Adam(model.parameters(), lr=train_config.learning_rate)
        # 日志写入器 写日志到 TensorBoard，可视化训练过程
        self.writer = SummaryWriter(LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))

        # 全局变量
        self.early_stopping_best_score = -float('inf')  # 初始得分，损失最大，得分最小
        self.early_stopping_counter = 0 # 容忍度计数器
        self.steps = 1 # 全局步数计数器，控制"每N步验证一次"

    # 内部方法：获取数据加载器
    def _get_loader(self, dataset, shuffle=False):
        dataset.set_format(type='torch')

        # 创建DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=self.train_config.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn
        )

        return dataloader

    # 内部方法：早停判断，根据验证指标和状态，返回bool值
    # 接收一个 metrics 字典，判断是否应该早停
    # 如 {'loss': 0.35, 'accuracy': 0.91, 'f1': 0.89}，
    def _should_early_stop(self, metrics):
        # 先根据配置，获取需要的具体指标
        metric = metrics[self.train_config.early_stopping_metric]
        # 将指标转换为“得分”
        score = -metric if self.train_config.early_stopping_metric == 'loss' else metric

        # 判断：如果大于历史最佳得分，就保存模型，返回False
        if score > self.early_stopping_best_score:
            self.early_stopping_best_score = score
            self.early_stopping_counter = 0     # 计数器清零
            self.model.save_pretrained(self.train_config.output_dir)
            tqdm.write("模型保存成功！")
            return False
        else:
            # 如果没有超过最佳得分，容忍度计数器加1
            self.early_stopping_counter += 1
            # 如果达到了容忍度，就返回True
            if self.early_stopping_counter >= self.train_config.early_stopping_patience:
                return True
            else:
                return False

    # 内部方法：训练一个批次（一步迭代），返回损失
    # inputs 来自 DataLoader 的一个batch，是一个字典
    def _train_one_step(self, inputs):
        self.model.train()
        # 把输入数据移动到设备上
        inputs = { k:v.to(self.device) for k,v in inputs.items() }

        # 1. 前向传播
        # **inputs 是字典解包，把字典的每个键值对自动展开成 键=值 的形式传给函数。
        # self.model(input_ids=..., token_type_ids=..., attention_mask=..., labels=...)
        outputs = self.model(**inputs)

        # 2. 计算损失：模型内部自动计算
        # 传入了 labels，outputs 会自动包含 loss 和 logits（预测概率）
        loss = outputs.loss

        # 3. 反向传播
        loss.backward()

        # 4. 更新参数
        self.optimizer.step()

        # 5. 梯度清零
        self.optimizer.zero_grad()

        return loss.item() # 返回 loss 的数值（用于记录日志）

    # 核心方法：训练
    def train(self):
        # 获取数据加载器（训练集 shuffle=True）
        train_loader = self._get_loader(self.train_dataset, shuffle=True)

        # BATCH_SIZE = 32；EPOCHS = 100
        for epoch in range(self.train_config.epochs):
            # 每次循环，inputs 是一个 batch（32条数据），格式是字典
            for inputs in tqdm(train_loader, desc=f'训练[Epoch {epoch+1}]'):
                # 调用内部方法，得到当前损失
                this_loss = self._train_one_step(inputs)

                # save_steps默认 10，即每训练 10 步做一次验证。
                if self.steps % self.train_config.save_steps == 0:
                    tqdm.write(f'[Epoch:{epoch+1} | Step:{self.steps}] Loss: {this_loss:.6f}')
                    # 记录训练日志
                    self.writer.add_scalar('loss', this_loss, self.steps)

                    # 验证，得到评价指标
                    metrics = self.evaluate()
                    metrics_str = '|'.join( [ f'{k}:{v:.4f}' for k,v in metrics.items() ] )
                    tqdm.write(f'[评价指标]{metrics_str}')

                    # 早停判断及保存模型
                    if self._should_early_stop(metrics):
                        tqdm.write(f'早停！')
                        return

                self.steps += 1

    # 核心方法：评估（验证），返回评价指标（字典）{'loss': 0.126, 'accuracy': 0.915}
    def evaluate(self) -> dict:
        # 获取加载器
        dataloader = self._get_loader(self.valid_dataset)

        self.model.eval()

        total_loss = 0
        all_predictions = []
        all_labels = []

        # 按批次遍历数据加载器
        with torch.no_grad():
            for inputs in tqdm(dataloader, desc='[验证]'):
                inputs = { k: v.to(self.device) for k, v in inputs.items() }
                # 前向传播
                outputs = self.model(**inputs)
                # 累加损失
                total_loss += outputs.loss.item()
                # 得到预测结果
                predictions = torch.argmax(outputs.logits, dim=-1)
                # 添加到结果列表
                all_predictions.extend(predictions.tolist()) # predictions 是 PyTorch tensor（可能在 GPU 上，不是普通 Python 对象）
                all_labels.extend(inputs['labels'].tolist())
        # 指标1：平均损失
        loss = total_loss / len(dataloader)
        # 指标2：使用用户传入的自定义计算函数，得到评价指标字典
        # 算出 accuracy, f1
        metrics = self.compute_metrics_fn(all_predictions, all_labels)

        return {'loss': loss, **metrics}
        # 不解包 metrics 会被当作一个整体 value
        # result = {'loss': loss, 'metrics': metrics}

# 训练函数
def train():
    # 1. 定义设备
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    # 2. 定义分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH)

    # 3. 加载标签列表
    with open(MODELS_DIR/LABELS_FILE, 'r', encoding='utf-8') as f:
        labels_list = f.read().splitlines() # labels_list = ['电子产品', '服装', '食品', '图书']
    id2label = { id:label for id,label in enumerate(labels_list) }
    label2id = { label:id for id,label in enumerate(labels_list) }

    # 4. 定义模型
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME_OR_PATH,
        num_labels=len(labels_list), #分类类别数。不写则默认为 2（二分类）
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    # 将模型（含配置）保存到本地目录 MODELS_DIR。
    model.save_pretrained(MODELS_DIR)
    # 保存后的 config.json 里会有：
    # {
    #   "num_labels": 4,
    #   "id2label": {"0": "电子产品", "1": "服装", "2": "食品", "3": "图书"},
    #   "label2id": {"电子产品": 0, "服装": 1, "食品": 2, "图书": 3},
    #   ...
    # }

    # 5. 创建训练集和函数
    # 从本地磁盘加载预处理好的数据集，默认加载训练集。
    train_dataset = get_dataset().select(range(2000))
    # 每个 epoch 结束后，在验证集上评估。如果训练 loss 持续下降但验证 loss 开始上升 → 过拟合信号
    valid_dataset = get_dataset(type='valid').select(range(100))
    # 数据对齐器：将数据转换为模型输入格式
    collate_fn = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors='pt'
    )

    # 计算 accuracy/f1 等指标，判断模型好坏
    def compute_metrics_fn(all_predictions, all_labels) -> dict:
        accuracy = accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        return {'accuracy': accuracy, 'f1': f1}

    # 创建训练器
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
        collate_fn=collate_fn,
        compute_metrics_fn=compute_metrics_fn,
        device=device,
    )
    # 训练
    trainer.train()

if __name__ == '__main__':
    train()