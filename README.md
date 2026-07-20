# 🏷️ 智能商品分类系统

> 基于 BERT 的中文商品标题自动分类引擎，覆盖 30 个商品品类，提供训练、评估、推理与 Web 服务一站式能力。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.57+-ffd21f.svg)](https://huggingface.co/transformers/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📖 项目简介

**智能商品分类系统** 是一个面向电商商品发布场景的深度学习文本分类项目。系统接收用户输入的商品标题（如"瓦伦丁小麦西柚啤酒500ml*12听整箱装德国原装进口果啤"），自动预测其所属品类（如"酒饮冲调"）。

项目基于预训练的 **BERT-base-Chinese** 模型进行微调（Fine-tuning），使用自定义实现的训练器（Trainer）完成端到端训练，并通过 FastAPI 提供 RESTful API 与可视化前端界面。

### ✨ 核心特性

- 🚀 **端到端流程**：数据预处理 → 模型训练 → 评估 → 推理 → Web 服务一条龙
- 🧠 **预训练模型**：基于 HuggingFace BERT-base-Chinese 微调
- 📊 **30 大品类**：覆盖电商常见商品分类场景
- ⚡ **早停机制**：基于验证指标自动停止训练，防止过拟合
- 📈 **可视化训练**：集成 TensorBoard，实时监控训练过程
- 🌐 **Web 界面**：内置现代化前端，支持单条/批量预测与历史记录
- 🔌 **REST API**：标准 JSON 接口，方便集成到任意业务系统

---

## 🎯 支持品类

系统支持以下 **30** 个商品品类：

| | | | | | |
|---|---|---|---|---|---|
| 3C数码 | 个护 | 书籍 | 乳品 | 休闲食品 | 健康 |
| 健康食品 | 办公 | 宠物 | 家居 | 家电 | 服饰内衣 |
| 母婴 | 水产 | 水果 | 汽车用品 | 清洁 | 玩具 |
| 礼品 | 粮油速食 | 美妆 | 肉禽蛋 | 蔬菜 | 运动 |
| 酒饮冲调 | 钟表配饰 | 鞋靴箱包 | 餐饮 | 香烟 | 鲜花绿植 |

---

## 🏗️ 项目结构

```
product_classification_mycode/
├── data/                          # 数据目录
│   ├── raw/                       # 原始数据（TSV 格式）
│   │   ├── train.txt              # 训练集
│   │   ├── valid.txt              # 验证集
│   │   └── test.txt               # 测试集
│   └── processed/                 # 预处理后数据（HuggingFace Dataset 格式）
│       ├── train/
│       ├── valid/
│       └── test/
├── pretrained/                    # 预训练模型（BERT-base-Chinese）
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── vocab.txt
├── checkpoints/                   # 训练检查点
│   ├── best/                      # 最佳模型
│   │   ├── config.json
│   │   └── model.safetensors
│   ├── last/                      # 最后一个检查点
│   │   └── checkpoint.pt
│   └── labels.txt                 # 分类标签列表
├── models/                        # 模型输出目录（初始模型保存）
├── logs/                          # TensorBoard 日志
│   └── YYYY-MM-DD_HH-MM-SS/
├── src/                           # 源代码
│   ├── main.py                    # 统一 CLI 入口
│   ├── common/
│   │   ├── __init__.py
│   │   └── config.py              # 全局配置
│   ├── preprocess/
│   │   ├── __init__.py
│   │   ├── preprocess.py          # 数据预处理脚本
│   │   └── dataset.py             # 数据集与 DataLoader
│   ├── runner/
│   │   ├── __init__.py
│   │   ├── train.py               # 训练器与训练入口
│   │   ├── evaluate.py            # 评估脚本
│   │   └── predict.py             # 推理预测器
│   └── web/
│       ├── __init__.py
│       ├── web_app.py             # FastAPI 应用
│       ├── service.py             # 业务服务层
│       ├── schema.py              # 请求/响应模型
│       └── static/
│           └── index.html         # 前端单页应用
├── OPTIMIZATION_SUGGESTIONS.md    # 历史优化建议
└── README.md                      # 项目说明（本文件）
```

---

## 🔧 环境要求

| 依赖 | 版本要求 | 说明 |
|------|---------|------|
| Python | ≥ 3.10 | 使用了 `match/case` 语法与 `str \| list[str]` 类型注解 |
| PyTorch | ≥ 2.0 | 推荐 2.1+ 以获得更好的 MPS 支持 |
| Transformers | ≥ 4.30 | 已验证 4.57.0 |
| datasets | ≥ 2.0 | HuggingFace datasets 库 |
| FastAPI | ≥ 0.100 | Web 框架 |
| uvicorn | ≥ 0.23 | ASGI 服务器 |
| scikit-learn | ≥ 1.0 | 评估指标 |
| tensorboard | ≥ 2.13 | 训练可视化 |
| tqdm | ≥ 4.65 | 进度条 |
| pydantic | ≥ 2.0 | 数据校验 |

### 硬件要求

- **CPU**：可运行（推理较慢）
- **Apple Silicon (M1/M2/M3)**：通过 MPS 加速 ✅ 推荐
- **NVIDIA GPU**：当前代码未直接支持 CUDA，需自行修改 `device` 配置

---

## 📦 安装与部署

### 1. 克隆仓库

```bash
git clone <your-repo-url>
cd product_classification_mycode
```

### 2. 创建虚拟环境

```bash
# 使用 conda
conda create -n product_cls python=3.10
conda activate product_cls

# 或使用 venv
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. 安装依赖

```bash
pip install torch torchvision
pip install transformers datasets accelerate
pip install fastapi uvicorn[standard] pydantic
pip install scikit-learn tensorboard tqdm
```

### 4. 准备预训练模型

将 BERT-base-Chinese 模型文件放入 `pretrained/` 目录，应包含：

```
pretrained/
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── vocab.txt
```

可从 HuggingFace 下载：[google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)

```bash
# 使用 huggingface-cli 下载
huggingface-cli download google-bert/bert-base-chinese \
  --local-dir pretrained \
  --local-dir-use-symlinks False
```

### 5. 准备数据

将原始数据放入 `data/raw/` 目录，文件为 TSV 格式（tab 分隔），每行包含 `label` 和 `text_a` 两列：

```tsv
酒饮冲调	瓦伦丁小麦西柚啤酒500ml*12听整箱装德国原装进口果啤
餐饮	三鲜狮子头200g/2只加热即食
办公	齐心Comix40ml红色快干清洁印油办公文具B3713
```

---

## 🚀 快速开始

### Step 1：数据预处理

将原始 TSV 数据转换为模型可用的 HuggingFace Dataset 格式：

```bash
cd src
python main.py preprocess
```

**预处理流程**：
1. 加载 TSV 数据为 `DatasetDict`
2. 过滤空文本样本
3. 提取标签列表并保存到 `checkpoints/labels.txt`
4. 使用 BERT Tokenizer 进行分词编码
5. 保存到 `data/processed/` 目录

### Step 2：模型训练

```bash
cd src
python main.py train
```

**训练配置**（位于 `src/common/config.py`）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 32 | 批次大小 |
| `EPOCHS` | 100 | 最大训练轮数 |
| `LEARNING_RATE` | 1e-5 | 学习率 |
| `SAVE_STEPS` | 100 | 每隔多少步验证一次 |
| `early_stopping_patience` | 2 | 早停容忍度 |

**训练过程**：
- 每隔 `SAVE_STEPS` 步在验证集上评估
- 根据验证 `loss` 判断是否早停（loss 越小越好）
- 保存最佳模型到 `checkpoints/best/`
- TensorBoard 日志写入 `logs/YYYY-MM-DD_HH-MM-SS/`

**监控训练**：

```bash
tensorboard --logdir logs
```

访问 `http://localhost:6006` 查看训练曲线。

### Step 3：模型评估

```bash
cd src
python -m runner.evaluate
```

输出测试集上的 `accuracy` 与 `f1`（weighted）指标。

### Step 4：启动 Web 服务

```bash
cd src
python -m web.web_app
# 或在 Python 中
python -c "from web.web_app import run_web_server; run_web_server()"
```

访问 `http://localhost:8000` 即可使用 Web 界面。

---

## 🌐 Web API 文档

启动服务后，访问 `http://localhost:8000/docs` 查看自动生成的 Swagger 文档。

### 接口列表

#### 1. `GET /` — 首页

返回前端 HTML 页面。

#### 2. `GET /health` — 健康检查

```bash
curl http://localhost:8000/health
```

**响应**：
```json
{ "status": "ok" }
```

#### 3. `POST /predict` — 商品分类预测

**请求**：

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"title": "瓦伦丁小麦西柚啤酒500ml*12听整箱装德国原装进口果啤"}'
```

**响应**：
```json
{
  "商品标题": "瓦伦丁小麦西柚啤酒500ml*12听整箱装德国原装进口果啤",
  "品类": "酒饮冲调"
}
```

**错误响应**（参数校验失败，HTTP 422）：
```json
{
  "detail": [
    {
      "loc": ["body", "title"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

### 前端功能

- 📝 **单条预测**：输入商品标题，实时返回分类结果
- 📋 **批量预测**：每行一个标题，批量预测并展示为表格
- 📚 **历史记录**：基于 localStorage 保存最近 50 条预测记录
- 📖 **API 文档**：内嵌接口说明，方便开发者查阅

---

## 🛠️ 配置说明

所有配置集中在 `src/common/config.py`：

```python
# 目录路径
ROOT_DIR = Path(__file__).parent.parent.parent
DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
LOGS_DIR = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'checkpoints'

# 文件名
RAW_TRAIN_DATA = 'train.txt'
RAW_TEST_DATA = 'test.txt'
RAW_VALID_DATA = 'valid.txt'
MODEL_NAME_OR_PATH = 'pretrained'  # 建议改为相对路径
LABELS_FILE = 'labels.txt'

# 训练超参数
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-5
SAVE_STEPS = 100
```

> ⚠️ **部署提示**：当前 `MODEL_NAME_OR_PATH` 为绝对路径，部署到其他环境时请修改为相对路径或环境变量。

---

## 🧠 技术架构

### 整体流程

```
原始数据 (TSV) ──► 数据预处理 ──► HuggingFace Dataset
                                          │
                                          ▼
预训练 BERT ──► 微调训练 ◄── Trainer (自定义实现)
                    │
                    ├─ TensorBoard 日志
                    ├─ 早停机制
                    └─ 最佳模型保存
                    │
                    ▼
              最佳模型 (checkpoints/best/)
                    │
                    ▼
            Predictor 推理类
                    │
                    ▼
          FastAPI Web 服务 ──► 前端界面 / REST API
```

### 关键技术点

1. **数据预处理**：使用 `datasets` 库的 `map` + `batched=True` 批量分词，性能优于单条处理
2. **动态 Padding**：使用 `DataCollatorWithPadding`，按批次内最长序列 padding，减少无效计算
3. **早停机制**：监控验证 `loss`，连续 `patience` 次未提升则停止训练
4. **MPS 加速**：自动检测 Apple Silicon GPU，无需 CUDA 即可加速训练
5. **模型加载**：通过 `from_pretrained` 加载完整模型（含 `id2label`/`label2id` 映射）

---

## 📊 模型性能

基于测试集的评估指标（参考值，实际取决于训练数据量与超参）：

| 指标 | 说明 | 典型范围 |
|------|------|---------|
| `accuracy` | 整体准确率 | 0.90 ~ 0.95 |
| `f1 (weighted)` | 加权 F1 分数 | 0.88 ~ 0.94 |
| `loss` | 交叉熵损失 | 0.20 ~ 0.40 |

> 💡 当前 `train.py` 中使用了 `.select(range(1000))` 限制训练数据量（用于调试），正式训练时请移除该限制以获得最佳性能。

---

## 🧪 使用示例

### Python 调用

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from runner.predict import Predictor

# 1. 定义设备
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

# 2. 加载分词器与模型
tokenizer = AutoTokenizer.from_pretrained('pretrained')
model = AutoModelForSequenceClassification.from_pretrained('checkpoints/best')

# 3. 创建预测器
predictor = Predictor(model, tokenizer, device)

# 4. 预测
print(predictor.predict('好奇心钻装纸尿裤L40片9-14kg'))
# 输出: '母婴'

print(predictor.predict([
    '瓦伦丁小麦西柚啤酒500ml*12听整箱装',
    '三鲜狮子头200g/2只加热即食',
    '齐心Comix40ml红色快干清洁印油'
]))
# 输出: ['酒饮冲调', '餐饮', '办公']
```

### API 调用

```python
import requests

resp = requests.post(
    'http://localhost:8000/predict',
    json={'title': '瓦伦丁小麦西柚啤酒500ml*12听整箱装'}
)
print(resp.json())
# {'商品标题': '...', '品类': '酒饮冲调'}
```

---

## ❓ 常见问题

### Q1: 训练时报 `FileNotFoundError: pretrained/config.json`

**A**: `pretrained/` 目录下缺少预训练模型文件，请参考 [准备预训练模型](#4-准备预训练模型) 章节。

### Q2: 训练时 MPS 不可用，使用 CPU 太慢

**A**: 请确认：
1. 系统为 macOS 12.3+ 且硬件为 Apple Silicon
2. PyTorch 版本 ≥ 2.0
3. 运行 `python -c "import torch; print(torch.backends.mps.is_available())"` 应返回 `True`

### Q3: Web 服务启动后访问首页空白

**A**: 检查 `src/web/static/index.html` 是否存在。当前 `static_dir` 在启动时会自动创建，但 HTML 文件需手动放置。

### Q4: 训练 loss 一直不下降

**A**: 可能原因：
- 学习率过低（默认 1e-5），尝试 2e-5 或 5e-5
- 数据量过少（当前限制为 1000 条），移除 `.select(range(1000))`
- 数据标签错误，检查 `labels.txt` 是否与数据集一致

### Q5: 如何在 NVIDIA GPU 上训练？

**A**: 修改 `src/runner/train.py` 与 `src/runner/predict.py` 中的设备定义：

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

---

## 🤝 贡献指南

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/your-feature`
3. 提交更改：`git commit -m 'feat: add your feature'`
4. 推送分支：`git push origin feature/your-feature`
5. 提交 Pull Request

### 代码规范

- 遵循 PEP 8 规范
- 添加必要的类型注解
- 关键函数需补充 docstring
- 提交前运行 `python -m py_compile` 检查语法

---

## 📝 更新日志

### v1.0.0 (2026-07)

- ✅ 完成基础训练流程
- ✅ 实现 BERT 微调与早停机制
- ✅ 提供 FastAPI Web 服务
- ✅ 内置前端可视化界面
- ✅ 支持 30 个商品品类分类

---

## 📄 许可证

本项目仅用于学习与教学目的。预训练模型 BERT-base-Chinese 遵循 [Apache 2.0](https://huggingface.co/google-bert/bert-base-chinese) 协议。

---

## 🙏 致谢

- [HuggingFace Transformers](https://huggingface.co/transformers) — 提供预训练模型与工具链
- [PyTorch](https://pytorch.org/) — 深度学习框架
- [FastAPI](https://fastapi.tiangolo.com/) — 现代 Web 框架
- [尚硅谷](https://www.atguigu.com/) — 教学指导

---

## 📬 联系方式

如有问题或建议，欢迎提 Issue 或 PR。

---

<div align="center">

**⭐ 如果这个项目对您有帮助，欢迎 Star！**

</div>
