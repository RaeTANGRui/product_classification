'''
    获取数据集和数据加载器
'''

from datasets import load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding
from torch.utils.data import DataLoader

from common.config import *

# 获取数据集
def get_dataset(type='train'):
    data_path = PROCESSED_DATA_DIR / type
    dataset = load_from_disk(data_path)
    return dataset

def get_loader(tokenizer, type='train'):
    # 加载数据集
    dataset = get_dataset(type)

    # 定义“数据对齐器"
    # 训练时是一个批次一个批次喂给模型的，而同一批次内的每条数据长度可能不同
    # 模型要求同一批次的所有序列长度必须一致，所以需要 padding（填充）
    collate_fn = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors='pt' # 返回 PyTorch 的 torch.Tensor 格式
    )

    # 创建DataLoader
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    return dataloader

if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH)

    dataloader = get_loader(tokenizer, type='test')

    for batch in dataloader:
        for k, v in batch.items():
            print(k, v)
        break