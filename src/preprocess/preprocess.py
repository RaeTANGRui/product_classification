'''
    数据预处理脚本
'''

# import sys
# print(sys.path)

from transformers import AutoTokenizer
from datasets import load_dataset, ClassLabel, Features, Value

from common.config import *

def preprocess():
    print("开始数据预处理...")

    # 1. 加载数据 把文件转换成 DatasetDict 格式
    dataset_dict = load_dataset(
        'csv', # 加载格式：以 CSV 方式解析
        delimiter='\t', # 分隔符：TSV 文件，用 tab 分隔
        data_files={ # 数据文件路径：分别指定 train/valid/test
            'train': str(RAW_DATA_DIR/RAW_TRAIN_DATA),
            'valid': str(RAW_DATA_DIR/RAW_VALID_DATA),
            'test': str(RAW_DATA_DIR/RAW_TEST_DATA),
        },
        # 定义字段类型：label 是字符串，text_a 是字符串文本
        features=Features( {'label': Value('string'), 'text_a': Value('string')} )
    )

    # 2. 数据过滤
    dataset_dict = dataset_dict.filter(lambda x: x['text_a'] is not None)
    # print(dataset_dict)

    # 3. 标签处理 ：将字符串标签转换为整数标签
    labels_list = sorted( set(dataset_dict['train']['label']) ) # 取出训练集中所有的 label，去重并排序，得到分类标签列表
    # 如['家居', '家电', '健康', '服饰内衣', '玩具', '鞋靴箱包', '家居'  ...]
    # ClassLabel ：文本标签 → 整数 ID，names 参数必须接收一个 list
    dataset_dict = dataset_dict.cast_column('label', ClassLabel(names=labels_list))

    # 保存分类标签列表到文件
    with open( MODELS_DIR/LABELS_FILE, 'w', encoding='utf-8' ) as f:
        f.write('\n'.join(labels_list))

    # 4. 分词处理，得到模型输入
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH)
    def encode(batch):
        #  text_a 列的文本进行分词编码，返回一个字典
        '''
        {
    'input_ids':      [[101, 3255, 722, ...], [101, 5612, ...], ...],  # token ID
    'token_type_ids': [[0, 0, 0, ...],       [0, 0, ...], ...],       # 句子编号
    'attention_mask': [[1, 1, 1, ...],       [1, 1, ...], ...],       # 注意力掩码
    'labels':         [2, 5, 0, ...],   # ← 新增，整数标签
}
        '''
        inputs = tokenizer(batch['text_a'], truncation=True)
        inputs['labels'] = batch['label']  # 新增，整数标签
        return inputs

    # for batch in dataset_dict:
    #     result = encode(batch)   # 对每批数据执行编码
    # batched=True	批量传入，如 batch = {'text_a': ['樱之歌...', '北欧欧慕...'], 'label': [2, 5]}
    dataset_dict = dataset_dict.map(encode, batched=True, remove_columns=['text_a', 'label'])

    # 5. 保存数据集
    dataset_dict.save_to_disk(PROCESSED_DATA_DIR)

    print("数据预处理结束！")

if __name__ == '__main__':
    preprocess()