'''
    配置文件
'''
from pathlib import Path

# 1. 目录路径
ROOT_DIR = Path(__file__).parent.parent.parent

DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

LOGS_DIR = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'checkpoints'

# 2. 文件名
RAW_TRAIN_DATA = 'train.txt'
RAW_TEST_DATA = 'test.txt'
RAW_VALID_DATA = 'valid.txt'

# MODEL_NAME_OR_PATH = 'google-bert/bert-base-chinese'
# 使用相对路径，基于 ROOT_DIR 推导，便于跨环境部署
MODEL_NAME_OR_PATH = str(ROOT_DIR / 'pretrained')

LABELS_FILE = 'labels.txt'

# 3. 训练超参数
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-5

SAVE_STEPS = 100