import sys
from sys import argv


def print_usage():
    """打印使用帮助"""
    print("""
用法: python main.py <command>

可用命令:
  preprocess   数据预处理（TSV → HuggingFace Dataset）
  train        模型训练
  evaluate     模型评估（在测试集上计算 accuracy / f1）
  predict      命令行预测（运行内置示例）
  web          启动 FastAPI Web 服务
  help         显示此帮助信息
""")


if __name__ == '__main__':
    # 参数校验：未传命令或传入 help/-h/--help 时打印帮助
    if len(argv) < 2 or argv[1] in ('-h', '--help', 'help'):
        print_usage()
        sys.exit(0)

    script = argv[1]
    print(argv)

    match script:
        case 'preprocess':
            from preprocess.preprocess import preprocess
            preprocess()
        case 'train':
            from runner.train import train
            train()
        case 'evaluate':
            from runner.evaluate import evaluate
            evaluate()
        case 'predict':
            from runner.predict import predict
            predict()
        case 'web':
            from web.web_app import run_web_server
            run_web_server()
        case _:
            print(f"未知命令: {script}")
            print_usage()
            sys.exit(1)
