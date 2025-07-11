import os  # 导入操作系统相关模块
import time  # 导入时间模块
import pprint  # 导入美化打印模块
import argparse  # 导入命令行参数解析模块
import torch  # 导入PyTorch主库
import numpy as np  # 导入NumPy库
import pickle  # 导入序列化模块
import utils  # 导入自定义工具模块
import csv  # 导入CSV文件操作模块

from model.hidden import Hidden  # 导入Hidden模型类
from noise_layers.noiser import Noiser  # 导入噪声层
from average_meter import AverageMeter  # 导入平均值计算器


def write_validation_loss(file_name, losses_accu, experiment_name, epoch, write_header=False):  # 写入验证损失到CSV
    with open(file_name, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if write_header:  # 如果需要写表头
            row_to_write = ['experiment_name', 'epoch'] + [loss_name.strip() for loss_name in losses_accu.keys()]
            writer.writerow(row_to_write)
        row_to_write = [experiment_name, epoch] + ['{:.4f}'.format(loss_avg.avg) for loss_avg in losses_accu.values()]
        writer.writerow(row_to_write)


def main():  # 主函数
    # device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    device = torch.device('cpu')  # 只用CPU进行验证

    parser = argparse.ArgumentParser(description='Training of HiDDeN nets')  # 创建命令行参数解析器
    # parser.add_argument('--size', '-s', default=128, type=int, help='The size of the images (images are square so this is height and width).')
    parser.add_argument('--data-dir', '-d', required=True, type=str, help='The directory where the data is stored.')  # 数据目录参数
    parser.add_argument('--runs_root', '-r', default=os.path.join('.', 'experiments'), type=str,
                        help='The root folder where data about experiments are stored.')  # 实验根目录参数
    parser.add_argument('--batch-size', '-b', default=1, type=int, help='Validation batch size.')  # 验证批量大小

    args = parser.parse_args()  # 解析命令行参数
    print_each = 25  # 每25步打印一次日志

    completed_runs = [o for o in os.listdir(args.runs_root)
                      if os.path.isdir(os.path.join(args.runs_root, o)) and o != 'no-noise-defaults']  # 获取所有实验文件夹

    print(completed_runs)  # 打印所有实验名

    write_csv_header = True  # 首次写入CSV表头
    for run_name in completed_runs:  # 遍历每个实验
        current_run = os.path.join(args.runs_root, run_name)  # 当前实验文件夹路径
        print(f'Run folder: {current_run}')  # 打印当前实验路径
        options_file = os.path.join(current_run, 'options-and-config.pickle')  # 配置文件路径
        train_options, hidden_config, noise_config = utils.load_options(options_file)  # 加载配置
        train_options.train_folder = os.path.join(args.data_dir, 'val')  # 设置验证集路径
        train_options.validation_folder = os.path.join(args.data_dir, 'val')  # 设置验证集路径
        train_options.batch_size = args.batch_size  # 设置批量大小
        checkpoint, chpt_file_name = utils.load_last_checkpoint(os.path.join(current_run, 'checkpoints'))  # 加载最新检查点
        print(f'Loaded checkpoint from file {chpt_file_name}')  # 打印加载的检查点文件名

        noiser = Noiser(noise_config)  # 创建噪声层对象
        model = Hidden(hidden_config, device, noiser, tb_logger=None)  # 创建模型对象
        utils.model_from_checkpoint(model, checkpoint)  # 加载权重到模型

        print('Model loaded successfully. Starting validation run...')  # 打印模型加载成功
        _, val_data = utils.get_data_loaders(hidden_config, train_options)  # 获取验证数据加载器
        file_count = len(val_data.dataset)  # 验证集图片总数
        if file_count % train_options.batch_size == 0:
            steps_in_epoch = file_count // train_options.batch_size  # 每轮step数
        else:
            steps_in_epoch = file_count // train_options.batch_size + 1  # 不能整除时多加一步

        losses_accu = {}  # 损失累计器
        step = 0  # 步数计数
        for image, _ in val_data:  # 遍历验证集
            step += 1  # 步数加一
            image = image.to(device)  # 图片送到设备
            message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)  # 随机生成水印消息
            losses, (encoded_images, noised_images, decoded_messages) = model.validate_on_batch([image, message],
                                                                                                set_eval_mode=True)  # 验证单个batch
            if not losses_accu:  # dict is empty, initialize
                for name in losses:
                    losses_accu[name] = AverageMeter()  # 初始化损失累计器
            for name, loss in losses.items():
                losses_accu[name].update(loss)  # 累计损失
            if step % print_each == 0 or step == steps_in_epoch:  # 每25步或最后一步打印日志
                print(f'Step {step}/{steps_in_epoch}')
                utils.print_progress(losses_accu)
                print('-' * 40)

        # utils.print_progress(losses_accu)
        write_validation_loss(os.path.join(args.runs_root, 'validation_run.csv'), losses_accu, run_name,
                              checkpoint['epoch'],
                              write_header=write_csv_header)  # 写入本次实验的验证损失到CSV
        write_csv_header = False  # 只写一次表头

    # train(model, device, hidden_config, train_options, this_run_folder, tb_logger)


if __name__ == '__main__':  # 主程序入口
    main()  # 调用主函数

# =====================
# 代码整体作用说明：
# 本脚本用于批量验证多个训练好的HiDDeN模型在验证集上的性能。
# 主要流程：遍历所有实验文件夹，加载每个实验的模型和权重，
# 用验证集评估模型，统计损失并保存到CSV文件，便于后续分析。