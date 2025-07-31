import os  # 导入操作系统相关的模块
import pprint  # 导入美化打印数据结构的模块
import argparse  # 导入命令行参数解析模块
import torch  # 导入PyTorch深度学习框架
import pickle  # 导入序列化与反序列化模块
import utils  # 导入自定义的工具模块
import logging  # 导入日志记录模块
import sys  # 导入系统相关的模块

from options import *  # 导入options.py中的所有内容
from model.hidden import Hidden  # 从model.hidden模块导入Hidden类
from model.vector_hidden import VectorHidden  # 导入向量Hidden类
from noise_layers.noiser import Noiser  # 从noise_layers.noiser模块导入Noiser类
from noise_layers.vector_noiser import VectorNoiser  # 导入向量噪声层
from noise_argparser import NoiseArgParser  # 导入自定义的噪声参数解析器

from train import train, train_vector  # 从train.py导入train函数


def main():  # 主函数入口
    # device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')  # 判断是否有GPU可用，否则使用CPU
    device = torch.device('cpu') 
    print('当前设备:', device)

    parent_parser = argparse.ArgumentParser(description='Training of HiDDeN nets')  # 创建主参数解析器
    subparsers = parent_parser.add_subparsers(dest='command', help='Sub-parser for commands')  # 添加子命令解析器
    new_run_parser = subparsers.add_parser('new', help='starts a new run')  # 添加"new"子命令用于新实验
    new_run_parser.add_argument('--data-dir', '-d', required=True, type=str,
                                help='The directory where the data is stored.')  # 数据目录参数
    new_run_parser.add_argument('--batch-size', '-b', required=True, type=int, help='The batch size.')  # 批量大小参数
    new_run_parser.add_argument('--epochs', '-e', default=300, type=int, help='Number of epochs to run the simulation.')  # 训练轮数参数
    new_run_parser.add_argument('--name', required=True, type=str, help='The name of the experiment.')  # 实验名称参数

    new_run_parser.add_argument('--size', '-s', default=128, type=int,
                                help='The size of the images (images are square so this is height and width).')  # 图片尺寸参数
    new_run_parser.add_argument('--message', '-m', default=30, type=int, help='The length in bits of the watermark.')  # 水印长度参数
    new_run_parser.add_argument('--continue-from-folder', '-c', default='', type=str,
                                help='The folder from where to continue a previous run. Leave blank if you are starting a new experiment.')  # 继续训练的文件夹参数
    new_run_parser.add_argument('--tensorboard', action='store_true',
                                help='Use to switch on Tensorboard logging.')  # 是否启用Tensorboard日志
    new_run_parser.add_argument('--enable-fp16', dest='enable_fp16', action='store_true',
                                help='Enable mixed-precision training.')  # 是否启用混合精度训练
    new_run_parser.add_argument('--noise', nargs='*', action=NoiseArgParser,
                                help="Noise layers configuration. Use quotes when specifying configuration, e.g. 'cropout((0.55, 0.6), (0.55, 0.6))'")  # 噪声层配置参数
    new_run_parser.add_argument('--vector', action='store_true', help='Use vector model for training.')  # 是否使用向量模型

    new_run_parser.set_defaults(tensorboard=False)  # 设置tensorboard默认值为False
    new_run_parser.set_defaults(enable_fp16=False)  # 设置enable_fp16默认值为False

    continue_parser = subparsers.add_parser('continue', help='Continue a previous run')  # 添加"continue"子命令用于继续实验
    continue_parser.add_argument('--folder', '-f', required=True, type=str,
                                 help='Continue from the last checkpoint in this folder.')  # 继续训练的文件夹参数
    continue_parser.add_argument('--data-dir', '-d', required=False, type=str,
                                 help='The directory where the data is stored. Specify a value only if you want to override the previous value.')  # 可选数据目录参数
    continue_parser.add_argument('--epochs', '-e', required=False, type=int,
                                help='Number of epochs to run the simulation. Specify a value only if you want to override the previous value.')  # 可选训练轮数参数

    args = parent_parser.parse_args()  # 解析命令行参数
    checkpoint = None  # 初始化检查点变量
    loaded_checkpoint_file_name = None  # 初始化已加载检查点文件名变量

    if args.command == 'continue':  # 如果是继续训练
        this_run_folder = args.folder  # 获取实验文件夹
        options_file = os.path.join(this_run_folder, 'options-and-config.pickle')  # 配置文件路径
        train_options, hidden_config, noise_config = utils.load_options(options_file)  # 加载训练、模型、噪声配置
        checkpoint, loaded_checkpoint_file_name = utils.load_last_checkpoint(os.path.join(this_run_folder, 'checkpoints'))  # 加载最新检查点
        train_options.start_epoch = checkpoint['epoch'] + 1  # 设置起始轮数
        if args.data_dir is not None:  # 如果指定了新数据目录
            train_options.train_folder = os.path.join(args.data_dir, 'train')  # 更新训练集路径
            train_options.validation_folder = os.path.join(args.data_dir, 'val')  # 更新验证集路径
        if args.epochs is not None:  # 如果指定了新训练轮数
            if train_options.start_epoch < args.epochs:  # 检查起始轮数是否小于目标轮数
                train_options.number_of_epochs = args.epochs  # 更新训练轮数
            else:
                print(f'Command-line specifies of number of epochs = {args.epochs}, but folder={args.folder} '
                      f'already contains checkpoint for epoch = {train_options.start_epoch}.')  # 打印错误信息
                exit(1)  # 退出程序

    else:
        assert args.command == 'new'  # 确保是新实验
        start_epoch = 1  # 新实验起始轮数为1
        train_options = TrainingOptions(
            batch_size=args.batch_size,
            number_of_epochs=args.epochs,
            train_folder=os.path.join(args.data_dir, 'train'),
            validation_folder=os.path.join(args.data_dir, 'val'),
            runs_folder=os.path.join('.', 'runs'),
            start_epoch=start_epoch,
            experiment_name=args.name)  # 创建训练参数对象

        noise_config = args.noise if args.noise is not None else []  # 获取噪声配置
        if args.vector:
            # 构造向量模型配置
            hidden_config = VectorHiDDenConfiguration(
                input_length=args.size,
                message_length=args.message,
                vector_encoder_blocks=4,
                vector_encoder_features=64,
                vector_decoder_blocks=7,
                vector_decoder_features=64,
                use_discriminator=True,
                vector_discriminator_blocks=3,
                vector_discriminator_features=64,
                decoder_loss=1,
                encoder_loss=0.7,
                adversarial_loss=1e-3,
                enable_fp16=args.enable_fp16
            )
        else:
            hidden_config = HiDDenConfiguration(H=args.size, W=args.size,
                                                message_length=args.message,
                                                encoder_blocks=4, encoder_channels=64,
                                                decoder_blocks=7, decoder_channels=64,
                                                use_discriminator=True,
                                                use_vgg=False,
                                                discriminator_blocks=3, discriminator_channels=64,
                                                decoder_loss=1,
                                                encoder_loss=0.7,
                                                adversarial_loss=1e-3,
                                                enable_fp16=args.enable_fp16
                                                )  # 创建模型配置对象

        this_run_folder = utils.create_folder_for_run(train_options.runs_folder, args.name)  # 创建实验文件夹
        with open(os.path.join(this_run_folder, 'options-and-config.pickle'), 'wb+') as f:
            pickle.dump(train_options, f)  # 保存训练参数
            pickle.dump(noise_config, f)  # 保存噪声配置
            pickle.dump(hidden_config, f)  # 保存模型配置


    logging.basicConfig(level=logging.INFO,
                        format='%(message)s',
                        handlers=[
                            logging.FileHandler(os.path.join(this_run_folder, f'{train_options.experiment_name}.log')),
                            logging.StreamHandler(sys.stdout)
                        ])  # 配置日志记录，输出到文件和控制台
    if (args.command == 'new' and args.tensorboard) or \
            (args.command == 'continue' and os.path.isdir(os.path.join(this_run_folder, 'tb-logs'))):
        logging.info('Tensorboard is enabled. Creating logger.')  # 日志记录Tensorboard启用
        from tensorboard_logger import TensorBoardLogger  # 导入TensorBoardLogger
        tb_logger = TensorBoardLogger(os.path.join(this_run_folder, 'tb-logs'))  # 创建TensorBoard日志对象
    else:
        tb_logger = None  # 不启用TensorBoard

    if args.vector:
        noiser = VectorNoiser(sigma=0.1)  # 只用高斯噪声
        model = VectorHidden(hidden_config, device, noiser, tb_logger)
    else:
        noiser = Noiser(noise_config, device)  # 创建噪声层对象
        model = Hidden(hidden_config, device, noiser, tb_logger)  # 创建HiDDeN模型对象

    if args.command == 'continue':
        # if we are continuing, we have to load the model params
        assert checkpoint is not None  # 检查检查点是否存在
        logging.info(f'Loading checkpoint from file {loaded_checkpoint_file_name}')  # 日志记录加载检查点
        utils.model_from_checkpoint(model, checkpoint)  # 从检查点加载模型参数

    logging.info('HiDDeN model: {}\n'.format(model.to_stirng()))  # 日志记录模型结构
    logging.info('Model Configuration:\n')  # 日志记录模型配置
    logging.info(pprint.pformat(vars(hidden_config)))  # 美化打印模型配置
    logging.info('\nNoise configuration:\n')  # 日志记录噪声配置
    logging.info(pprint.pformat(str(noise_config)))  # 美化打印噪声配置
    logging.info('\nTraining train_options:\n')  # 日志记录训练参数
    logging.info(pprint.pformat(vars(train_options)))  # 美化打印训练参数

    if args.vector:
        train_vector(model, device, hidden_config, train_options, this_run_folder, tb_logger)  # 向量模型训练
    else:
        train(model, device, hidden_config, train_options, this_run_folder, tb_logger)  # 图片模型训练


if __name__ == '__main__':  # 如果是主程序入口
    main()  # 调用主函数

# vector
# python main.py new --vector --data-dir data_vector --batch-size 32 --epochs 10 --name my_vector_exp --size 384 --message 30

# image

# loss               0.6132
# encoder_mse        0.1476
# dec_mse            0.5092
# bitwise-error      0.4979
# adversarial_bce    0.6915
# discr_cover_bce    0.6794
# discr_encod_bce    0.7058
