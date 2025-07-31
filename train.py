import os  # 导入操作系统相关模块
import time  # 导入时间模块，用于计时
import torch  # 导入PyTorch深度学习框架
import numpy as np  # 导入NumPy库
import utils  # 导入自定义工具模块
import logging  # 导入日志模块
from collections import defaultdict  # 导入字典工具，用于存储损失

from options import *  # 导入所有options.py中的内容
from model.hidden import Hidden  # 导入Hidden模型类
from model.vector_hidden import VectorHidden  # 导入向量Hidden模型类
from average_meter import AverageMeter  # 导入平均值计算器


def train(model: Hidden,
          device: torch.device,
          hidden_config: HiDDenConfiguration,
          train_options: TrainingOptions,
          this_run_folder: str,
          tb_logger):
    """
    训练 HiDDeN 模型的主函数
    :param model: 模型对象
    :param device: 设备对象（GPU或CPU）
    :param hidden_config: 网络结构配置
    :param train_options: 训练参数配置
    :param this_run_folder: 当前实验的输出文件夹
    :param tb_logger: TensorBoardLogger对象，若为None则不记录Tensorboard日志
    :return:
    """

    train_data, val_data = utils.get_data_loaders(hidden_config, train_options)  # 获取训练和验证数据加载器
    file_count = len(train_data.dataset)  # 训练集图片总数
    if file_count % train_options.batch_size == 0:
        steps_in_epoch = file_count // train_options.batch_size  # 每个epoch的step数
    else:
        steps_in_epoch = file_count // train_options.batch_size + 1  # 不能整除时多加一步

    print_each = 10  # 每10步打印一次日志
    images_to_save = 8  # 每轮保存8张图片
    saved_images_size = (512, 512)  # 保存图片的尺寸

    for epoch in range(train_options.start_epoch, train_options.number_of_epochs + 1):  # 遍历每个epoch
        logging.info('\nStarting epoch {}/{}'.format(epoch, train_options.number_of_epochs))  # 日志记录epoch开始
        logging.info('Batch size = {}\nSteps in epoch = {}'.format(train_options.batch_size, steps_in_epoch))  # 日志记录batch size和step数
        training_losses = defaultdict(AverageMeter)  # 用于累计每种损失的平均值
        epoch_start = time.time()  # 记录epoch开始时间
        step = 1  # 初始化step计数
        for image, _ in train_data:  # 遍历训练集的每个batch
            image = image.to(device)  # 将图片送到GPU或CPU
            message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)  # 随机生成水印消息
            losses, _ = model.train_on_batch([image, message])  # 单个batch训练，返回损失

            for name, loss in losses.items():  # 累计每种损失
                training_losses[name].update(loss)
            if step % print_each == 0 or step == steps_in_epoch:  # 每10步或最后一步打印日志
                logging.info(
                    'Epoch: {}/{} Step: {}/{}'.format(epoch, train_options.number_of_epochs, step, steps_in_epoch))  # 日志记录当前进度
                utils.log_progress(training_losses)  # 日志记录当前损失
                logging.info('-' * 40)  # 分隔线
            step += 1  # 步数加一

        train_duration = time.time() - epoch_start  # 计算本轮训练耗时
        logging.info('Epoch {} training duration {:.2f} sec'.format(epoch, train_duration))  # 日志记录训练耗时
        logging.info('-' * 40)  # 分隔线
        utils.write_losses(os.path.join(this_run_folder, 'train.csv'), training_losses, epoch, train_duration)  # 保存训练损失到csv
        if tb_logger is not None:  # 如果启用Tensorboard
            tb_logger.save_losses(training_losses, epoch)  # 保存损失到Tensorboard
            tb_logger.save_grads(epoch)  # 保存梯度到Tensorboard
            tb_logger.save_tensors(epoch)  # 保存张量到Tensorboard

        first_iteration = True  # 标记是否是第一个batch
        validation_losses = defaultdict(AverageMeter)  # 验证集损失累计器
        logging.info('Running validation for epoch {}/{}'.format(epoch, train_options.number_of_epochs))  # 日志记录验证开始
        for image, _ in val_data:  # 遍历验证集
            image = image.to(device)  # 图片送到设备
            message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)  # 随机生成水印消息
            losses, (encoded_images, noised_images, decoded_messages) = model.validate_on_batch([image, message])  # 验证单个batch，返回损失和中间结果
            for name, loss in losses.items():  # 累计每种损失
                validation_losses[name].update(loss)
            if first_iteration:  # 只在第一个batch保存图片
                if hidden_config.enable_fp16:
                    image = image.float()
                    encoded_images = encoded_images.float()
                utils.save_images(image.cpu()[:images_to_save, :, :, :],
                                  encoded_images[:images_to_save, :, :, :].cpu(),
                                  epoch,
                                  os.path.join(this_run_folder, 'images'), resize_to=saved_images_size)  # 保存原图和编码图
                first_iteration = False  # 只保存一次

        utils.log_progress(validation_losses)  # 日志记录验证损失
        logging.info('-' * 40)  # 分隔线
        utils.save_checkpoint(model, train_options.experiment_name, epoch, os.path.join(this_run_folder, 'checkpoints'))  # 保存模型检查点
        utils.write_losses(os.path.join(this_run_folder, 'validation.csv'), validation_losses, epoch,
                           time.time() - epoch_start)  # 保存验证损失到csv


def train_vector(model: VectorHidden,
                 device: torch.device,
                 hidden_config: VectorHiDDenConfiguration,
                 train_options: TrainingOptions,
                 this_run_folder: str,
                 tb_logger):
    """
    训练向量版HiDDeN模型的主函数
    :param model: 向量模型对象
    :param device: 设备对象（GPU或CPU）
    :param hidden_config: 向量网络结构配置
    :param train_options: 训练参数配置
    :param this_run_folder: 当前实验的输出文件夹
    :param tb_logger: TensorBoardLogger对象，若为None则不记录Tensorboard日志
    :return:
    """
    train_data, val_data = utils.get_vector_data_loaders(hidden_config, train_options)  # 获取训练和验证数据加载器
    file_count = len(train_data.dataset)  # 训练集样本总数
    if file_count % train_options.batch_size == 0:
        steps_in_epoch = file_count // train_options.batch_size
    else:
        steps_in_epoch = file_count // train_options.batch_size + 1

    print_each = 10
    for epoch in range(train_options.start_epoch, train_options.number_of_epochs + 1):
        logging.info('\nStarting epoch {}/{}'.format(epoch, train_options.number_of_epochs))
        logging.info('Batch size = {}\nSteps in epoch = {}'.format(train_options.batch_size, steps_in_epoch))
        training_losses = defaultdict(AverageMeter)
        epoch_start = time.time()
        step = 1
        for vector, _ in train_data:
            vector = vector.to(device)
            message = torch.Tensor(np.random.choice([0, 1], (vector.shape[0], hidden_config.message_length))).to(device)
            losses, _ = model.train_on_batch([vector, message])
            for name, loss in losses.items():
                training_losses[name].update(loss)
            if step % print_each == 0 or step == steps_in_epoch:
                logging.info('Epoch: {}/{} Step: {}/{}'.format(epoch, train_options.number_of_epochs, step, steps_in_epoch))
                utils.log_progress(training_losses)
                logging.info('-' * 40)
            step += 1
        train_duration = time.time() - epoch_start
        logging.info('Epoch {} training duration {:.2f} sec'.format(epoch, train_duration))
        logging.info('-' * 40)
        utils.write_losses(os.path.join(this_run_folder, 'train.csv'), training_losses, epoch, train_duration)
        if tb_logger is not None:
            tb_logger.save_losses(training_losses, epoch)
            tb_logger.save_grads(epoch)
            tb_logger.save_tensors(epoch)

        validation_losses = defaultdict(AverageMeter)
        logging.info('Running validation for epoch {}/{}'.format(epoch, train_options.number_of_epochs))
        import pickle
        test_save_dir = os.path.join('data_vector', 'test')
        if not os.path.exists(test_save_dir):
            os.makedirs(test_save_dir)
        batch_idx = 0
        for vector, _ in val_data:
            vector = vector.to(device)
            message = torch.Tensor(np.random.choice([0, 1], (vector.shape[0], hidden_config.message_length))).to(device)
            losses, (encoded_vectors, noised_vectors, decoded_messages) = model.validate_on_batch([vector, message])
            # 保存encoded_vectors和message，并做随机维度打乱
            encoded_vectors_cpu = encoded_vectors.cpu()
            message_cpu = message.cpu()
            # 对每个向量做随机permutation
            permuted_vectors = []
            permutations = []
            for vec in encoded_vectors_cpu:
                perm = torch.randperm(vec.shape[0])
                permutations.append(perm)
                permuted_vectors.append(vec[perm])
            permuted_vectors = torch.stack(permuted_vectors)
            permutations = torch.stack(permutations)
            save_dict = {
                'encoded_vectors': encoded_vectors_cpu,
                'messages': message_cpu,
                'permuted_vectors': permuted_vectors,
                'permutations': permutations
            }
            with open(os.path.join(test_save_dir, f'batch_{batch_idx}.pkl'), 'wb') as f:
                pickle.dump(save_dict, f)
            batch_idx += 1
            for name, loss in losses.items():
                validation_losses[name].update(loss)
        utils.log_progress(validation_losses)
        logging.info('-' * 40)
        utils.save_checkpoint(model, train_options.experiment_name, epoch, os.path.join(this_run_folder, 'checkpoints'))
        utils.write_losses(os.path.join(this_run_folder, 'validation.csv'), validation_losses, epoch, time.time() - epoch_start)
