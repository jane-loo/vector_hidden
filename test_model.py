import torch  # 导入PyTorch主库
import torch.nn  # 导入PyTorch神经网络模块
import argparse  # 导入命令行参数解析模块
import os  # 导入操作系统相关模块
import numpy as np  # 导入NumPy库
from options import HiDDenConfiguration  # 导入模型配置类
from options import VectorHiDDenConfiguration  # 导入向量模型配置类

import utils  # 导入自定义工具模块
from model.hidden import *  # 导入Hidden模型相关内容
from model.vector_hidden import VectorHidden  # 导入向量Hidden模型相关内容
from noise_layers.noiser import Noiser  # 导入噪声层
from noise_layers.vector_noiser import VectorNoiser  # 导入向量噪声层
from PIL import Image  # 导入PIL用于图片处理
import torchvision.transforms.functional as TF  # 导入torchvision的图片变换工具


def randomCrop(img, height, width):  # 定义随机裁剪函数
    assert img.shape[0] >= height  # 检查图片高度是否足够
    assert img.shape[1] >= width  # 检查图片宽度是否足够
    x = np.random.randint(0, img.shape[1] - width)  # 随机选择裁剪起始x坐标
    y = np.random.randint(0, img.shape[0] - height)  # 随机选择裁剪起始y坐标
    img = img[y:y+height, x:x+width]  # 裁剪图片
    return img  # 返回裁剪后的图片


def main():  # 主函数
    if torch.cuda.is_available():  # 检查是否有GPU
        device = torch.device('cuda')  # 用GPU
    else:
        device = torch.device('cpu')  # 否则用CPU

    parser = argparse.ArgumentParser(description='Test trained models')  # 创建命令行参数解析器
    parser.add_argument('--options-file', '-o', default='options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')  # 配置文件参数
    parser.add_argument('--checkpoint-file', '-c', required=True, type=str, help='Model checkpoint file')  # 检查点参数
    parser.add_argument('--batch-size', '-b', default=12, type=int, help='The batch size.')  # 批量大小参数
    parser.add_argument('--source-image', '-s', required=True, type=str,
                        help='The image to watermark')  # 待嵌入水印的图片路径
    parser.add_argument('--vector', action='store_true', help='Use vector model for testing')  # 是否使用向量模型
    args = parser.parse_args()  # 解析命令行参数

    if args.vector:
        main_vector(args, device)
        return

    train_options, hidden_config, noise_config = utils.load_options(args.options_file)  # 加载配置
    noiser = Noiser(noise_config)  # 创建噪声层对象

    checkpoint = torch.load(args.checkpoint_file)  # 加载模型权重
    hidden_net = Hidden(hidden_config, device, noiser, None)  # 创建模型对象
    utils.model_from_checkpoint(hidden_net, checkpoint)  # 加载权重到模型

    image_pil = Image.open(args.source_image)  # 打开原始图片
    image = randomCrop(np.array(image_pil), hidden_config.H, hidden_config.W)  # 随机裁剪图片到模型输入大小
    image_tensor = TF.to_tensor(image).to(device)  # 转为张量并送到设备
    image_tensor = image_tensor * 2 - 1  # 将像素值从[0,1]变换到[-1,1]
    image_tensor.unsqueeze_(0)  # 增加batch维度

    # for t in range(args.times):
    message = torch.Tensor(np.random.choice([0, 1], (image_tensor.shape[0],
                                                    hidden_config.message_length))).to(device)  # 随机生成水印消息
    losses, (encoded_images, noised_images, decoded_messages) = hidden_net.validate_on_batch([image_tensor, message])  # 执行一次水印嵌入和提取
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)  # 解码结果四舍五入到0/1
    message_detached = message.detach().cpu().numpy()  # 原始消息转为numpy
    print('original: {}'.format(message_detached))  # 打印原始消息
    print('decoded : {}'.format(decoded_rounded))  # 打印解码消息
    print('error : {:.3f}'.format(np.mean(np.abs(decoded_rounded - message_detached))))  # 打印比特错误率
    utils.save_images(image_tensor.cpu(), encoded_images.cpu(), 'test', '.', resize_to=(256, 256))  # 保存原图和嵌入水印后的图片


def main_vector(args, device):
    """
    向量模型测试主函数
    """
    train_options, hidden_config, noise_config = utils.load_options(args.options_file)  # 加载配置
    # 这里假设noise_config是高斯噪声参数（如sigma），你可以根据实际情况调整
    noiser = VectorNoiser(sigma=0.1)  # 只用高斯噪声
    checkpoint = torch.load(args.checkpoint_file)
    hidden_net = VectorHidden(hidden_config, device, noiser, None)
    utils.model_from_checkpoint(hidden_net, checkpoint)

    # 随机生成一个向量作为输入
    batch_size = args.batch_size
    input_length = hidden_config.input_length
    vector = torch.randn(batch_size, input_length).to(device)
    message = torch.Tensor(np.random.choice([0, 1], (batch_size, hidden_config.message_length))).to(device)
    losses, (encoded_vectors, noised_vectors, decoded_messages) = hidden_net.validate_on_batch([vector, message])
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    message_detached = message.detach().cpu().numpy()
    print('original: {}'.format(message_detached))
    print('decoded : {}'.format(decoded_rounded))
    print('error : {:.3f}'.format(np.mean(np.abs(decoded_rounded - message_detached))))
    # 你可以根据需要保存向量等信息

if __name__ == '__main__':  # 主程序入口
    main()  # 调用主函数

# python test_permuted.py --options-file "runs/difussion_deepSets 2025.07.21--11-09-29/options-and-config.pickle" --checkpoint-file "runs/difussion_deepSets 2025.07.21--11-09-29/checkpoints/difussion_deepSets--epoch-400.pyt" --test-dir data_vector/test --device cpu

# =====================
# 代码整体作用说明：
# 本脚本用于测试训练好的HiDDeN模型或向量模型在单张图片或向量上的水印嵌入与提取效果。
# 主要流程：加载模型和权重，读取并裁剪图片或生成向量，随机生成水印消息，
# 将消息嵌入后再解码，输出原始消息、解码消息和比特错误率，并可保存结果。
