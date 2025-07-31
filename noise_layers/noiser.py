import numpy as np  # 导入numpy用于数值计算
import torch.nn as nn  # 导入PyTorch神经网络模块
from noise_layers.identity import Identity  # 导入恒等噪声层
from noise_layers.jpeg_compression import JpegCompression  # 导入JPEG压缩噪声层
from noise_layers.quantization import Quantization  # 导入量化噪声层


class Noiser(nn.Module):  # 定义Noiser类，继承自nn.Module
    """
    This module allows to combine different noise layers into a sequential noise module. The
    configuration and the sequence of the noise layers is controlled by the noise_config parameter.
    该模块允许将不同的噪声层组合成一个顺序噪声模块，
    具体的配置和顺序由noise_config参数控制。
    """
    def __init__(self, noise_layers: list, device):  # 初始化，传入噪声层列表和设备
        super(Noiser, self).__init__()  # 调用父类初始化
        self.noise_layers = [Identity()]  # 初始化噪声层列表，默认包含恒等层（无噪声）
        for layer in noise_layers:  # 遍历传入的噪声层
            if type(layer) is str:  # 如果是字符串，说明是占位符
                if layer == 'JpegPlaceholder':  # 如果是JPEG占位符
                    self.noise_layers.append(JpegCompression(device))  # 添加JPEG压缩噪声层
                elif layer == 'QuantizationPlaceholder':  # 如果是量化占位符
                    self.noise_layers.append(Quantization(device))  # 添加量化噪声层
                else:  # 如果不是已知的占位符
                    raise ValueError(f'Wrong layer placeholder string in Noiser.__init__().'\
                                     f' Expected "JpegPlaceholder" or "QuantizationPlaceholder" but got {layer} instead')  # 抛出异常，提示错误
            else:  # 如果不是字符串，直接认为是噪声层实例
                self.noise_layers.append(layer)  # 直接添加到噪声层列表
        # self.noise_layers = nn.Sequential(*noise_layers)  # （注释掉）可选：将噪声层顺序组合

    def forward(self, encoded_and_cover):  # 前向传播，输入为编码后和原图的组合
        random_noise_layer = np.random.choice(self.noise_layers, 1)[0]  # 随机选择一个噪声层
        return random_noise_layer(encoded_and_cover)  # 用选中的噪声层处理输入并返回

