import torch.nn as nn  # 导入PyTorch神经网络模块
from options import HiDDenConfiguration  # 导入模型配置类
from model.conv_bn_relu import ConvBNRelu  # 导入卷积+BN+ReLU基础模块


class Decoder(nn.Module):  # 定义解码器类，继承自nn.Module
    """
    Decoder module. Receives a watermarked image and extracts the watermark.
    The input image may have various kinds of noise applied to it,
    such as Crop, JpegCompression, and so on. See Noise layers for more.
    解码器模块：接收带水印的图片，提取出水印信息。
    输入图片可能经过多种噪声扰动。
    """
    def __init__(self, config: HiDDenConfiguration):  # 初始化，传入模型配置

        super(Decoder, self).__init__()  # 调用父类初始化
        self.channels = config.decoder_channels  # 解码器每层通道数

        layers = [ConvBNRelu(3, self.channels)]  # 第一层：3通道到指定通道数
        for _ in range(config.decoder_blocks - 1):  # 堆叠多层ConvBNRelu
            layers.append(ConvBNRelu(self.channels, self.channels))

        # layers.append(block_builder(self.channels, config.message_length))
        layers.append(ConvBNRelu(self.channels, config.message_length))  # 最后一层输出为消息长度通道

        layers.append(nn.AdaptiveAvgPool2d(output_size=(1, 1)))  # 自适应池化到1x1
        self.layers = nn.Sequential(*layers)  # 顺序堆叠所有层

        self.linear = nn.Linear(config.message_length, config.message_length)  # 全连接层，输出消息长度

    def forward(self, image_with_wm):  # 前向传播，输入为带水印图片
        x = self.layers(image_with_wm)  # 经过卷积、池化等层
        # the output is of shape b x c x 1 x 1, and we want to squeeze out the last two dummy dimensions and make
        # the tensor of shape b x c. If we just call squeeze_() it will also squeeze the batch dimension when b=1.
        x.squeeze_(3).squeeze_(2)  # 去掉多余的1x1空间维度，变成b x c
        x = self.linear(x)  # 通过全连接层
        return x  # 输出水印向量

# =====================
# 代码整体作用说明：
# 本文件定义了HiDDeN网络的解码器Decoder模块，
# 该模块接收带水印的图片（可能经过噪声扰动），
# 通过多层卷积、池化和全连接层，最终输出提取出的水印消息向量。
