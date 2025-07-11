import torch.nn as nn  # 导入PyTorch神经网络模块
from options import HiDDenConfiguration  # 导入模型配置类
from model.conv_bn_relu import ConvBNRelu  # 导入卷积+BN+ReLU基础模块

class Discriminator(nn.Module):  # 定义判别器类，继承自nn.Module
    """
    Discriminator network. Receives an image and has to figure out whether it has a watermark inserted into it, or not.
    判别器网络：判断输入图片是否嵌入了水印。
    """
    def __init__(self, config: HiDDenConfiguration):  # 初始化，传入模型配置
        super(Discriminator, self).__init__()  # 调用父类初始化

        layers = [ConvBNRelu(3, config.discriminator_channels)]  # 第一层：3通道到指定通道数
        for _ in range(config.discriminator_blocks-1):  # 堆叠多层ConvBNRelu
            layers.append(ConvBNRelu(config.discriminator_channels, config.discriminator_channels))

        layers.append(nn.AdaptiveAvgPool2d(output_size=(1, 1)))  # 自适应池化到1x1
        self.before_linear = nn.Sequential(*layers)  # 顺序堆叠所有卷积和池化层
        self.linear = nn.Linear(config.discriminator_channels, 1)  # 全连接层，输出1个值（二分类）

    def forward(self, image):  # 前向传播，输入为图片
        X = self.before_linear(image)  # 经过卷积、池化等层
        # the output is of shape b x c x 1 x 1, and we want to squeeze out the last two dummy dimensions and make
        # the tensor of shape b x c. If we just call squeeze_() it will also squeeze the batch dimension when b=1.
        X.squeeze_(3).squeeze_(2)  # 去掉多余的1x1空间维度，变成b x c
        X = self.linear(X)  # 通过全连接层，输出判别结果
        # X = torch.sigmoid(X)  # 可选：加sigmoid变成概率输出
        return X  # 返回判别结果

# =====================
# 代码整体作用说明：
# 本文件定义了HiDDeN网络的判别器Discriminator模块，
# 该模块接收一张图片，通过多层卷积、池化和全连接层，
# 输出一个值，判断该图片是否嵌入了水印（用于对抗训练）。