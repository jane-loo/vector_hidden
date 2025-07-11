import torch  # 导入PyTorch主库
import torch.nn as nn  # 导入PyTorch神经网络模块
from options import HiDDenConfiguration  # 导入模型配置类
from model.conv_bn_relu import ConvBNRelu  # 导入卷积+BN+ReLU基础模块


class Encoder(nn.Module):  # 定义编码器类，继承自nn.Module
    """
    Inserts a watermark into an image.
    编码器模块：将水印嵌入到图片中。
    """
    def __init__(self, config: HiDDenConfiguration):  # 初始化，传入模型配置
        super(Encoder, self).__init__()  # 调用父类初始化
        self.H = config.H  # 图片高度
        self.W = config.W  # 图片宽度
        self.conv_channels = config.encoder_channels  # 编码器每层通道数
        self.num_blocks = config.encoder_blocks  # 编码器卷积块数

        layers = [ConvBNRelu(3, self.conv_channels)]  # 第一层：3通道到指定通道数

        for _ in range(config.encoder_blocks-1):  # 堆叠多层ConvBNRelu
            layer = ConvBNRelu(self.conv_channels, self.conv_channels)
            layers.append(layer)

        self.conv_layers = nn.Sequential(*layers)  # 顺序堆叠所有卷积层
        self.after_concat_layer = ConvBNRelu(self.conv_channels + 3 + config.message_length,
                                             self.conv_channels)  # 拼接后再卷积

        self.final_layer = nn.Conv2d(self.conv_channels, 3, kernel_size=1)  # 1x1卷积，输出3通道图片

    def forward(self, image, message):  # 前向传播，输入为图片和水印消息

        # First, add two dummy dimensions in the end of the message.
        # This is required for the .expand to work correctly
        expanded_message = message.unsqueeze(-1)  # 在最后一维增加一个维度
        expanded_message.unsqueeze_(-1)  # 再增加一个维度，变成b x m x 1 x 1

        expanded_message = expanded_message.expand(-1,-1, self.H, self.W)  # 扩展成b x m x H x W
        encoded_image = self.conv_layers(image)  # 图片经过多层卷积
        # concatenate expanded message and image
        concat = torch.cat([expanded_message, encoded_image, image], dim=1)  # 拼接消息、特征、原图
        im_w = self.after_concat_layer(concat)  # 拼接后再卷积
        im_w = self.final_layer(im_w)  # 1x1卷积输出3通道
        return im_w  # 返回嵌入水印后的图片

# =====================
# 代码整体作用说明：
# 本文件定义了HiDDeN网络的编码器Encoder模块，
# 该模块接收一张图片和一个水印消息，
# 通过多层卷积和拼接，将水印嵌入到图片中，
# 最终输出带水印的图片。
