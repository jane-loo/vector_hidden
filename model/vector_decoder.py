import torch
import torch.nn as nn
from options import VectorHiDDenConfiguration
from model.linear_bn_relu import LinearBNRelu

class VectorDecoder(nn.Module):
    """
    向量解码器模块：接收带水印的向量，提取出水印信息。
    结构完全对应图像版本的Decoder。
    """
    def __init__(self, config: VectorHiDDenConfiguration):
        super(VectorDecoder, self).__init__()
        self.input_length = config.input_length
        self.features = config.vector_decoder_features
        self.message_length = config.message_length
        self.blocks = config.vector_decoder_blocks

        # 对应图像版本的layers：多层LinearBNRelu
        layers = [LinearBNRelu(self.input_length, self.features)]  # 第一层：输入长度到特征数
        for _ in range(self.blocks - 1):  # 堆叠多层LinearBNRelu
            layers.append(LinearBNRelu(self.features, self.features))
        layers.append(LinearBNRelu(self.features, self.message_length))  # 最后一层：特征数到消息长度
        self.layers = nn.Sequential(*layers)  # 顺序堆叠所有层

        # 对应图像版本的linear层
        self.linear = nn.Linear(self.message_length, self.message_length)

    def forward(self, vector_with_wm):
        # 对应图像版本的layers处理
        x = self.layers(vector_with_wm)  # 经过多层LinearBNRelu
        # 对应图像版本的linear层
        x = self.linear(x)  # 通过全连接层
        return x  # 输出水印向量 