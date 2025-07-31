import torch
import torch.nn as nn
from options import VectorHiDDenConfiguration
from model.linear_bn_relu import LinearBNRelu

class VectorDiscriminator(nn.Module):
    """
    向量判别器网络：判断输入向量是否嵌入了水印。
    结构完全对应图像版本的Discriminator。
    """
    def __init__(self, config: VectorHiDDenConfiguration):
        super(VectorDiscriminator, self).__init__()
        self.input_length = config.input_length
        self.features = config.vector_discriminator_features
        self.blocks = config.vector_discriminator_blocks

        # 对应图像版本的before_linear：多层LinearBNRelu
        layers = [LinearBNRelu(self.input_length, self.features)]  # 第一层：输入长度到特征数
        for _ in range(self.blocks - 1):  # 堆叠多层LinearBNRelu
            layers.append(LinearBNRelu(self.features, self.features))
        self.before_linear = nn.Sequential(*layers)  # 顺序堆叠所有层

        # 对应图像版本的linear层
        self.linear = nn.Linear(self.features, 1)

    def forward(self, vector):
        vector = vector.view(vector.size(0), -1)  # 保证输入为[batch, input_length]
        # 对应图像版本的before_linear处理
        X = self.before_linear(vector)  # 经过多层LinearBNRelu
        # 对应图像版本的linear层
        X = self.linear(X)  # 通过全连接层，输出判别结果
        return X  # 返回判别结果 