import torch.nn as nn  # 导入PyTorch神经网络模块

class ConvBNRelu(nn.Module):  # 定义卷积+BN+ReLU模块，继承自nn.Module
    """
    Building block used in HiDDeN network. Is a sequence of Convolution, Batch Normalization, and ReLU activation
    HiDDeN网络的基础模块：卷积+批归一化+ReLU激活
    """
    def __init__(self, channels_in, channels_out, stride=1):  # 初始化，指定输入输出通道和步幅

        super(ConvBNRelu, self).__init__()  # 调用父类初始化
        
        self.layers = nn.Sequential(  # 顺序容器，依次堆叠各层
            nn.Conv2d(channels_in, channels_out, 3, stride, padding=1),  # 3x3卷积，保持尺寸不变
            nn.BatchNorm2d(channels_out),  # 批归一化
            nn.ReLU(inplace=True)  # ReLU激活，原地操作
        )

    def forward(self, x):  # 前向传播
        return self.layers(x)  # 依次通过卷积、BN、ReLU

# =====================
# 代码整体作用说明：
# 本文件定义了HiDDeN网络的基础模块ConvBNRelu，
# 该模块将卷积、批归一化和ReLU激活顺序组合，
# 用于构建更复杂的编码器、解码器等网络结构。
