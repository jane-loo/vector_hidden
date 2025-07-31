import torch.nn as nn  # 导入PyTorch神经网络模块

class LinearBNRelu(nn.Module):  # 定义全连接+BN+ReLU模块，继承自nn.Module
    """
    HiDDeN网络的基础模块变体：全连接+批归一化+ReLU激活，适用于一维向量
    """
    def __init__(self, features_in, features_out):  # 初始化，指定输入输出特征长度
        super(LinearBNRelu, self).__init__()  # 调用父类初始化
        self.layers = nn.Sequential(  # 顺序容器，依次堆叠各层
            nn.Linear(features_in, features_out),  # 全连接层
            nn.BatchNorm1d(features_out),  # 一维批归一化
            nn.ReLU(inplace=True)  # ReLU激活，原地操作
        )

    def forward(self, x):  # 前向传播
        if x.dim() == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        # print('LinearBNRelu input shape:', x.shape)
        return self.layers(x)  # 依次通过全连接、BN、ReLU

# =====================
# 代码整体作用说明：
# 本文件定义了HiDDeN网络的基础模块LinearBNRelu，
# 该模块将全连接、批归一化和ReLU激活顺序组合，
# 用于一维向量的特征变换，可用于构建更复杂的MLP等结构。 