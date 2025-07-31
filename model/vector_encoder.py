import torch  # 导入PyTorch主库
import torch.nn as nn  # 导入PyTorch神经网络模块
from options import VectorHiDDenConfiguration  # 导入向量模型配置类
from model.linear_bn_relu import LinearBNRelu  # 导入全连接+BN+ReLU基础模块

class VectorEncoder(nn.Module):  # 定义向量编码器类，继承自nn.Module
    """
    向量编码器模块：将水印嵌入到一维向量中。
    结构完全对应图像版本的Encoder。
    """
    def __init__(self, config: VectorHiDDenConfiguration):  # 初始化，传入向量模型配置
        super(VectorEncoder, self).__init__()  # 调用父类初始化
        self.input_length = config.input_length  # 输入向量长度
        self.message_length = config.message_length  # 水印消息长度
        self.features = config.vector_encoder_features  # 每层特征长度
        self.num_blocks = config.vector_encoder_blocks  # 编码器层数

        # 第一阶段：对应图像版本的conv_layers
        layers = [LinearBNRelu(self.input_length, self.features)]
        for _ in range(self.num_blocks - 1):
            layers.append(LinearBNRelu(self.features, self.features))
        self.feature_layers = nn.Sequential(*layers)
        
        # 第二阶段：对应图像版本的after_concat_layer
        self.after_concat_layer = LinearBNRelu(self.features + self.input_length + self.message_length, self.features)
        
        # 第三阶段：对应图像版本的final_layer
        self.final_layer = nn.Linear(self.features, self.input_length)

    def forward(self, vector, message):  # 前向传播，输入为一维向量和水印消息
        # 第一阶段：向量经过多层全连接（对应图像版本的conv_layers）
        encoded_vector = self.feature_layers(vector)
        
        # 第二阶段：拼接特征、原始向量、消息（对应图像版本的concat）
        concat = torch.cat([encoded_vector, vector, message], dim=1)
        
        # 第三阶段：拼接后再处理（对应图像版本的after_concat_layer）
        im_w = self.after_concat_layer(concat)
        
        # 第四阶段：最终输出层（对应图像版本的final_layer）
        im_w = self.final_layer(im_w)
        
        return im_w

# =====================
# 代码整体作用说明：
# 本文件定义了HiDDeN网络的向量编码器VectorEncoder模块，
# 该模块接收一个一维向量和一个水印消息，
# 先对原始向量做特征提取，再与原始向量和消息拼接，
# 拼接后再处理，最终输出带水印的向量。 