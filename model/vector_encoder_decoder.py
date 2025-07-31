# 导入PyTorch神经网络模块
import torch.nn as nn
# 导入向量编码器模块
from model.vector_encoder import VectorEncoder
# 导入向量解码器模块
from model.vector_decoder import VectorDecoder
# 导入向量配置类
from options import VectorHiDDenConfiguration
# 导入向量噪声层模块
from noise_layers.noiser import Noiser

class VectorEncoderDecoder(nn.Module):
    """
    向量版流水线：编码器->噪声层->解码器。
    输入是一维向量和水印消息。该模块将水印插入到向量中
    (获得编码向量)，然后应用噪声层(获得噪声向量)，然后将噪声向量
    传递给解码器，解码器尝试恢复水印(称为解码消息)。该模块输出
    一个三元组: (编码向量, 噪声向量, 解码消息)
    """
    def __init__(self, config: VectorHiDDenConfiguration, noiser: Noiser):
        # 调用父类nn.Module的初始化方法
        super(VectorEncoderDecoder, self).__init__()
        # 创建向量编码器实例，传入配置参数
        self.encoder = VectorEncoder(config)
        # 保存噪声层实例
        self.noiser = noiser
        # 创建向量解码器实例，传入配置参数
        self.decoder = VectorDecoder(config)

    def forward(self, vector, message):
        # 使用编码器将水印消息嵌入到输入向量中，得到编码后的向量
        encoded_vector = self.encoder(vector, message)
        # 对编码向量和原始向量应用噪声层，返回噪声处理后的向量和原始向量
        noised_and_cover = self.noiser([encoded_vector, vector])
        # 提取噪声处理后的向量（第一个元素）
        noised_vector = noised_and_cover[0]
        # 使用解码器从噪声向量中提取水印消息
        decoded_message = self.decoder(noised_vector)
        # 返回三元组：(编码向量, 噪声向量, 解码消息)
        return encoded_vector, noised_vector, decoded_message 