# 导入PyTorch神经网络模块
import torch.nn as nn
# 导入编码器模块
from model.encoder import Encoder
# 导入解码器模块
from model.decoder import Decoder
# 导入配置类
from options import HiDDenConfiguration
# 导入噪声层模块
from noise_layers.noiser import Noiser


class EncoderDecoder(nn.Module):
    """
    将编码器->噪声层->解码器组合成单一流水线。
    输入是载体图像和水印消息。该模块将水印插入到图像中
    (获得编码图像)，然后应用噪声层(获得噪声图像)，然后将噪声图像
    传递给解码器，解码器尝试恢复水印(称为解码消息)。该模块输出
    一个三元组: (编码图像, 噪声图像, 解码消息)
    """
    def __init__(self, config: HiDDenConfiguration, noiser: Noiser):
        # 调用父类nn.Module的初始化方法
        super(EncoderDecoder, self).__init__()
        # 创建编码器实例，传入配置参数
        self.encoder = Encoder(config)
        # 保存噪声层实例
        self.noiser = noiser

        # 创建解码器实例，传入配置参数
        self.decoder = Decoder(config)

    def forward(self, image, message):
        # 使用编码器将水印消息嵌入到载体图像中，得到编码后的图像
        encoded_image = self.encoder(image, message)
        # 对编码图像和原始图像应用噪声层，返回噪声处理后的图像和载体图像
        noised_and_cover = self.noiser([encoded_image, image])
        # 提取噪声处理后的图像（第一个元素）
        noised_image = noised_and_cover[0]
        # 使用解码器从噪声图像中提取水印消息
        decoded_message = self.decoder(noised_image)
        # 返回三元组：(编码图像, 噪声图像, 解码消息)
        return encoded_image, noised_image, decoded_message
