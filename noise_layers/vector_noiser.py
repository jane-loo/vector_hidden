import torch.nn as nn
from noise_layers.gaussian import GaussianNoise
from noise_layers.identity import Identity  # 导入恒等噪声层

class VectorNoiser(nn.Module):
    """
    只对向量添加高斯噪声的噪声层
    """
    def __init__(self, sigma=0.1):
        super(VectorNoiser, self).__init__()
        self.gaussian = GaussianNoise(sigma)

    def forward(self, encoded_and_cover):
        return self.gaussian(encoded_and_cover) 