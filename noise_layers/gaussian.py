import torch
import torch.nn as nn

class GaussianNoise(nn.Module):
    """
    向输入添加高斯噪声
    """
    def __init__(self, sigma=0.1):
        super(GaussianNoise, self).__init__()
        self.sigma = sigma  # 噪声标准差

    def forward(self, input_and_cover):
        # input_and_cover: [编码后向量, 原始向量]，这里只对编码后向量加噪声
        x = input_and_cover[0]
        noise = torch.randn_like(x) * self.sigma  # 生成高斯噪声
        return [x + noise, input_and_cover[1]]  # 返回加噪声后的向量和原始向量 