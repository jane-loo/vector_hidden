import numpy as np  # 导入numpy用于数值计算
import torch  # 导入PyTorch
import torch.nn as nn  # 导入PyTorch神经网络模块


def transform(tensor, target_range):  # 定义transform函数，将张量归一化到目标区间
    source_min = tensor.min()  # 获取张量最小值
    source_max = tensor.max()  # 获取张量最大值

    # normalize to [0, 1]
    tensor_target = (tensor - source_min)/(source_max - source_min)  # 归一化到[0,1]
    # move to target range
    tensor_target = tensor_target * (target_range[1] - target_range[0]) + target_range[0]  # 映射到目标区间
    return tensor_target  # 返回变换后的张量


class Quantization(nn.Module):  # 定义量化噪声层，继承自nn.Module
    def __init__(self, device=None):  # 初始化，device为设备
        super(Quantization, self).__init__()  # 调用父类初始化
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')  # 自动选择GPU或CPU

        self.min_value = 0.0  # 量化下界
        self.max_value = 255.0  # 量化上界
        self.N = 10  # 傅里叶展开的项数
        # 计算傅里叶展开的权重
        self.weights = torch.tensor([((-1) ** (n + 1)) / (np.pi * (n + 1)) for n in range(self.N)]).to(device)
        # 计算傅里叶展开的尺度
        self.scales = torch.tensor([2 * np.pi * (n + 1) for n in range(self.N)]).to(device)
        for _ in range(4):  # 扩展权重和尺度的维度以便广播
            self.weights.unsqueeze_(-1)
            self.scales.unsqueeze_(-1)


    def fourier_rounding(self, tensor):  # 傅里叶近似实现的量化（舍入）
        shape = tensor.shape  # 获取张量形状
        z = torch.mul(self.weights, torch.sin(torch.mul(tensor, self.scales)))  # 计算傅里叶展开的和
        z = torch.sum(z, dim=0)  # 在展开项上求和
        return tensor + z  # 返回加上傅里叶扰动后的张量


    def forward(self, noised_and_cover):  # 前向传播，输入为[噪声图像, 原图]
        noised_image = noised_and_cover[0]  # 取出噪声图像
        noised_image = transform(noised_image, (0, 255))  # 归一化到[0,255]
        # noised_image = noised_image.clamp(self.min_value, self.max_value).round()  # （注释掉）传统四舍五入量化
        noised_image = self.fourier_rounding(noised_image.clamp(self.min_value, self.max_value))  # 用傅里叶近似量化
        noised_image = transform(noised_image, (noised_and_cover[0].min(), noised_and_cover[0].max()))  # 还原到原始区间
        return [noised_image, noised_and_cover[1]]  # 返回量化后的图像和原图


# def main():
#     import numpy as np
#     qq = Quantization()
#     min_value = -1.4566678979
#     max_value = 2.334567325678
#     # min_value = 0.0
#     # max_value = 255.0
#     data = torch.rand((12, 3, 64, 64))
#     data = (max_value - min_value) * data + min_value
#     print(f'data.min(): {data.min()}')
#     print(f'data.max(): {data.max()}')
#     print(f'data.avg(): {data.mean()}')
#     data_tf, _ = qq.forward([data, None])
#     print('perform quantization')
#     print(f'data.min(): {data_tf.min()}')
#     print(f'data.max(): {data_tf.max()}')
#     print(f'data.avg(): {data_tf.mean()}')
#
#     print(f'mse diff:  {np.mean((data.numpy()-data_tf.numpy())**2)}')
#     print(f'mabs diff: {np.mean(np.abs(data.numpy()-data_tf.numpy()))}')
#
# if __name__ == '__main__':
#     main()