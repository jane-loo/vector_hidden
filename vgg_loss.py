import torch  # 导入PyTorch主库
import torch.nn as nn  # 导入PyTorch神经网络模块
import torchvision  # 导入torchvision模型库

class VGGLoss(nn.Module):  # 定义VGGLoss类，继承自nn.Module
    """
    部分预训练VGG16网络。用于感知损失（perceptual loss），而不是均方误差损失。
    参考：https://arxiv.org/abs/1603.08155
    """
    def __init__(self, block_no: int, layer_within_block: int, use_batch_norm_vgg: bool):  # 初始化函数，指定VGG的块和层
        super(VGGLoss, self).__init__()  # 调用父类初始化
        if use_batch_norm_vgg:  # 是否使用带BN的VGG16
            vgg16 = torchvision.models.vgg16_bn(pretrained=True)  # 加载带BN的预训练VGG16
        else:
            vgg16 = torchvision.models.vgg16(pretrained=True)  # 加载普通预训练VGG16
        curr_block = 1  # 当前块编号
        curr_layer = 1  # 当前块内层编号
        layers = []  # 用于存储所需的VGG层
        for layer in vgg16.features.children():  # 遍历VGG16的所有特征层
            layers.append(layer)  # 添加当前层
            if curr_block == block_no and curr_layer == layer_within_block:  # 到达指定块和层则停止
                break
            if isinstance(layer, nn.MaxPool2d):  # 如果是池化层，块号加一，层号重置
                curr_block += 1
                curr_layer = 1
            else:
                curr_layer += 1  # 否则层号加一

        self.vgg_loss = nn.Sequential(*layers)  # 构建前向网络（截取的VGG部分）

    def forward(self, img):  # 前向传播
        return self.vgg_loss(img)  # 返回VGG特征输出

# =====================
# 代码整体作用说明：
# 该文件定义了VGGLoss类，用于提取VGG16网络的部分特征，
# 以实现感知损失（perceptual loss），常用于图像生成、风格迁移等任务，
# 使生成图像在高层特征空间上更接近目标图像。
