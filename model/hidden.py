import numpy as np  # 导入NumPy库
import torch  # 导入PyTorch主库
import torch.nn as nn  # 导入PyTorch神经网络模块

from options import HiDDenConfiguration  # 导入模型配置类
from model.discriminator import Discriminator  # 导入判别器
from model.encoder_decoder import EncoderDecoder  # 导入编码器-解码器
from vgg_loss import VGGLoss  # 导入VGG感知损失
from noise_layers.noiser import Noiser  # 导入噪声层堆叠器


class Hidden:
    def __init__(self, configuration: HiDDenConfiguration, device: torch.device, noiser: Noiser, tb_logger):
        """
        :param configuration: Configuration for the net, such as the size of the input image, number of channels in the intermediate layers, etc.
        :param device: torch.device object, CPU or GPU
        :param noiser: Object representing stacked noise layers.
        :param tb_logger: Optional TensorboardX logger object, if specified -- enables Tensorboard logging
        """
        super(Hidden, self).__init__()  # 调用父类初始化

        self.encoder_decoder = EncoderDecoder(configuration, noiser).to(device)  # 创建编码器-解码器并放到设备上
        self.discriminator = Discriminator(configuration).to(device)  # 创建判别器并放到设备上
        self.optimizer_enc_dec = torch.optim.Adam(self.encoder_decoder.parameters())  # 编码器-解码器优化器
        self.optimizer_discrim = torch.optim.Adam(self.discriminator.parameters())  # 判别器优化器

        if configuration.use_vgg:  # 是否使用VGG感知损失
            self.vgg_loss = VGGLoss(3, 1, False)  # 创建VGG损失对象
            self.vgg_loss.to(device)  # 放到设备上
        else:
            self.vgg_loss = None  # 不用VGG损失

        self.config = configuration  # 保存配置
        self.device = device  # 保存设备

        self.bce_with_logits_loss = nn.BCEWithLogitsLoss().to(device)  # 二分类交叉熵损失
        self.mse_loss = nn.MSELoss().to(device)  # 均方误差损失

        # 定义判别器/对抗损失的标签
        self.cover_label = 1  # 原图标签
        self.encoded_label = 0  # 编码图标签

        self.tb_logger = tb_logger  # Tensorboard日志对象
        if tb_logger is not None:
            from tensorboard_logger import TensorBoardLogger  # 导入TensorBoardLogger
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']  # 获取编码器最后一层
            encoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/encoder_out'))  # 注册梯度钩子
            decoder_final = self.encoder_decoder.decoder._modules['linear']  # 获取解码器最后一层
            decoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/decoder_out'))  # 注册梯度钩子
            discrim_final = self.discriminator._modules['linear']  # 获取判别器最后一层
            discrim_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/discrim_out'))  # 注册梯度钩子


    def train_on_batch(self, batch: list):
        """
        Trains the network on a single batch consisting of images and messages
        :param batch: batch of training data, in the form [images, messages]
        :return: dictionary of error metrics from Encoder, Decoder, and Discriminator on the current batch
        """
        images, messages = batch  # 拆分图片和消息

        batch_size = images.shape[0]  # 获取batch大小
        self.encoder_decoder.train()  # 设置编码器-解码器为训练模式
        self.discriminator.train()  # 设置判别器为训练模式
        with torch.enable_grad():  # 启用梯度
            # ---------------- 训练判别器 -----------------------------
            self.optimizer_discrim.zero_grad()  # 判别器梯度清零
            # 训练原图
            d_target_label_cover = torch.full((batch_size, 1), self.cover_label, device=self.device)  # 原图标签
            d_target_label_encoded = torch.full((batch_size, 1), self.encoded_label, device=self.device)  # 编码图标签
            g_target_label_encoded = torch.full((batch_size, 1), self.cover_label, device=self.device)  # 生成器目标标签

            d_on_cover = self.discriminator(images)  # 判别器判别原图
            d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover)  # 原图损失
            d_loss_on_cover.backward()  # 反向传播

            # 训练伪造图
            encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)  # 得到编码图、加噪图、解码消息
            d_on_encoded = self.discriminator(encoded_images.detach())  # 判别器判别编码图
            d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded)  # 编码图损失

            d_loss_on_encoded.backward()  # 反向传播
            self.optimizer_discrim.step()  # 判别器优化

            # --------------训练生成器（编码器-解码器）---------------------
            self.optimizer_enc_dec.zero_grad()  # 编码器-解码器梯度清零
            # 目标标签为cover，目的是欺骗判别器
            d_on_encoded_for_enc = self.discriminator(encoded_images)  # 判别器判别编码图
            g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded)  # 对抗损失

            if self.vgg_loss == None:
                g_loss_enc = self.mse_loss(encoded_images, images)  # 编码损失（像素级）
            else:
                vgg_on_cov = self.vgg_loss(images)  # VGG特征（原图）
                vgg_on_enc = self.vgg_loss(encoded_images)  # VGG特征（编码图）
                g_loss_enc = self.mse_loss(vgg_on_cov, vgg_on_enc)  # 感知损失

            g_loss_dec = self.mse_loss(decoded_messages, messages)  # 解码损失
            g_loss = self.config.adversarial_loss * g_loss_adv + self.config.encoder_loss * g_loss_enc \
                     + self.config.decoder_loss * g_loss_dec  # 总损失

            g_loss.backward()  # 反向传播
            self.optimizer_enc_dec.step()  # 编码器-解码器优化

        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)  # 解码结果四舍五入到0/1
        bitwise_avg_err = np.sum(np.abs(decoded_rounded - messages.detach().cpu().numpy())) / (
                batch_size * messages.shape[1])  # 比特平均错误率

        losses = {
            'loss           ': g_loss.item(),  # 总损失
            'encoder_mse    ': g_loss_enc.item(),  # 编码损失
            'dec_mse        ': g_loss_dec.item(),  # 解码损失
            'bitwise-error  ': bitwise_avg_err,  # 比特错误率
            'adversarial_bce': g_loss_adv.item(),  # 对抗损失
            'discr_cover_bce': d_loss_on_cover.item(),  # 判别器原图损失
            'discr_encod_bce': d_loss_on_encoded.item()  # 判别器编码图损失
        }
        return losses, (encoded_images, noised_images, decoded_messages)  # 返回损失和中间结果

    def validate_on_batch(self, batch: list):
        """
        Runs validation on a single batch of data consisting of images and messages
        :param batch: batch of validation data, in form [images, messages]
        :return: dictionary of error metrics from Encoder, Decoder, and Discriminator on the current batch
        """
        # 如果启用TensorboardX日志，保存部分权重
        if self.tb_logger is not None:
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            self.tb_logger.add_tensor('weights/encoder_out', encoder_final.weight)
            decoder_final = self.encoder_decoder.decoder._modules['linear']
            self.tb_logger.add_tensor('weights/decoder_out', decoder_final.weight)
            discrim_final = self.discriminator._modules['linear']
            self.tb_logger.add_tensor('weights/discrim_out', discrim_final.weight)

        images, messages = batch  # 拆分图片和消息

        batch_size = images.shape[0]  # 获取batch大小

        self.encoder_decoder.eval()  # 设置编码器-解码器为评估模式
        self.discriminator.eval()  # 设置判别器为评估模式
        with torch.no_grad():  # 不计算梯度
            d_target_label_cover = torch.full((batch_size, 1), self.cover_label, device=self.device)  # 原图标签
            d_target_label_encoded = torch.full((batch_size, 1), self.encoded_label, device=self.device)  # 编码图标签
            g_target_label_encoded = torch.full((batch_size, 1), self.cover_label, device=self.device)  # 生成器目标标签

            d_on_cover = self.discriminator(images)  # 判别器判别原图
            d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover)  # 原图损失

            encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)  # 得到编码图、加噪图、解码消息

            d_on_encoded = self.discriminator(encoded_images)  # 判别器判别编码图
            d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded)  # 编码图损失

            d_on_encoded_for_enc = self.discriminator(encoded_images)  # 判别器判别编码图
            g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded)  # 对抗损失

            if self.vgg_loss is None:
                g_loss_enc = self.mse_loss(encoded_images, images)  # 编码损失（像素级）
            else:
                vgg_on_cov = self.vgg_loss(images)  # VGG特征（原图）
                vgg_on_enc = self.vgg_loss(encoded_images)  # VGG特征（编码图）
                g_loss_enc = self.mse_loss(vgg_on_cov, vgg_on_enc)  # 感知损失

            g_loss_dec = self.mse_loss(decoded_messages, messages)  # 解码损失
            g_loss = self.config.adversarial_loss * g_loss_adv + self.config.encoder_loss * g_loss_enc \
                     + self.config.decoder_loss * g_loss_dec  # 总损失

        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)  # 解码结果四舍五入到0/1
        bitwise_avg_err = np.sum(np.abs(decoded_rounded - messages.detach().cpu().numpy())) / (
                batch_size * messages.shape[1])  # 比特平均错误率

        losses = {
            'loss           ': g_loss.item(),  # 总损失
            'encoder_mse    ': g_loss_enc.item(),  # 编码损失
            'dec_mse        ': g_loss_dec.item(),  # 解码损失
            'bitwise-error  ': bitwise_avg_err,  # 比特错误率
            'adversarial_bce': g_loss_adv.item(),  # 对抗损失
            'discr_cover_bce': d_loss_on_cover.item(),  # 判别器原图损失
            'discr_encod_bce': d_loss_on_encoded.item()  # 判别器编码图损失
        }
        return losses, (encoded_images, noised_images, decoded_messages)  # 返回损失和中间结果

    def to_stirng(self):
        return '{}\n{}'.format(str(self.encoder_decoder), str(self.discriminator))  # 返回模型结构字符串

# =====================
# 代码整体作用说明：
# 本文件定义了Hidden类，封装了HiDDeN水印神经网络的训练、验证、损失计算等核心逻辑。
# 包括编码器-解码器、判别器、噪声层、VGG感知损失、优化器等，
# 支持对抗训练、感知损失、比特误码率统计等，
# 是整个水印系统的核心训练与推理接口。
