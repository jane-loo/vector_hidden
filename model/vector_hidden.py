import numpy as np  # 导入NumPy库
import torch  # 导入PyTorch主库
import torch.nn as nn  # 导入PyTorch神经网络模块

from options import VectorHiDDenConfiguration  # 导入向量模型配置类
from model.vector_discriminator import VectorDiscriminator  # 导入向量判别器
from model.vector_encoder_decoder import VectorEncoderDecoder  # 导入向量编码器-解码器
from noise_layers.noiser import Noiser  # 导入噪声层堆叠器

class VectorHidden:
    def __init__(self, configuration: VectorHiDDenConfiguration, device: torch.device, noiser: Noiser, tb_logger):
        """
        :param configuration: 向量模型配置
        :param device: torch.device对象，CPU或GPU
        :param noiser: 噪声层对象
        :param tb_logger: 可选TensorboardX日志对象
        """
        super(VectorHidden, self).__init__()  # 调用父类初始化

        self.encoder_decoder = VectorEncoderDecoder(configuration, noiser).to(device)  # 创建向量编码器-解码器
        self.discriminator = VectorDiscriminator(configuration).to(device)  # 创建向量判别器
        self.optimizer_enc_dec = torch.optim.Adam(self.encoder_decoder.parameters())  # 编码器-解码器优化器
        self.optimizer_discrim = torch.optim.Adam(self.discriminator.parameters())  # 判别器优化器

        self.config = configuration  # 保存配置
        self.device = device  # 保存设备

        self.bce_with_logits_loss = nn.BCEWithLogitsLoss().to(device)  # 二分类交叉熵损失
        self.mse_loss = nn.MSELoss().to(device)  # 均方误差损失

        # 定义判别器/对抗损失的标签
        self.cover_label = 1  # 原始向量标签
        self.encoded_label = 0  # 编码向量标签

        self.tb_logger = tb_logger  # Tensorboard日志对象
        if tb_logger is not None:
            from tensorboard_logger import TensorBoardLogger
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            encoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/encoder_out'))
            decoder_final = self.encoder_decoder.decoder._modules['linear']
            decoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/decoder_out'))
            discrim_final = self.discriminator._modules['linear']
            discrim_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/discrim_out'))

    def train_on_batch(self, batch: list):
        """
        训练网络在一个batch上的表现，batch为[向量, 消息]
        :param batch: [vectors, messages]
        :return: 损失字典和中间结果
        """
        vectors, messages = batch  # 拆分向量和消息
        batch_size = vectors.shape[0]
        self.encoder_decoder.train()
        self.discriminator.train()
        with torch.enable_grad():
            # 训练判别器
            self.optimizer_discrim.zero_grad()
            d_target_label_cover = torch.full((batch_size, 1), self.cover_label, device=self.device)
            d_target_label_encoded = torch.full((batch_size, 1), self.encoded_label, device=self.device)
            g_target_label_encoded = torch.full((batch_size, 1), self.cover_label, device=self.device)

            d_on_cover = self.discriminator(vectors)
            d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover)
            d_loss_on_cover.backward()

            encoded_vectors, noised_vectors, decoded_messages = self.encoder_decoder(vectors, messages)
            d_on_encoded = self.discriminator(encoded_vectors.detach())
            d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded)
            d_loss_on_encoded.backward()
            self.optimizer_discrim.step()

            # 训练生成器（编码器-解码器）
            self.optimizer_enc_dec.zero_grad()
            d_on_encoded_for_enc = self.discriminator(encoded_vectors)
            g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded)
            g_loss_enc = self.mse_loss(encoded_vectors, vectors)
            g_loss_dec = self.mse_loss(decoded_messages, messages)
            g_loss = self.config.adversarial_loss * g_loss_adv + self.config.encoder_loss * g_loss_enc \
                     + self.config.decoder_loss * g_loss_dec
            g_loss.backward()
            self.optimizer_enc_dec.step()

        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        bitwise_avg_err = np.sum(np.abs(decoded_rounded - messages.detach().cpu().numpy())) / (
                batch_size * messages.shape[1])

        losses = {
            'loss           ': g_loss.item(),
            'encoder_mse    ': g_loss_enc.item(),
            'dec_mse        ': g_loss_dec.item(),
            'bitwise-error  ': bitwise_avg_err,
            'adversarial_bce': g_loss_adv.item(),
            'discr_cover_bce': d_loss_on_cover.item(),
            'discr_encod_bce': d_loss_on_encoded.item()
        }
        return losses, (encoded_vectors, noised_vectors, decoded_messages)

    def validate_on_batch(self, batch: list):
        """
        验证网络在一个batch上的表现，batch为[向量, 消息]
        :param batch: [vectors, messages]
        :return: 损失字典和中间结果
        """
        if self.tb_logger is not None:
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            self.tb_logger.add_tensor('weights/encoder_out', encoder_final.weight)
            decoder_final = self.encoder_decoder.decoder._modules['linear']
            self.tb_logger.add_tensor('weights/decoder_out', decoder_final.weight)
            discrim_final = self.discriminator._modules['linear']
            self.tb_logger.add_tensor('weights/discrim_out', discrim_final.weight)

        vectors, messages = batch
        batch_size = vectors.shape[0]
        self.encoder_decoder.eval()
        self.discriminator.eval()
        with torch.no_grad():
            d_target_label_cover = torch.full((batch_size, 1), self.cover_label, device=self.device)
            d_target_label_encoded = torch.full((batch_size, 1), self.encoded_label, device=self.device)
            g_target_label_encoded = torch.full((batch_size, 1), self.cover_label, device=self.device)

            d_on_cover = self.discriminator(vectors)
            d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover)

            encoded_vectors, noised_vectors, decoded_messages = self.encoder_decoder(vectors, messages)

            d_on_encoded = self.discriminator(encoded_vectors)
            d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded)

            d_on_encoded_for_enc = self.discriminator(encoded_vectors)
            g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded)
            g_loss_enc = self.mse_loss(encoded_vectors, vectors)
            g_loss_dec = self.mse_loss(decoded_messages, messages)
            g_loss = self.config.adversarial_loss * g_loss_adv + self.config.encoder_loss * g_loss_enc \
                     + self.config.decoder_loss * g_loss_dec

        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        bitwise_avg_err = np.sum(np.abs(decoded_rounded - messages.detach().cpu().numpy())) / (
                batch_size * messages.shape[1])

        losses = {
            'loss           ': g_loss.item(),
            'encoder_mse    ': g_loss_enc.item(),
            'dec_mse        ': g_loss_dec.item(),
            'bitwise-error  ': bitwise_avg_err,
            'adversarial_bce': g_loss_adv.item(),
            'discr_cover_bce': d_loss_on_cover.item(),
            'discr_encod_bce': d_loss_on_encoded.item()
        }
        return losses, (encoded_vectors, noised_vectors, decoded_messages)

    def to_stirng(self):
        return '{}\n{}'.format(str(self.encoder_decoder), str(self.discriminator))

# =====================
# 代码整体作用说明：
# 本文件定义了VectorHidden类，封装了向量版HiDDeN水印神经网络的训练、验证、损失计算等核心逻辑。
# 包括向量编码器-解码器、判别器、噪声层、优化器等，
# 支持对抗训练、比特误码率统计等，
# 是向量水印系统的核心训练与推理接口。 