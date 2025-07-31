class TrainingOptions:
    """
    Configuration options for the training
    训练过程的参数配置类
    """

    def __init__(self,
                 batch_size: int,
                 number_of_epochs: int,
                 train_folder: str, validation_folder: str, runs_folder: str,
                 start_epoch: int, experiment_name: str):
        self.batch_size = batch_size  # 每个batch的样本数
        self.number_of_epochs = number_of_epochs  # 训练总轮数
        self.train_folder = train_folder  # 训练集数据文件夹路径
        self.validation_folder = validation_folder  # 验证集数据文件夹路径
        self.runs_folder = runs_folder  # 实验输出文件夹路径
        self.start_epoch = start_epoch  # 训练起始epoch（用于断点续训）
        self.experiment_name = experiment_name  # 实验名称


class HiDDenConfiguration():
    """
    The HiDDeN network configuration.
    HiDDeN网络结构和损失参数配置类
    """

    def __init__(self, H: int, W: int, message_length: int,
                 encoder_blocks: int, encoder_channels: int,
                 decoder_blocks: int, decoder_channels: int,
                 use_discriminator: bool,
                 use_vgg: bool,
                 discriminator_blocks: int, discriminator_channels: int,
                 decoder_loss: float,
                 encoder_loss: float,
                 adversarial_loss: float,
                 enable_fp16: bool = False):
        self.H = H  # 输入图片高度
        self.W = W  # 输入图片宽度
        self.message_length = message_length  # 水印消息长度（比特数）
        self.encoder_blocks = encoder_blocks  # 编码器的层数
        self.encoder_channels = encoder_channels  # 编码器每层通道数
        self.use_discriminator = use_discriminator  # 是否使用判别器（对抗训练）
        self.use_vgg = use_vgg  # 是否使用VGG感知损失
        self.decoder_blocks = decoder_blocks  # 解码器的层数
        self.decoder_channels = decoder_channels  # 解码器每层通道数
        self.discriminator_blocks = discriminator_blocks  # 判别器的层数
        self.discriminator_channels = discriminator_channels  # 判别器每层通道数
        self.decoder_loss = decoder_loss  # 解码损失权重
        self.encoder_loss = encoder_loss  # 编码损失权重
        self.adversarial_loss = adversarial_loss  # 对抗损失权重
        self.enable_fp16 = enable_fp16  # 是否启用混合精度训练


class VectorHiDDenConfiguration():
    """
    一维向量HiDDeN网络结构和损失参数配置类
    用于描述以一维向量为输入的编码器、解码器等结构的超参数
    """
    def __init__(self,
                 input_length: int,  # 输入向量长度
                 message_length: int,  # 水印消息长度
                 vector_encoder_blocks: int,  # 向量编码器的层数
                 vector_encoder_features: int,  # 向量编码器每层特征长度
                 vector_decoder_blocks: int,  # 向量解码器的层数
                 vector_decoder_features: int,  # 向量解码器每层特征长度
                 use_discriminator: bool,  # 是否使用判别器（对抗训练）
                 vector_discriminator_blocks: int,  # 向量判别器的层数
                 vector_discriminator_features: int,  # 向量判别器每层特征数
                 decoder_loss: float,  # 解码损失权重
                 encoder_loss: float,  # 编码损失权重
                 adversarial_loss: float,  # 对抗损失权重
                 enable_fp16: bool = False  # 是否启用混合精度训练
                 ):
        self.input_length = input_length  # 输入向量长度
        self.message_length = message_length  # 水印消息长度（比特数）
        self.vector_encoder_blocks = vector_encoder_blocks  # 向量编码器的层数
        self.vector_encoder_features = vector_encoder_features  # 向量编码器每层特征长度
        self.vector_decoder_blocks = vector_decoder_blocks  # 向量解码器的层数
        self.vector_decoder_features = vector_decoder_features  # 向量解码器每层特征长度
        self.decoder_loss = decoder_loss  # 解码损失权重
        self.encoder_loss = encoder_loss  # 编码损失权重
        self.adversarial_loss = adversarial_loss  # 对抗损失权重
        self.use_discriminator = use_discriminator  # 是否使用判别器（对抗训练）
        self.vector_discriminator_blocks = vector_discriminator_blocks  # 向量判别器的层数
        self.vector_discriminator_features = vector_discriminator_features  # 向量判别器每层特征数
        self.enable_fp16 = enable_fp16  # 是否启用混合精度训练

# =====================
# 代码整体作用说明：
# 本文件定义了三个配置类：TrainingOptions、HiDDenConfiguration 和 VectorHiDDenConfiguration。
# VectorHiDDenConfiguration 专门用于一维向量输入的HiDDeN模型结构和损失参数配置，
# 并增加了use_discriminator、vector_discriminator_blocks、vector_discriminator_features参数，
# 便于管理和区分不同类型的模型结构。
