import argparse  # 导入命令行参数解析模块
import re  # 导入正则表达式模块
from noise_layers.cropout import Cropout  # 导入Cropout噪声层
from noise_layers.crop import Crop  # 导入Crop噪声层
from noise_layers.identity import Identity  # 导入Identity噪声层
from noise_layers.dropout import Dropout  # 导入Dropout噪声层
from noise_layers.resize import Resize  # 导入Resize噪声层
from noise_layers.quantization import Quantization  # 导入Quantization噪声层
from noise_layers.jpeg_compression import JpegCompression  # 导入JPEG压缩噪声层


def parse_pair(match_groups):  # 解析两个区间参数的辅助函数
    heights = match_groups[0].split(',')  # 拆分高度区间
    hmin = float(heights[0])  # 最小高度
    hmax = float(heights[1])  # 最大高度
    widths = match_groups[1].split(',')  # 拆分宽度区间
    wmin = float(widths[0])  # 最小宽度
    wmax = float(widths[1])  # 最大宽度
    return (hmin, hmax), (wmin, wmax)  # 返回高度和宽度区间元组


def parse_crop(crop_command):  # 解析crop命令字符串
    matches = re.match(r'crop\(\((\d+\.*\d*,\d+\.*\d*)\),\((\d+\.*\d*,\d+\.*\d*)\)\)', crop_command)  # 正则匹配参数
    (hmin, hmax), (wmin, wmax) = parse_pair(matches.groups())  # 解析区间
    return Crop((hmin, hmax), (wmin, wmax))  # 返回Crop对象

def parse_cropout(cropout_command):  # 解析cropout命令字符串
    matches = re.match(r'cropout\(\((\d+\.*\d*,\d+\.*\d*)\),\((\d+\.*\d*,\d+\.*\d*)\)\)', cropout_command)  # 正则匹配参数
    (hmin, hmax), (wmin, wmax) = parse_pair(matches.groups())  # 解析区间
    return Cropout((hmin, hmax), (wmin, wmax))  # 返回Cropout对象


def parse_dropout(dropout_command):  # 解析dropout命令字符串
    matches = re.match(r'dropout\((\d+\.*\d*,\d+\.*\d*)\)', dropout_command)  # 正则匹配参数
    ratios = matches.groups()[0].split(',')  # 拆分保留率区间
    keep_min = float(ratios[0])  # 最小保留率
    keep_max = float(ratios[1])  # 最大保留率
    return Dropout((keep_min, keep_max))  # 返回Dropout对象

def parse_resize(resize_command):  # 解析resize命令字符串
    matches = re.match(r'resize\((\d+\.*\d*,\d+\.*\d*)\)', resize_command)  # 正则匹配参数
    ratios = matches.groups()[0].split(',')  # 拆分缩放比例区间
    min_ratio = float(ratios[0])  # 最小缩放比例
    max_ratio = float(ratios[1])  # 最大缩放比例
    return Resize((min_ratio, max_ratio))  # 返回Resize对象


class NoiseArgParser(argparse.Action):  # 自定义argparse参数解析器，用于解析噪声层配置
    def __init__(self,
                 option_strings,
                 dest,
                 nargs=None,
                 const=None,
                 default=None,
                 type=None,
                 choices=None,
                 required=False,
                 help=None,
                 metavar=None):
        argparse.Action.__init__(self,
                                 option_strings=option_strings,
                                 dest=dest,
                                 nargs=nargs,
                                 const=const,
                                 default=default,
                                 type=type,
                                 choices=choices,
                                 required=required,
                                 help=help,
                                 metavar=metavar,
                                 )  # 初始化父类

    @staticmethod
    def parse_cropout_args(cropout_args):  # 预留静态方法，未实现
        pass

    @staticmethod
    def parse_dropout_args(dropout_args):  # 预留静态方法，未实现
        pass

    def __call__(self, parser, namespace, values,
                 option_string=None):  # 解析命令行参数时调用

        layers = []  # 存储解析后的噪声层对象
        split_commands = values[0].split('+')  # 支持多个噪声层用+连接

        for command in split_commands:
            # remove all whitespace
            command = command.replace(' ', '')  # 去除所有空格
            if command[:len('cropout')] == 'cropout':  # 解析cropout
                layers.append(parse_cropout(command))
            elif command[:len('crop')] == 'crop':  # 解析crop
                layers.append(parse_crop(command))
            elif command[:len('dropout')] == 'dropout':  # 解析dropout
                layers.append(parse_dropout(command))
            elif command[:len('resize')] == 'resize':  # 解析resize
                layers.append(parse_resize(command))
            elif command[:len('jpeg')] == 'jpeg':  # 解析jpeg
                layers.append('JpegPlaceholder')  # 这里只是占位符，实际实现可能在别处
            elif command[:len('quant')] == 'quant':  # 解析quantization
                layers.append('QuantizationPlaceholder')  # 这里只是占位符
            elif command[:len('identity')] == 'identity':  # 解析identity
                # We are adding one Identity() layer in Noiser anyway
                pass  # Identity层默认已加，不再重复添加
            else:
                raise ValueError('Command not recognized: \n{}'.format(command))  # 未知命令报错
        setattr(namespace, self.dest, layers)  # 将解析结果写入命名空间

# =====================
# 代码整体作用说明：
# 本文件用于解析命令行中关于噪声层的参数字符串，
# 支持crop、cropout、dropout、resize等多种噪声层的灵活组合，
# 并将其转换为相应的噪声层对象，供模型训练和测试时使用。
