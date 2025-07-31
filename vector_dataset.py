import torch
import numpy as np
import pickle
import os
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

class VectorDataset(Dataset):
    """
    向量数据集类，用于加载向量数据而不是图像数据
    """
    def __init__(self, data_dir, vector_size=384, transform=None):
        """
        :param data_dir: 数据目录，包含pkl文件
        :param vector_size: 向量维度
        :param transform: 数据变换
        """
        self.data_dir = data_dir
        self.vector_size = vector_size
        self.transform = transform
        self.data = []
        self.labels = []
        
        # 加载所有pkl文件
        self._load_data()
    
    def _load_data(self):
        """加载所有pkl文件中的数据，兼容逐条pickle存储"""
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.pkl'):
                filepath = os.path.join(self.data_dir, filename)
                with open(filepath, 'rb') as f:
                    while True:
                        try:
                            data = pickle.load(f)
                            # 假设每条数据是 [文本, 向量]
                            if isinstance(data, list) and len(data) == 2:
                                text, vector = data
                                if isinstance(vector, torch.Tensor):
                                    self.data.append(vector)
                                    self.labels.append(text)
                        except EOFError:
                            break
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        vector = self.data[idx]
        label = self.labels[idx]
        
        # 确保向量是浮点型
        if vector.dtype != torch.float32:
            vector = vector.float()
        
        # 应用变换
        if self.transform:
            vector = self.transform(vector)
        
        return vector, label

def get_vector_data_loaders(train_folder, val_folder, batch_size, vector_size=384, num_workers=4):
    """
    获取向量数据加载器
    """
    # 创建数据集
    train_dataset = VectorDataset(
        train_folder, 
        vector_size=vector_size
    )
    val_dataset = VectorDataset(
        val_folder, 
        vector_size=vector_size
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_loader, val_loader 