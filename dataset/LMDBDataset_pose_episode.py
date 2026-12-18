import io
import gc
from time import time
import lmdb
from pickle import loads
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import decode_jpeg
import clip
import json
import random

class DataPrefetcher():
    def __init__(self, loader, device):
        self.device = device
        self.loader = loader
        self.iter = iter(self.loader)
        self.stream = torch.cuda.Stream()
        self.preload()

    def preload(self):
        try:
            self.batch = next(self.iter)
        except StopIteration:
            self.batch = None
            self.iter = iter(self.loader)
            return 
        with torch.cuda.stream(self.stream):
            for key in self.batch:
                # if key == 'inst_text':
                #     self.batch[key] = self.batch[key][0]
                # else:
                self.batch[key] = self.batch[key].to(self.device, non_blocking=True)

    def next(self):
        clock = time()
        batch = self.batch
        if batch is not None:
            for key in batch:
                if batch[key] is not None:
                    batch[key].record_stream(torch.cuda.current_stream())
        self.preload()
        return batch, time()-clock

    def next_without_none(self):
        batch, time = self.next()
        if batch is None:
            batch, time = self.next()
        return batch, time

class LMDBDataset_episode(Dataset):
    def __init__(self, lmdb_dir, rgb_res, num_keypoints=42, pose_dim=3, unseen_train=False):
        super().__init__()  # 修复原代码的继承语法错误

        ## 测试时，可能以episode读取数据
        
        # RGB图像分辨率 (height, width)
        self.rgb_img_height = rgb_res[0]
        self.rgb_img_weight = rgb_res[1]

        ## keypoint
        self.num_keypoints =num_keypoints
        self.pose_dim = pose_dim

        self.lmdb_dir = lmdb_dir
        # 第一步：预处理 - 建立所有episode的帧映射关系
        self.episode_info = self._build_episode_mapping()
        # 所有有效的episode ID列表（按顺序）
        self.episode_ids = sorted(list(self.episode_info.keys()))

    def _build_episode_mapping(self):
        """
        核心函数：遍历LMDB，构建每个episode对应的帧范围
        返回格式：{episode_id: {'start_idx': 起始帧索引, 'end_idx': 结束帧索引, 'inst': 指令文本}, ...}
        """
        episode_mapping = {}
        env = lmdb.open(self.lmdb_dir, readonly=True, create=False, lock=False)
        
        with env.begin() as txn:
            # 获取总帧数
            total_frames = loads(txn.get('cur_step'.encode())) + 1

            # print(total_frames)
            
            # 遍历所有帧，记录每个episode的起止帧
            current_episode = None
            start_idx = None
            
            for frame_idx in range(total_frames):
                # 获取当前帧所属的episode
                ep_id = loads(txn.get(f'cur_episode_{frame_idx}'.encode()))
                
                if ep_id != current_episode:
                    # 新的episode开始
                    if current_episode is not None:
                        # 保存上一个episode的结束帧
                        episode_mapping[current_episode]['end_idx'] = frame_idx - 1
                    
                    current_episode = ep_id
                    start_idx = frame_idx
                    # 初始化新episode的信息
                    episode_mapping[ep_id] = {
                        'start_idx': start_idx,
                        'end_idx': None,  # 后续填充
                        'inst': loads(txn.get(f'inst_{ep_id}'.encode()))  # 读取该episode的指令
                    }
            
            # 处理最后一个episode
            if current_episode is not None and episode_mapping[current_episode]['end_idx'] is None:
                episode_mapping[current_episode]['end_idx'] = total_frames - 1
        
        # print(episode_mapping)
        env.close()
        return episode_mapping

    def open_lmdb(self):
        if not hasattr(self, 'env'):
            self.env = lmdb.open(self.lmdb_dir, readonly=True, create=False, lock=False)
            self.txn = self.env.begin()

    def __getitem__(self, idx):
        """
        按episode索引读取完整的episode数据
        idx: episode的序号（从0开始）
        """
        # 确保LMDB已打开
        self.open_lmdb()
        
        # 获取当前episode的ID和对应的帧范围
        episode_id = self.episode_ids[idx]
        ep_info = self.episode_info[episode_id]
        start_idx = ep_info['start_idx']
        end_idx = ep_info['end_idx']
        episode_length = end_idx - start_idx + 1  # 该episode的总帧数
        
        # 初始化数据存储
        rgb_imgs = torch.zeros(episode_length, 3, self.rgb_img_height, self.rgb_img_weight, dtype=torch.uint8)
        pose_states = torch.zeros(episode_length, self.num_keypoints , self.pose_dim)  # 42个关键点，每个3维
        pose_states_valid = torch.zeros(episode_length, self.num_keypoints )
        
        # 读取该episode的所有帧数据
        for frame_offset in range(episode_length):
            frame_idx = start_idx + frame_offset
            
            # 读取RGB图像
            rgb_data = loads(self.txn.get(f'frame_{frame_idx}'.encode()))
            rgb_imgs[frame_offset] = decode_jpeg(rgb_data)
            
            # 读取pose数据
            pose_states[frame_offset] = loads(self.txn.get(f'pose_{frame_idx}'.encode()))
            pose_states_valid[frame_offset] = loads(self.txn.get(f'pose_vaild_{frame_idx}'.encode()))
        
        # 处理指令（CLIP tokenize）
        inst_token = clip.tokenize(ep_info['inst'],truncate=True)[0] #超出77就截断
        
        return {
            'episode_id': episode_id,          # episode唯一标识
            'episode_length': episode_length,  # 该episode的帧数
            'rgb_imgs': rgb_imgs,              # [episode_len, 3, H, W]
            'pose_gt': pose_states,        # [episode_len, 42, 3]
            'pose_gt_valid': pose_states_valid,  # [episode_len, 42]
            'inst_token': inst_token,          # CLIP指令token [77]
            'inst_text': ep_info['inst']       # 原始指令文本（可选）
        }

    def __len__(self):
        """返回episode的总数"""
        return len(self.episode_ids)
    
    def __del__(self):
        """析构函数：关闭LMDB连接"""
        if hasattr(self, 'env'):
            self.env.close()

if __name__ == '__main__':
    # 测试代码
    train_dataset = LMDBDataset_episode(
        lmdb_dir='/mnt/zhaofeng_ssd/Assembly101+hands/Assemblyhands_pose_benchmark/Assemblyhands_pose_episode/lmdb_data/test', 
        rgb_res=(480,636)
    )
    
    print(f"总共有 {len(train_dataset)} 个episode")
    
    # 读取第一个episode
    data_item = train_dataset[0]
    print(f"\n第一个episode的信息：")
    print(f"episode ID: {data_item['episode_id']}")
    print(f"episode长度（帧数）: {data_item['episode_length']}")
    print(f"RGB图像shape: {data_item['rgb_imgs'].shape}")
    print(f"Pose状态shape: {data_item['pose_gt'].shape}")
    print(f"Pose有效标记shape: {data_item['pose_gt_valid'].shape}")
    print(f"指令token shape: {data_item['inst_token'].shape}")
    # print(f"原始指令文本: {data_item['inst_text']}")

    print(data_item['pose_gt'].shape)