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

# ORIGINAL_STATIC_RES = 200
# ORIGINAL_GRIPPER_RES = 84

class DataPrefetcher():
    def __init__(self, loader, device):
        self.device = device
        self.loader = loader
        self.iter = iter(self.loader)
        self.stream = torch.cuda.Stream()
        self.preload()

    def preload(self):
        try:
            # Dataloader will prefetch data to cpu so this step is very quick
            self.batch = next(self.iter)
        except StopIteration:
            self.batch = None
            self.iter = iter(self.loader)
            return 
        with torch.cuda.stream(self.stream):
            for key in self.batch:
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

class LMDBDataset_pose(Dataset):
    def __init__(self, lmdb_dir, sequence_length, chunk_size, rgb_res, start_ratio=0.0, end_ratio=1.0, num_keypoints=42, pose_dim=3, unseen_train=False,history_length=None):
        super(LMDBDataset_pose).__init__()

        self.sequence_length = sequence_length
        self.chunk_size = chunk_size

        ## witdth height
        self.rgb_img_height = rgb_res[0]
        self.rgb_img_weight = rgb_res[1]

        self.dummy_rgb_image = torch.zeros(sequence_length, 3, self.rgb_img_height, self.rgb_img_weight, dtype=torch.uint8)

        self.dummy_pose_state = torch.zeros(sequence_length, num_keypoints, pose_dim)
        self.dummy_pose_future = torch.zeros(sequence_length, chunk_size, num_keypoints, pose_dim)

        self.dummy_pose_state_vaild = torch.zeros(sequence_length, num_keypoints)
        self.dummy_pose_future_vaild = torch.zeros(sequence_length, chunk_size, num_keypoints)

        self.dummy_mask = torch.zeros(sequence_length, chunk_size)

        self.lmdb_dir = lmdb_dir
        env = lmdb.open(lmdb_dir, readonly=True, create=False, lock=False)
        with env.begin() as txn:
            dataset_len = loads(txn.get('cur_step'.encode())) + 1
            self.start_step = int(dataset_len * start_ratio) 
            self.end_step = int(dataset_len * end_ratio) - sequence_length - chunk_size ### 最后一条数据的界限
        env.close()

        # print(dataset_len,self.start_step,self.end_step)

    def open_lmdb(self):
        self.env = lmdb.open(self.lmdb_dir, readonly=True, create=False, lock=False)
        self.txn = self.env.begin()

    def __getitem__(self, idx):
        if hasattr(self, 'env') == 0:
            self.open_lmdb()
        idx = idx + self.start_step

        ### dummy ####
        rgb_img = self.dummy_rgb_image.clone()
        pose_state = self.dummy_pose_state.clone()
        pose_future = self.dummy_pose_future.clone()
        pose_state_vaild = self.dummy_pose_state_vaild.clone()
        pose_future_vaild = self.dummy_pose_future_vaild.clone()
        mask = self.dummy_mask.clone()
        
        ## 目前位于的episode
        cur_episode = loads(self.txn.get(f'cur_episode_{idx}'.encode()))

        # clip tokenize
        inst_str = loads(self.txn.get(f'inst_{cur_episode}'.encode()))
        inst_token = clip.tokenize(inst_str,truncate=True)[0] #超出77就截断

        # 构建state pose和future pose
        for i in range(self.sequence_length):
            if loads(self.txn.get(f'cur_episode_{idx+i}'.encode())) == cur_episode:
                
                rgb_img[i] = decode_jpeg(loads(self.txn.get(f'frame_{idx+i}'.encode())))
                pose_state[i] = loads(self.txn.get(f'pose_{idx+i}'.encode()))
                pose_state_vaild[i] = loads(self.txn.get(f'pose_vaild_{idx+i}'.encode()))

                # pose预测从下一步（idx+i+1）（要+1）开始，核心修改在这里
                for j in range(self.chunk_size):
                    # 关键改动1：索引从 idx+i+j → idx+i+1+j（+1 跳过当前步）
                    action_idx = idx + i + 1 + j
                    if loads(self.txn.get(f'cur_episode_{action_idx}'.encode())) == cur_episode:
                        mask[i, j] = 1
                        pose_future[i, j] = loads(self.txn.get(f'pose_{action_idx}'.encode()))
                        pose_future_vaild[i, j] = loads(self.txn.get(f'pose_vaild_{action_idx}'.encode()))

        return {
            'rgb_img': rgb_img,
            'pose_state': pose_state,
            'pose_state_vaild': pose_state_vaild,
            'pose_future': pose_future,
            'pose_future_vaild': pose_future_vaild,
            'mask': mask,
            'inst_token': inst_token,
        }

    def __len__(self):
        return self.end_step - self.start_step
    
if __name__ == '__main__':

    train_dataset = LMDBDataset_pose(
        lmdb_dir='/mnt/zhaofeng_ssd/Assembly101+hands/Assemblyhands_pose_benchmark/Assemblyhands_pose_episode/lmdb_data/test', 
        sequence_length=10,
        chunk_size=10,
        start_ratio = 0.0,
        end_ratio = 1.0,
        rgb_res=(480,636)
    )

    data_item = train_dataset[0]
    # print(data_item)

    rgb_img = data_item['rgb_img']
    pose_state = data_item['pose_state']
    pose_state_vaild = data_item['pose_state_vaild']
    pose_future = data_item['pose_future']
    pose_future_vaild = data_item['pose_future_vaild']
    inst_token = data_item['inst_token']
    mask = data_item['mask']

    # print(rgb_img.shape)
    # print(pose_state.shape)
    # print(pose_state_vaild.shape)
    # print(pose_future.shape)
    # print(pose_future_vaild.shape)
    # print(inst_token.shape)
    # print(mask.shape)

    # print('=====')
    # print(pose_state[0])
    # print(pose_state_vaild[0])
    # print('=====')
    # print(pose_future[0,0])
    # print(pose_future_vaild[0,0])


    # print('=====')
    # data_item = train_dataset[1]
    # pose_state = data_item['pose_state']
    # print(pose_state[0])
    # print(pose_state_vaild[0])

    # print(pose_future[0,0] - pose_state[0])
    # print(inst_token.shape)
