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
        super(LMDBDataset_pose,self).__init__()

        self.sequence_length = sequence_length
        self.chunk_size = chunk_size

        ## witdth height
        self.rgb_img_height = rgb_res[0]
        self.rgb_img_weight = rgb_res[1]

        self.dummy_rgb_image = torch.zeros(sequence_length, 3, self.rgb_img_height, self.rgb_img_weight, dtype=torch.uint8)

        ### exo rgb and mask
        self.dummy_rgb_image_exo = torch.zeros(sequence_length + chunk_size, 3, 224, 224, dtype=torch.uint8)
        self.dummy_mask_exo = torch.zeros(sequence_length + chunk_size)
        ####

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
        

        # 第一步：预处理 - 建立所有episode的帧映射关系
        self.episode_info = self._build_episode_mapping(env)
        # 所有有效的episode ID列表（按顺序）
        self.episode_ids = sorted(list(self.episode_info.keys()))

        env.close()

        # print(self.episode_info)

    def _build_episode_mapping(self,env):
        """
        核心函数：遍历LMDB，构建每个episode对应的帧范围
        返回格式：{episode_id: {'start_idx': 起始帧索引, 'end_idx': 结束帧索引, 'inst': 指令文本}, ...}
        """
        episode_mapping = {}
        # env = lmdb.open(self.lmdb_dir, readonly=True, create=False, lock=False)
        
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
        # env.close()
        return episode_mapping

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

        ##### exo empty ############
        rgb_img_exo = self.dummy_rgb_image_exo.clone()
        mask_exo = self.dummy_mask_exo.clone()
        ############################
        
        ## 目前位于的episode
        cur_episode = loads(self.txn.get(f'cur_episode_{idx}'.encode()))
        

        # clip tokenize
        inst_str = loads(self.txn.get(f'inst_{cur_episode}'.encode()))
        inst_token = clip.tokenize(inst_str,truncate=True)[0] #超出77就截断


        ####################################################################
        ### exo video of this episode
        exo_video_tensor = loads(self.txn.get(f'paired_exo_videos_{cur_episode}'.encode()))

        # 左闭右开
        episode_start_idx = self.episode_info[cur_episode]['start_idx']
        episode_end_idx = self.episode_info[cur_episode]['end_idx'] + 1

        ego_idx_start = max(idx, episode_start_idx)
        ego_idx_end = min(idx + self.sequence_length + self.chunk_size, episode_end_idx)

        ###算相对比例
        if (episode_end_idx-episode_start_idx) !=0:
            start_ratio = (ego_idx_start - episode_start_idx) / (episode_end_idx-episode_start_idx)
            end_ratio = (ego_idx_end - episode_start_idx) / (episode_end_idx-episode_start_idx)
        else:
            start_ratio = 0.0
            end_ratio = 1.0

        ## 算映射到exo的起始终止帧（左闭右开）
        exo_start_frame_idx = round(len(exo_video_tensor) * start_ratio)
        exo_end_frame_idx = round(len(exo_video_tensor) * end_ratio)
        # 新增边界保护
        exo_start_frame_idx = max(0, exo_start_frame_idx)
        exo_end_frame_idx = min(len(exo_video_tensor), exo_end_frame_idx)

        ##得到裁剪的exo片段
        exo_video_tensor_clip = exo_video_tensor[exo_start_frame_idx:exo_end_frame_idx,...]

        # 放入dummy 修改 #######
        rgb_img_exo[0:min(len(exo_video_tensor_clip), len(rgb_img_exo))] = exo_video_tensor_clip[0:min(len(exo_video_tensor_clip), len(rgb_img_exo))]
        mask_exo[0:min(len(exo_video_tensor_clip), len(rgb_img_exo))] = 1
        
        # ### 放入dummy
        # rgb_img_exo[0:len(exo_video_tensor_clip)] = exo_video_tensor_clip
        # mask_exo[0:len(exo_video_tensor_clip)] = 1

        ####################################################################

        # 构建state pose和future pose
        for i in range(self.sequence_length):
            if loads(self.txn.get(f'cur_episode_{idx+i}'.encode())) == cur_episode:
                
                rgb_img[i] = decode_jpeg(loads(self.txn.get(f'frame_{idx+i}'.encode())))
                # print(type(rgb_img[i]))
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
            'rgb_img_exo': rgb_img_exo,
            'mask_exo': mask_exo
        }

    def __len__(self):
        return self.end_step - self.start_step
    
if __name__ == '__main__':

    train_dataset = LMDBDataset_pose(
        lmdb_dir="/mnt/zhaofeng_ssd/Assembly101+hands/Assemblyhands_pose_benchmark/Assemblyhands_pose_episode/lmdb_data_add_exo/test", 
        sequence_length=10,
        chunk_size=10,
        start_ratio = 0.0,
        end_ratio = 1.0,
        rgb_res=(480,636)
    )

    data_item = train_dataset[1110]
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
