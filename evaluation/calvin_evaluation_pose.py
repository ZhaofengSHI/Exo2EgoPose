# copied from 

# Copyright (2024) Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Class for evaluating GR-1 on Calvin Benchmark."""
import torch
import torchvision.transforms as T
import torch.nn.functional as F
import numpy as np
from einops import rearrange

import clip

# import models.ar.vision_transformer as vits
# from models.ar.modeling_ar import AR

from calvin.calvin_models.calvin_agent.models.calvin_base_model import CalvinBaseModel


class CalvinEvaluation_pose(CalvinBaseModel):
    def __init__(self,
                 policy,
                 variant,
                 preprocessor,
                 device
    ):
        """Constructor."""
        self.tokenizer = clip.tokenize
        self.seq_len = variant['seq_len']
        self.chunk_size = variant['chunk_size']
        self.test_chunk_size = variant['test_chunk_size']
        self.device = device

        # Preprocess
        self.preprocessor = preprocessor 
        self.policy = policy ##就是model

        # hyper
        self.pose_valid_thresh = 0.5
        self.rgb_shape = variant['rgb_shape']
        self.patch_size = variant['patch_size']

    def reset(self):
        """Reset function."""
        self.rgb_img_state_list = []
        self.pose_state_list = []
        self.pose_state_valid_list = []
        self.rollout_step_counter = 0

    def step(self, obs_rgb_img, obs_pose_state, obs_pose_valid, goal):

        """Step function."""
        # Language
        text = goal
        tokenized_text = self.tokenizer(text)
        
        # RGB
        obs_rgb_img = obs_rgb_img.squeeze(0).squeeze(0)
        self.rgb_img_state_list.append(obs_rgb_img)

        # Pose State
        obs_pose_state = obs_pose_state.squeeze(0).squeeze(0)
        obs_pose_valid = obs_pose_valid.squeeze(0).squeeze(0)

        self.pose_state_list.append(obs_pose_state)
        self.pose_state_valid_list.append(obs_pose_valid)

        # Buffer (上下文长度不超过seq len)
        buffer_len = len(self.rgb_img_state_list)
        if buffer_len > self.seq_len:
            self.rgb_img_state_list.pop(0)
            self.pose_state_list.pop(0)
            self.pose_state_valid_list.pop(0)
            assert len(self.rgb_img_state_list) == self.seq_len
            assert len(self.pose_state_list) == self.seq_len
            assert len(self.pose_state_valid_list) == self.seq_len
            buffer_len = len(self.rgb_img_state_list)

        # Static RGB
        c, h, w = obs_rgb_img.shape
        rgb_data = torch.zeros((1, self.seq_len, c, h, w))
        rgb_tensor = torch.stack(self.rgb_img_state_list, dim=0)  # (t, c, h, w)
        rgb_data[0, :buffer_len] = rgb_tensor

        ## pose state
        keypoint_num, keypoint_dim =  obs_pose_state.shape
        obs_pose_state_data = torch.zeros((1, self.seq_len, keypoint_num, keypoint_dim))
        obs_pose_valid_data = torch.zeros((1, self.seq_len, keypoint_num))

        obs_pose_state_tensor = torch.stack(self.pose_state_list, dim=0)
        obs_pose_valid_tensor = torch.stack(self.pose_state_valid_list, dim=0)

        obs_pose_state_data[0, :buffer_len] = obs_pose_state_tensor
        obs_pose_valid_data[0, :buffer_len] = obs_pose_valid_tensor

        # Attention mask
        attention_mask = torch.zeros(1, self.seq_len).long()
        attention_mask[0, :buffer_len] = 1
        
        # to device
        tokenized_text = tokenized_text.to(self.device)
        rgb_data = rgb_data.to(self.device)
        obs_pose_state_data = obs_pose_state_data.to(self.device)
        obs_pose_valid_data = obs_pose_valid_data.to(self.device)
        attention_mask = attention_mask.to(self.device)

        # pre_process
        rgb_data = self.preprocessor.rgb_process(rgb_data)
        obs_pose_state_data_processed = obs_pose_state_data * obs_pose_valid_data.unsqueeze(-1)

        # forward
        with torch.no_grad():
            pred = self.policy(
                rgb_img= rgb_data, #  B, seq_len, C,H,W
                pose_state= obs_pose_state_data_processed, # B, seq_len, 42, 3
                language= tokenized_text, # B, 77
                attention_mask=attention_mask, # B, seq_len
        )
        # prediction = {
        #     'obs_preds': obs_preds,
        #     'obs_targets': obs_targets,
        #     'pose_preds': pose_preds,
        #     'pose_valid_preds': pose_valid_preds
        # }
            
        ## pred pose
        pose_preds = pred['pose_preds']
        pose_preds = pose_preds.view(-1, self.chunk_size, keypoint_num, keypoint_dim)  # (t, chunk_size, keypoint_num, keypoint_dim))
        pose_preds = pose_preds[attention_mask.flatten() > 0]

        pose_valid_preds = pred['pose_valid_preds']
        pose_valid_preds = pose_valid_preds.view(-1, self.chunk_size, keypoint_num)  # (t, chunk_size, keypoint_num,))
        pose_valid_preds = pose_valid_preds[attention_mask.flatten() > 0]
        
        # use last pred
        pose_pred = pose_preds[-1, :self.test_chunk_size]
        pose_valid_pred = pose_valid_preds[-1, :self.test_chunk_size]

        # binary
        pose_valid_pred_binary = torch.where(pose_valid_pred > self.pose_valid_thresh, 1.0, 0.0)

        # detach
        pose_pred = pose_pred.detach().cpu()
        pose_valid_pred = pose_valid_pred.detach().cpu()
        pose_valid_pred_binary = pose_valid_pred_binary.detach().cpu()

        # self.rollout_step_counter += 1
        self.rollout_step_counter += 1

        # reconst visualization
        ps = self.patch_size
        pn = self.rgb_shape // ps
        obs_preds = rearrange(pred['obs_preds'], 'b s (hp wp) (p1 p2 c) -> b s c (hp p1) (wp p2)', hp=pn, wp=pn, p1=ps, p2=ps, c=3)
        obs_preds  = self.preprocessor.rgb_back_process(obs_preds)
        obs_preds = rearrange(obs_preds, 'b s c h w -> b s h w c')


        output = {
            'obs_preds': obs_preds.cpu().numpy(),
            'pose_pred': pose_pred,
            'pose_valid_pred': pose_valid_pred,
            'pose_valid_pred_binary': pose_valid_pred_binary,
        }

        return output








    #     output = {
    #         'obs_preds': obs_preds.cpu().numpy(),
    #         'obs_hand_preds': obs_hand_preds.cpu().numpy(),
    #         'action_pred': action_pred,
    #     }
    #     return output
