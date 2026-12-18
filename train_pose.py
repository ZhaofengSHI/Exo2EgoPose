# modified from https://github.com/EDiRobotics/GR1-Training/blob/b0c0fdb52787521ee7c5856481154f58318a37bd/Main.py
import os
import math
import json
from time import time
from datetime import timedelta
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from transformers import get_cosine_schedule_with_warmup
# 原有的 imports...
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from torch.profiler import profile, record_function, ProfilerActivity, tensorboard_trace_handler
from torch.utils.tensorboard import SummaryWriter
import clip

from dataset.LMDBDataset_pose_add_exo import LMDBDataset_pose as LMDBdst_pose
from dataset.LMDBDataset_pose_add_exo import DataPrefetcher as DataPrefetcher_pose
from datetime import datetime  # 如需时间戳则加，不需要可省略
from dataset.PreProcess import PreProcess
import models.ar.vision_transformer as vits

# from models.ar.modeling_ar import AR
from models.ar.modeling_ar_debug_pose import AR ##优化版本

from loguru import logger
from utils import parser
import argparse

from tqdm import tqdm

import torch
import gc

def get_batch_mpjpe_stats(pred, target, valid_mask, chunk_mask, align_root=True, scale_factor=1000.0):
    pred = pred.clone()
    target = target.clone()
    
    if align_root:
        pred_r, target_r = pred[..., :21, :], target[..., :21, :]
        pred_r_root, target_r_root = pred_r[..., 20:21, :], target_r[..., 20:21, :]
        pred[..., :21, :] = pred_r - pred_r_root
        target[..., :21, :] = target_r - target_r_root

        pred_l, target_l = pred[..., 21:, :], target[..., 21:, :]
        pred_l_root, target_l_root = pred_l[..., 20:21, :], target_l[..., 20:21, :]
        pred[..., 21:, :] = pred_l - pred_l_root
        target[..., 21:, :] = target_l - target_l_root

    raw_errors = torch.norm(pred - target, p=2, dim=-1)
    final_mask = valid_mask * chunk_mask.unsqueeze(-1)
    
    sample_error_sum = (raw_errors * final_mask).sum(dim=(1, 2))
    sample_point_count = final_mask.sum(dim=(1, 2))
    
    sample_mpjpe = (sample_error_sum / (sample_point_count + 1e-8)) * scale_factor
    valid_sample_indices = sample_point_count > 0 
    
    if valid_sample_indices.sum() == 0:
        return 0.0, 0
    
    valid_mpjpe_values = sample_mpjpe[valid_sample_indices]
    return valid_mpjpe_values.sum().item(), valid_sample_indices.sum().item()


def get_batch_mpjve_stats(pred, target, valid_mask, chunk_mask, scale_factor=1000.0):
    pred_vel = pred[:, 1:] - pred[:, :-1]
    target_vel = target[:, 1:] - target[:, :-1]
    
    vel_errors = torch.norm(pred_vel - target_vel, p=2, dim=-1)
    
    combined_mask = valid_mask * chunk_mask.unsqueeze(-1)
    mask_t = combined_mask[:, :-1, :]
    mask_t_plus_1 = combined_mask[:, 1:, :]
    vel_mask = mask_t * mask_t_plus_1 
    
    sample_vel_sum = (vel_errors * vel_mask).sum(dim=(1, 2))
    sample_point_count = vel_mask.sum(dim=(1, 2))
    
    sample_mpjve = (sample_vel_sum / (sample_point_count + 1e-8)) * scale_factor
    valid_sample_indices = sample_point_count > 0
    
    if valid_sample_indices.sum() == 0:
        return 0.0, 0
    
    valid_mpjve_values = sample_mpjve[valid_sample_indices]
    return valid_mpjve_values.sum().item(), valid_sample_indices.sum().item()

def AsyncStep(self, closure=None):
    if self.gradient_state.sync_gradients:
        if self.scaler is not None:
            self.scaler.step(self.optimizer, closure)
            self.scaler.update()
        else:
            self.optimizer.step(closure)

def masked_loss_recon(pred, target, mask, skip_frame=0, loss_func=F.mse_loss):
    if skip_frame == 0:
        new_pred = pred
    else:
        new_pred = pred[:, :-skip_frame]
    new_target = target[:, skip_frame:]
    new_mask = mask[:, skip_frame:]

    data_shape, mask_shape = new_pred.shape, new_mask.shape
    loss = loss_func(new_pred, new_target, reduction='none')
    for _ in range(len(data_shape) - len(mask_shape)):
        new_mask = new_mask.unsqueeze(-1)
    
    loss = (loss*new_mask).sum() / (new_mask.sum() + 1e-8) / (math.prod(data_shape[len(mask_shape):]) + 1e-8 )

    return loss

def masked_exo_global(pred, target, mask, skip_frame=0, loss_func=F.mse_loss):
    if skip_frame == 0:
        new_pred = pred
    else:
        new_pred = pred[:, :-skip_frame]
    new_target = target[:, skip_frame:]
    new_mask = mask[:, skip_frame:]

    data_shape, mask_shape = new_pred.shape, new_mask.shape
    loss = loss_func(new_pred, new_target, reduction='none')
    for _ in range(len(data_shape) - len(mask_shape)):
        new_mask = new_mask.unsqueeze(-1)
    
    loss = (loss*new_mask).sum() / (new_mask.sum() + 1e-8) / (math.prod(data_shape[len(mask_shape):]) + 1e-8 )

    return loss

def masked_exo_local(pred, target, mask, skip_frame=0, loss_func=F.mse_loss):
    if skip_frame == 0:
        new_pred = pred
    else:
        new_pred = pred[:, :-skip_frame]
    new_target = target[:, skip_frame:]
    new_mask = mask[:, skip_frame:]

    data_shape, mask_shape = new_pred.shape, new_mask.shape
    loss = loss_func(new_pred, new_target, reduction='none')

    for _ in range(len(data_shape) - len(mask_shape)):
        new_mask = new_mask.unsqueeze(-1)
    
    loss = (loss*new_mask).sum() / (new_mask.sum() + 1e-8) / (math.prod(data_shape[len(mask_shape):]) + 1e-8 )

    return loss

def masked_loss_valid(pred, target, mask, skip_frame=0, loss_func=F.binary_cross_entropy_with_logits):
    if skip_frame == 0:
        new_pred = pred
    else:
        new_pred = pred[:, :-skip_frame]
    new_target = target[:, skip_frame:]
    new_mask = mask[:, skip_frame:]

    data_shape, mask_shape = new_pred.shape, new_mask.shape

    loss = loss_func(new_pred, new_target, reduction='none')
    for _ in range(len(data_shape) - len(mask_shape)):
        new_mask = new_mask.unsqueeze(-1)
    
    loss = (loss*new_mask).sum() / (new_mask.sum() + 1e-8) / (math.prod(data_shape[len(mask_shape):]) + 1e-8)

    return loss

def masked_loss_pose(pred, target, valid_mask, mask, skip_frame=0, loss_func=F.smooth_l1_loss):
    if skip_frame == 0:
        new_pred = pred
    else:
        new_pred = pred[:, :-skip_frame]
    new_target = target[:, skip_frame:]

    ### valid mask
    new_valid_mask = valid_mask[:, skip_frame:]
    new_valid_mask = new_valid_mask.unsqueeze(-1)

    # # gt pose 通过mask 过滤
    # new_target = new_target * new_valid_mask

    # seqence mask
    new_mask = mask[:, skip_frame:]

    data_shape, mask_shape = new_pred.shape, new_mask.shape
    loss = loss_func(new_pred, new_target, reduction='none')

    # loss 先通过valid过滤
    loss = loss * new_valid_mask

    for _ in range(len(data_shape) - len(mask_shape)):
        new_mask = new_mask.unsqueeze(-1)
    
    loss = (loss*new_mask).sum() / (new_mask.sum() + 1e-8) / (math.prod(data_shape[len(mask_shape):]) + 1e-8)

    return loss

def train(acc, train_prefetcher, val_prefetcher, preprocessor, model, optimizer, scheduler, device, cfg, step, writer=None):

    train_dataset_len = len(train_prefetcher.loader.dataset)
    val_dataset_len = len(val_prefetcher.loader.dataset)

    # eval_steps = 500 #10
    val_interval = cfg['eval_epoch']
    avg_reward = 0.0

   # ======================== 新增：初始化TXT日志文件（仅主进程） ========================
    train_log_txt_path = os.path.join(cfg['save_path'], 'train_logs.txt')
    # 新增val log路径
    val_log_txt_path = os.path.join(cfg['save_path'], 'val_logs.txt')
    
    if acc.is_main_process:
        # 清空训练日志
        with open(train_log_txt_path, 'w', encoding='utf-8') as f:
            f.write(f"===== Training Log Start | Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            f.write("="*80 + "\n")
        # 清空验证日志
        with open(val_log_txt_path, 'w', encoding='utf-8') as f:
            f.write(f"===== Validation Log Start | Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            f.write("="*80 + "\n")

    for epoch in range(cfg['num_epochs']):

        # 初始化 train eval loss
        log_loss = {
            'rgb_img': 0,
            'pose_joint': 0,
            'vaild_joint': 0,
            'exo_global':0,
            'exo_local':0,
            'total_loss':0,
        }

        for key in log_loss:
            log_loss[key] = torch.tensor(0).float().to(device)

        # init 训练信息
        cum_load_time = 0
        clock = time()
        batch_idx = 0
        batch, load_time = train_prefetcher.next()

        while batch is not None:
            with acc.accumulate(model):
                model.train()
                optimizer.zero_grad()

                # B, seq_len, C,H,W
                rgb_img = preprocessor.rgb_process(batch['rgb_img'])
                obs_mask = batch['mask'][..., 0] # B, seq_len
                pose_state = batch['pose_state']
                pose_state_vaild = batch['pose_state_vaild']

                ## add exo ###
                rgb_img_exo = preprocessor.rgb_process(batch['rgb_img_exo'])
                mask_exo = batch['mask_exo']
                #############

                pose_future = batch['pose_future']
                pose_future_vaild = batch['pose_future_vaild']

                pose_state_mask = pose_state_vaild.unsqueeze(-1)
                pose_state = pose_state * pose_state_mask

                # forward
                pred = model(
                    rgb_img=rgb_img, #  B, seq_len, C,H,W
                    pose_state=pose_state, # B, seq_len, 42, 3
                    language=batch['inst_token'], # B, 77
                    attention_mask=obs_mask, # B, seq_len
                    rgb_img_exo=rgb_img_exo,
                    mask_exo=mask_exo
                )

                # loss
                loss = {}

                loss['rgb_img'] = masked_loss_recon(pred['obs_preds'], pred['obs_targets'], obs_mask, cfg['skip_frame'], F.mse_loss)
                loss['vaild_joint'] = masked_loss_valid(pred['pose_valid_preds'], pose_future_vaild.float(), batch['mask'], 0, F.binary_cross_entropy_with_logits)
                loss['pose_joint'] = masked_loss_pose(pred['pose_preds'], pose_future, pose_future_vaild,  batch['mask'], 0, F.smooth_l1_loss)
                loss['exo_global'] = masked_exo_global(pred['global_exo_pred_embedding'], pred['global_exo_target_embedding'], obs_mask, 0, F.mse_loss)
                loss['exo_local'] = masked_exo_local(pred['local_exo_pred_embedding'], pred['local_exo_target_embedding'], pred['local_masks_exo'], 0, F.mse_loss)

                total_loss = cfg["recon_loss_ratio"]*loss['rgb_img'] + cfg["pose_valid_loss_ratio"]*loss['vaild_joint'] + cfg["pose_loss_ratio"]*loss['pose_joint'] + cfg["exo_global_ratio"] * loss['exo_global']+ cfg["exo_local_ratio"] * loss['exo_local']
                loss['total_loss'] = total_loss

                acc.backward(total_loss)
                optimizer.step(optimizer)
                for key in log_loss:
                    log_loss[key] += loss[key].detach() / cfg['print_steps']
                cum_load_time += load_time / cfg['print_steps']

            #  train print
            if batch_idx % cfg['print_steps'] == 0 and batch_idx != 0:
                for key in log_loss:
                    log_loss[key] = acc.gather_for_metrics(log_loss[key]).mean()
                # for key in eval_log_loss:
                #     eval_log_loss[key] = acc.gather_for_metrics(eval_log_loss[key]).mean()
                load_pecnt = torch.tensor(cum_load_time / (time()-clock)).to(device)
                load_pecnt = acc.gather_for_metrics(load_pecnt).mean()
                fps = (cfg['bs_per_gpu']*cfg['print_steps']*cfg['seq_len']) / (time()-clock)
                fps = acc.gather_for_metrics(torch.tensor(fps).to(device)).sum()

                text = 'Train Epoch: {} [{}/{} ({:.0f}%)] Reward: {:.5f} FPS:{:.5f} Load Pertentage:{:.5f} LR:{}'.format(
                    epoch,
                    batch_idx * cfg['bs_per_gpu'] * acc.num_processes,
                    train_dataset_len,
                    100. * batch_idx * cfg['bs_per_gpu'] * acc.num_processes / train_dataset_len,
                    avg_reward,
                    fps,
                    load_pecnt,
                    scheduler.get_last_lr()[0],
                )
                for key in log_loss:
                    text = text + ' {}_loss: {:.5f}'.format(key, log_loss[key])

                acc.print(text)

                if acc.is_main_process:
                    if writer is not None:
                        for key in log_loss:
                            writer.add_scalar(key+'_loss', log_loss[key], step)
                        # for key in eval_log_loss:
                        #     writer.add_scalar('eval_'+key+'_loss', eval_log_loss[key], step)
                        writer.add_scalar("reward", avg_reward, step)
                        writer.add_scalar("learning rate", scheduler.get_last_lr()[0], step)
                        writer.add_scalar("FPS", fps, step)
                        writer.add_scalar("loading time in total time", load_pecnt, step)
                    # 保存步骤信息也只在主进程中进行
                    with open(cfg['save_path']+'step.json', 'w') as json_file:
                        json.dump(step, json_file)

                    # ======================== 新增：写入TXT日志 ========================
                    # 训练log
                    log_line = f"[Step: {step}] [Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {text}\n"
                    with open(train_log_txt_path, 'a', encoding='utf-8') as f:
                        f.write(log_line)

                for key in log_loss:
                    log_loss[key] = torch.tensor(0).float().to(device)
                # for key in eval_log_loss:
                #     eval_log_loss[key] = torch.tensor(0).float().to(device)
                cum_load_time = 0
                clock = time()
                # if acc.is_main_process:
                #     print(batch_idx+1, optimizer.param_groups[0]['lr'])
                scheduler.step()

            batch_idx += 1
            step += 1
            batch, load_time = train_prefetcher.next()

        # ======================== 新增：每个epoch训练完成后执行validation ========================
        # 验证间隔（可在config中配置，默认每1个epoch验证一次）
        if epoch % val_interval == 0 and epoch >= 0:
            acc.print(f"\n===== Start Validation for Epoch {epoch} =====")
            with torch.no_grad():
                model.eval()

                # 验证损失累加器（变量名前缀改为val_，避免与训练冲突）
                val_loss_accumulator = {
                    'rgb_img': 0.0,
                    'pose_joint': 0.0,
                    'vaild_joint': 0.0,
                    'exo_global': 0.0,
                    'exo_local': 0.0,
                    'total': 0.0
                }

                ###########################
                val_metric_accumulator = {
                    'mpjpe_sum': 0.0,
                    'mpjpe_count': 0.0,
                    'mpjve_sum': 0.0,
                    'mpjve_count': 0.0,
                }
                ###########################

                val_batch_num = 0  # 替换val_batch_count，更清晰

                # 先统计验证集总batch数（可选，无则进度条显示已完成数）
                val_total_batches = len(val_prefetcher.loader) if hasattr(val_prefetcher, 'loader') else 0

                # 初始化进度条（仅主进程显示）
                if acc.is_main_process and val_total_batches > 0:
                    val_pbar = tqdm(total=val_total_batches, desc=f"Val Epoch {epoch}", unit="batch")
                elif acc.is_main_process:
                    val_pbar = tqdm(desc=f"Val Epoch {epoch}", unit="batch")  # 无总数量时的进度条

                # 正确获取第一个验证batch
                val_batch_data, val_batch_load_time = val_prefetcher.next()

                while val_batch_data is not None:  # 统一用val_batch_data表示验证集batch

                    # 验证集数据预处理（变量名添加val_前缀）
                    val_rgb_img = preprocessor.rgb_process(val_batch_data['rgb_img'])
                    val_obs_mask = val_batch_data['mask'][..., 0]
                    val_pose_state = val_batch_data['pose_state']
                    val_pose_state_vaild = val_batch_data['pose_state_vaild']
                    val_pose_future = val_batch_data['pose_future']
                    val_pose_future_vaild = val_batch_data['pose_future_vaild']
                    val_pose_state_mask = val_pose_state_vaild.unsqueeze(-1)
                    val_pose_state = val_pose_state * val_pose_state_mask

                    ## add val exo ###
                    val_rgb_img_exo = preprocessor.rgb_process(val_batch_data['rgb_img_exo'])
                    val_mask_exo = val_batch_data['mask_exo']

                    # 验证集前向传播（变量名添加val_）
                    val_pred_output = model(
                        rgb_img=val_rgb_img,
                        pose_state=val_pose_state,
                        language=val_batch_data['inst_token'],
                        attention_mask=val_obs_mask,
                        rgb_img_exo=val_rgb_img_exo,
                        mask_exo=val_mask_exo
                    )
                    
                    #################################
                    # GT
                    m_val_pose_future = val_pose_future
                    m_val_pose_future_vaild = val_pose_future_vaild

                    ## mask
                    m_val_pose_chunk_mask = val_batch_data['mask']

                    ##pred
                    m_val_pose_pred = val_pred_output['pose_preds']

                    b, seq, chunk, keypoint_num, keypoint_dim = m_val_pose_pred.shape
                    m_val_pose_pred = m_val_pose_pred.view(b*seq, chunk, keypoint_num, keypoint_dim)
                    m_val_pose_future = m_val_pose_future.view(b*seq, chunk, keypoint_num, keypoint_dim)
                    m_val_pose_future_vaild = m_val_pose_future_vaild.view(b*seq, chunk, keypoint_num)
                    m_val_pose_chunk_mask = m_val_pose_chunk_mask.view(b*seq, chunk)

                    val_metrics = {}
                    # --- MPJPE 计算 ---
                    batch_pe_sum, batch_pe_count = get_batch_mpjpe_stats(
                        m_val_pose_pred, m_val_pose_future, m_val_pose_future_vaild, m_val_pose_chunk_mask
                    )

                    # --- MPJVE 计算 ---
                    batch_ve_sum, batch_ve_count = get_batch_mpjve_stats(
                        m_val_pose_pred, m_val_pose_future, m_val_pose_future_vaild, m_val_pose_chunk_mask
                    )

                    # 【只改这里】转成 tensor 再 gather
                    batch_pe_sum_t = torch.tensor(batch_pe_sum, device=device)
                    batch_pe_cnt_t = torch.tensor(batch_pe_count, device=device)
                    batch_ve_sum_t = torch.tensor(batch_ve_sum, device=device)
                    batch_ve_cnt_t = torch.tensor(batch_ve_count, device=device)

                    val_metrics['mpjpe_sum']   = acc.gather_for_metrics(batch_pe_sum_t).sum().item()
                    val_metrics['mpjpe_count'] = acc.gather_for_metrics(batch_pe_cnt_t).sum().item()
                    val_metrics['mpjve_sum']   = acc.gather_for_metrics(batch_ve_sum_t).sum().item()
                    val_metrics['mpjve_count'] = acc.gather_for_metrics(batch_ve_cnt_t).sum().item()

                    # 累加
                    for metric_key in val_metrics.keys():
                        val_metric_accumulator[metric_key] += val_metrics[metric_key]

                    ###############################

                    # 计算验证损失（变量名全替换为val_开头）
                    val_batch_loss = {}
                    val_batch_loss['rgb_img'] = masked_loss_recon(
                        val_pred_output['obs_preds'],
                        val_pred_output['obs_targets'],
                        val_obs_mask,
                        cfg['skip_frame'],
                        F.mse_loss
                    )
                    val_batch_loss['vaild_joint'] = masked_loss_valid(
                        val_pred_output['pose_valid_preds'],
                        val_pose_future_vaild.float(),
                        val_batch_data['mask'],
                        0,
                        F.binary_cross_entropy_with_logits
                    )
                    val_batch_loss['pose_joint'] = masked_loss_pose(
                        val_pred_output['pose_preds'],
                        val_pose_future,
                        val_pose_future_vaild,
                        val_batch_data['mask'],
                        0,
                        F.smooth_l1_loss
                    )
                    val_batch_loss['exo_global'] = masked_exo_global(
                        val_pred_output['global_exo_pred_embedding'], 
                        val_pred_output['global_exo_target_embedding'], 
                        val_obs_mask,
                        0,
                        F.mse_loss
                        )
                    
                    val_batch_loss['exo_local'] = masked_exo_local(
                        val_pred_output['local_exo_pred_embedding'], 
                        val_pred_output['local_exo_target_embedding'], 
                        val_pred_output['local_masks_exo'],
                        0,
                        F.mse_loss
                        )

                    val_batch_loss['total'] = cfg["recon_loss_ratio"]*val_batch_loss['rgb_img'] + cfg["pose_valid_loss_ratio"]*val_batch_loss['vaild_joint'] + cfg["pose_loss_ratio"] * val_batch_loss['pose_joint'] + cfg["exo_global_ratio"] * val_batch_loss['exo_global'] + cfg["exo_local_ratio"] * val_batch_loss['exo_local']

                    # 累加验证损失（多卡聚合，变量名替换）
                    for loss_key in val_loss_accumulator.keys():
                        val_loss_accumulator[loss_key] += acc.gather_for_metrics(val_batch_loss[loss_key].detach()).mean().item()
                    val_batch_num += 1

                    # 更新进度条（仅主进程）
                    if acc.is_main_process:
                        val_pbar.update(1)
                        # 可选：在进度条显示当前batch的损失
                        val_pbar.set_postfix({
                            # 'rgb_img_loss': f"{val_batch_loss['rgb_img'].item():.5f}",
                            'total_loss': f"{val_batch_loss['total'].item():.5f}"
                        })

                    # 获取下一个验证batch
                    val_batch_data, val_batch_load_time = val_prefetcher.next()

                # 关闭进度条
                if acc.is_main_process:
                    val_pbar.close()

            # 计算验证集平均损失（变量名替换）
            if val_batch_num > 0:
                val_avg_loss_dict = {k: v / val_batch_num for k, v in val_loss_accumulator.items()}

                ##############
                val_avg_metric_dict = {k: v for k, v in val_metric_accumulator.items()}
                ###############

                # 构造验证日志文本（变量名替换）
                val_log_content = f'Val Epoch: {epoch} | '

                ################
                val_log_content += f"mean_mpjpe: {val_avg_metric_dict['mpjpe_sum'] / val_avg_metric_dict['mpjpe_count']:.5f} | "
                val_log_content += f"mean_mpjve: {val_avg_metric_dict['mpjve_sum'] / val_avg_metric_dict['mpjve_count']:.5f} | "
                ###############

                val_log_content += f"rgb_img_loss: {val_avg_loss_dict['rgb_img']:.5f} | "
                val_log_content += f"vaild_joint_loss: {val_avg_loss_dict['vaild_joint']:.5f} | "
                val_log_content += f"pose_joint_loss: {val_avg_loss_dict['pose_joint']:.5f} | "
                val_log_content += f"exo_global_loss: {val_avg_loss_dict['exo_global']:.5f} | "
                val_log_content += f"exo_local_loss: {val_avg_loss_dict['exo_local']:.5f} | "
                val_log_content += f"total_loss: {val_avg_loss_dict['total']:.5f}"


                acc.print(val_log_content)
                acc.print(f"===== End Validation for Epoch {epoch} =====\n")

                # 保存验证日志到TXT（仅主进程，变量名替换）
                if acc.is_main_process:
                    val_log_line = f"[Epoch: {epoch}] [Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {val_log_content}\n"
                    with open(val_log_txt_path, 'a', encoding='utf-8') as f:
                        f.write(val_log_line)

                    # 写入tensorboard（变量名替换）
                    if writer is not None:
                        for loss_key in val_avg_loss_dict.keys():
                            if loss_key != 'total':
                                writer.add_scalar(f'val_{loss_key}_loss', val_avg_loss_dict[loss_key], epoch)
                        writer.add_scalar('val_total_loss', val_avg_loss_dict['total'], epoch)

        ########验证完存ckpt###########
        if (epoch % cfg['save_epochs'] == 0) or (epoch == cfg['num_epochs']-1):

            ### 周期性存ckpt
            # in the 1st epoch, policy.ema has not been initialized. You may also load the wrong ckpt and modify the right one
            if epoch != 0:
                acc.wait_for_everyone()
                unwrapped_model = acc.unwrap_model(model)

                if acc.is_main_process:

                    if hasattr(unwrapped_model, '_orig_mod'):
                        state_dict = {k: v for k, v in unwrapped_model._orig_mod.state_dict().items()}
                    else:
                        state_dict = {k: v for k, v in unwrapped_model.state_dict().items()}
                    acc.save({'state_dict': state_dict}, cfg['save_path']+'AR_{}.pth'.format(epoch+cfg['load_epoch']))
        ########################

        torch.cuda.empty_cache()
        gc.collect()

        # 切回训练模式
        model.train()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/configs_ah.json')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    cfg = json.load(open(args.config))
    # The timeout here is 3600s to wait for other processes to finish the simulation
    init_pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=3600))
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    acc = Accelerator(
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        kwargs_handlers=[init_pg_kwargs, ddp_kwargs]
    )
    device = acc.device
    
    preprocessor = PreProcess(
        cfg['rgb_shape'],
        cfg['rgb_mean'],
        cfg['rgb_std'],
        device,
    )

    # train and val 数据集
    train_dataset = LMDBdst_pose(
        cfg['LMDB_path_train'], 
        cfg['seq_len'], 
        cfg['chunk_size'], 
        cfg['rgb_res']
    )

    print(len(train_dataset))

    val_dataset = LMDBdst_pose(
        cfg['LMDB_path_val'], 
        cfg['seq_len'], 
        cfg['chunk_size'], 
        cfg['rgb_res']
    )

    print(len(val_dataset))

    # dataloader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=cfg['bs_per_gpu'], # to be flattened in prefetcher  
        num_workers=cfg['workers_per_gpu'],
        pin_memory=False, # Accelerate data reading
        shuffle=True,
        prefetch_factor=cfg['prefetch_factor'],
        persistent_workers=True,
    ) 

    val_loader = DataLoader(
        val_dataset, 
        batch_size=cfg['bs_per_gpu_val'], # to be flattened in prefetcher
        num_workers=cfg['workers_per_gpu'],
        pin_memory=False, # Accelerate data reading
        shuffle=False,
        prefetch_factor=cfg['prefetch_factor'],
        persistent_workers=True,
    ) 

    # 载入预训练的clip和MAE
    model_clip, _ = clip.load(cfg['clip_backbone'], device=device) 
    model_mae = vits.__dict__['vit_base'](patch_size=16, num_classes=0).to(device)
    
    checkpoint = torch.load(cfg['mae_ckpt'])
    model_mae.load_state_dict(checkpoint['model'], strict=False)

    from models.ar.modeling_ar_debug_pose import AR

    model = AR(
        model_clip=model_clip,
        model_mae= model_mae,
        dino_dir = cfg['dino_dir'],
        rgb_shape=cfg['rgb_shape'],
        patch_size=cfg['patch_size'],
        keypoint_num = cfg['keypoint_num'],
        keypoint_dim = cfg['keypoint_dim'],
        # state_dim=cfg['state_dim'],
        # act_dim=cfg['act_dim'],
        hidden_size=cfg['embed_dim'],
        sequence_length=cfg['seq_len'],
        chunk_size=cfg['chunk_size'],
        training_target=['pose_pred', 'fwd_pred', 'global_exo_pred', 'local_exo_pred'],
        img_feat_dim=cfg['img_feat_dim'],
        patch_feat_dim=cfg['patch_feat_dim'],
        lang_feat_dim=cfg['lang_feat_dim'],
        resampler_params={
            'depth': cfg['resampler_depth'],
            'dim_head': cfg['resampler_dim_head'],
            'heads': cfg['resampler_heads'],
            'num_latents': cfg['resampler_num_latents'],
            'num_media_embeds': cfg['resampler_num_media_embeds'],
        },
        without_norm_pixel_loss=cfg['without_norm_pixel_loss'],
        use_hand_rgb=False, ###
        n_layer=cfg['n_layer'],
        n_head=cfg['n_head'],
        n_inner=4*cfg['embed_dim'],
        activation_function=cfg['activation_function'],
        # n_positions=cfg['n_positions'],
        resid_pdrop=cfg['dropout'],
        attn_pdrop=cfg['dropout'],
        frozen_visual=cfg['frozen_visual'],
        frozen_text=cfg['frozen_text'],
        # novel=cfg['novel'],
    ) .to(device)  # for fused optimizer

    # for k, v in model.named_parameters():
    #     if 'ada_modulator' in k:
    #         print(k)
    #         print(v)

    ## load pretrained weights
    if cfg['pretrained_ckpt_path'] and len(cfg['pretrained_ckpt_path']) > 0:
        missing_keys, unexpected_keys = model.load_state_dict(torch.load(cfg['pretrained_ckpt_path'])['state_dict'], strict=False)
        acc.print('load ', cfg['pretrained_ckpt_path'], '\nmissing ', missing_keys, '\nunexpected ', unexpected_keys)
    if os.path.isfile(cfg['save_path']+'AR_{}.pth'.format(cfg['load_epoch'])):
        state_dict = torch.load(cfg['save_path']+'AR_{}.pth'.format(cfg['load_epoch']), map_location='cpu')['state_dict'] 
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        acc.print('load ', cfg['save_path']+'AR_{}.pth'.format(cfg['load_epoch']), '\nmissing ', missing_keys, '\nunexpected ', unexpected_keys)
    if cfg['compile_model']:
        model = torch.compile(model)
    if os.path.isfile(cfg['save_path']+'step.json'):
        with open(cfg['save_path']+'step.json', 'r') as json_file:
            step = json.load(open(cfg['save_path']+'step.json'))
    else:
        step = 0

    # optim and schedular
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr_max'], weight_decay=cfg['weight_decay'], fused=True)
    total_prints_per_epoch = len(train_dataset) // (cfg['print_steps'] * cfg['bs_per_gpu'] * acc.num_processes)

    ##########################原来的scheduler##########################
    # scheduler = get_cosine_schedule_with_warmup(
    #     optimizer, 
    #     num_warmup_steps=cfg['num_warmup_epochs']*total_prints_per_epoch,
    #     num_training_steps=cfg['num_epochs']*total_prints_per_epoch,
    # )
    ##############################################################################

    num_warmup_steps = cfg['num_warmup_epochs']*total_prints_per_epoch
    num_training_steps = cfg['num_epochs']*total_prints_per_epoch

    # 1. 预热阶段 (Linear Warmup): 从极小值 -> lr_max
    # start_factor 是初始 lr 与 lr_max 的比例
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=1e-3, 
        end_factor=1.0, 
        total_iters=num_warmup_steps,
    )

    # 2. 衰减阶段 (Cosine Decay): 从 lr_max -> min_lr
    # T_max 是衰减阶段的总步数 (总步数 - 预热步数)
    cosine_scheduler = CosineAnnealingLR(
        optimizer, 
        T_max=num_training_steps-num_warmup_steps, 
        eta_min=cfg['lr_min'],
    )

    # 3. 串联两者
    scheduler = SequentialLR(
        optimizer, 
        schedulers=[warmup_scheduler, cosine_scheduler], 
        milestones=[num_warmup_steps]
    )

    ###############################

    # acc 打包
    model, optimizer, train_loader, val_loader = acc.prepare(
        model, 
        optimizer, 
        train_loader, 
        val_loader, 
        device_placement=[True, True, False, False],
    )

    optimizer.step = AsyncStep
    ## 提前读取
    train_prefetcher = DataPrefetcher_pose(train_loader, device)
    val_prefetcher = DataPrefetcher_pose(val_loader, device)

    # tensorboard 只在主进程中创建SummaryWriter
    writer = None
    if acc.is_main_process:
        from datetime import datetime
        current_time = datetime.now().strftime('%m-%d-%H-%M-%S')
        log_dir = os.path.join(cfg['save_path'] + 'logs', current_time)
        writer = SummaryWriter(log_dir)
        
    # Train
    train(acc, train_prefetcher, val_prefetcher, preprocessor, model, optimizer, scheduler, device, cfg, step, writer)
