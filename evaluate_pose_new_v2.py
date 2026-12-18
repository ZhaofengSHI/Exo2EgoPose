"""Code to evaluate Pose."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
import copy
from moviepy.editor import ImageSequenceClip
from accelerate import Accelerator
from datetime import timedelta
from accelerate.utils import InitProcessGroupKwargs, DistributedDataParallelKwargs
from dataset.PreProcess import PreProcess
import clip
from dataset.LMDBDataset_pose_add_exo import LMDBDataset_pose as LMDBdst_pose
from torch.utils.data import DataLoader, random_split
import torch
import models.ar.vision_transformer as vits
from dataset.LMDBDataset_pose_add_exo import DataPrefetcher as DataPrefetcher_pose
from datetime import datetime 
from tqdm import tqdm

# =============================================================================
# 指标计算函数 (保持你正确的版本)
# =============================================================================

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

# =============================================================================
# Test Loop
# =============================================================================

def test(acc, test_prefetcher, preprocessor, model, device, cfg):

    # 初始化日志
    test_log_txt_path = os.path.join(cfg['save_path'], 'test_results_new.txt')
    if acc.is_main_process:
        with open(test_log_txt_path, 'w', encoding='utf-8') as f:
            f.write(f"===== Testing Log Start | Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            f.write("="*80 + "\n")

    # 获取长度（注意：经过 accelerate prepare 后，dataset 长度在不同 GPU 上可能不同，这里仅用于显示）
    # prefetcher.loader 是被 accelerate 包装过的 DataLoader
    total_batches = len(test_prefetcher.loader)
    
    if acc.is_main_process:
        print(f"Total batches per GPU: {total_batches}")
        print('Begin Test...')
        # 初始化进度条
        pbar = tqdm(total=total_batches, desc="Evaluating", unit="batch")

    # 本地累加器
    total_mpjpe_sum = 0.0
    total_mpjpe_count = 0
    total_mpjve_sum = 0.0
    total_mpjve_count = 0

    batch, load_time = test_prefetcher.next()

    with torch.no_grad():
        while batch is not None:
            # 数据处理
            rgb_img = preprocessor.rgb_process(batch['rgb_img'])
            obs_mask = batch['mask'][..., 0] 
            pose_state = batch['pose_state']
            pose_state_vaild = batch['pose_state_vaild']
            pose_state_mask = pose_state_vaild.unsqueeze(-1)
            pose_state = pose_state * pose_state_mask
            pose_chunk_mask = batch['mask']

            # GT
            pose_future = batch['pose_future']
            pose_future_vaild = batch['pose_future_vaild']

            # Forward
            pred = model(
                rgb_img= rgb_img, 
                pose_state= pose_state, 
                language= batch['inst_token'], 
                attention_mask=obs_mask, 
            )

            pose_preds = pred['pose_preds']
            
            # Reshape
            # print(pose_preds.shape,pose_future.shape,pose_future_vaild.shape,pose_chunk_mask.shape)
            b, seq, chunk, keypoint_num, keypoint_dim = pose_preds.shape

            # pose_preds  = pose_preds[:,-1, ...]
            # pose_future = pose_future[:,-1, ...]
            # pose_future_vaild = pose_future_vaild[:,-1, ...]
            # pose_chunk_mask = pose_chunk_mask[:,-1, ...]

            # print(pose_preds.shape,pose_future.shape,pose_future_vaild.shape,pose_chunk_mask.shape)
            pose_preds = pose_preds.view(b*seq, chunk, keypoint_num, keypoint_dim)
            pose_future = pose_future.view(b*seq, chunk, keypoint_num, keypoint_dim)
            pose_future_vaild = pose_future_vaild.view(b*seq, chunk, keypoint_num)
            pose_chunk_mask = pose_chunk_mask.view(b*seq, chunk)

            # --- MPJPE 计算 ---
            batch_pe_sum, batch_pe_count = get_batch_mpjpe_stats(
                pose_preds, pose_future, pose_future_vaild, pose_chunk_mask
            )
            total_mpjpe_sum += batch_pe_sum
            total_mpjpe_count += batch_pe_count
            
            # --- MPJVE 计算 ---
            batch_ve_sum, batch_ve_count = get_batch_mpjve_stats(
                pose_preds, pose_future, pose_future_vaild, pose_chunk_mask
            )
            total_mpjve_sum += batch_ve_sum
            total_mpjve_count += batch_ve_count

            # 更新进度条
            if acc.is_main_process:
                pbar.update(1)

            batch, load_time = test_prefetcher.next()
    
    if acc.is_main_process:
        pbar.close()

    # ======================== 关键修正：DDP 数据汇总 ========================
    # 1. 把 sum 和 count 打包成 Tensor 放到 GPU 上
    metrics_tensor = torch.tensor([
        total_mpjpe_sum, total_mpjpe_count, 
        total_mpjve_sum, total_mpjve_count
    ], device=device)

    # 2. 使用 accelerate.reduce 进行跨卡求和
    # 这会把 GPU 0, 1, 2... 的值全加起来
    metrics_tensor = acc.reduce(metrics_tensor, reduction='sum')

    # 3. 计算最终平均值 (只在主进程输出)
    if acc.is_main_process:
        # 解包数据
        global_mpjpe_sum = metrics_tensor[0].item()
        global_mpjpe_count = metrics_tensor[1].item()
        global_mpjve_sum = metrics_tensor[2].item()
        global_mpjve_count = metrics_tensor[3].item()

        final_mpjpe = global_mpjpe_sum / global_mpjpe_count if global_mpjpe_count > 0 else 0.0
        final_mpjve = global_mpjve_sum / global_mpjve_count if global_mpjve_count > 0 else 0.0    

        print(f"\nFinal Results -> MPJPE: {final_mpjpe:.8f} | MPJVE: {final_mpjve:.8f}")

        # 写入日志
        text = 'Average MPJPE: {:.8f}, Average MPJVE: {:.8f}'.format(final_mpjpe, final_mpjve)
        log_line = f"[Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {text}\n"
        with open(test_log_txt_path, 'a', encoding='utf-8') as f:
            f.write(log_line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/configs_ah.json')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    cfg = json.load(open(args.config))
    
    init_pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=3600))
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    acc = Accelerator(
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        kwargs_handlers=[init_pg_kwargs, ddp_kwargs]
    )
    device = acc.device

    preprocessor = PreProcess(
        cfg['rgb_shape'], cfg['rgb_mean'], cfg['rgb_std'], device,
    )

    test_dataset = LMDBdst_pose(
        cfg['LMDB_path_test'], cfg['seq_len'], cfg['chunk_size'], cfg['rgb_res']
    )

    test_loader = DataLoader(
        test_dataset, 
        batch_size=cfg['bs_per_gpu_test'],
        num_workers=cfg['workers_per_gpu'],
        pin_memory=True, 
        shuffle=False,
        prefetch_factor=cfg['prefetch_factor'],
        persistent_workers=True,
    ) 

    # Load Models
    model_clip, _ = clip.load(cfg['clip_backbone'], device=device) 
    model_mae = vits.__dict__['vit_base'](patch_size=16, num_classes=0).to(device)
    # 加 map_location='cpu' 防止 OOM
    checkpoint = torch.load(cfg['mae_ckpt'], map_location='cpu')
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
        use_hand_rgb=False,
        n_layer=cfg['n_layer'],
        n_head=cfg['n_head'],
        n_inner=4*cfg['embed_dim'],
        activation_function=cfg['activation_function'],
        resid_pdrop=cfg['dropout'],
        attn_pdrop=cfg['dropout'],
        frozen_visual=cfg['frozen_visual'],
        frozen_text=cfg['frozen_text'],
        mode='test'
    ).to(device)

    # Load Weights
    if cfg['test_ckpt_path'] and len(cfg['test_ckpt_path']) > 0:
        model.load_state_dict(torch.load(cfg['test_ckpt_path'], map_location='cpu')['state_dict'], strict=False)
        acc.print('load ', cfg['test_ckpt_path'] )
    if os.path.isfile(cfg['save_path']+'AR_{}.pth'.format(cfg['load_epoch'])):
        state_dict = torch.load(cfg['save_path']+'AR_{}.pth'.format(cfg['load_epoch']), map_location='cpu')['state_dict'] 
        model.load_state_dict(state_dict, strict=False)
        acc.print('load ', cfg['save_path']+'AR_{}.pth'.format(cfg['load_epoch']))
        
    if cfg.get('compile_model', False):
        model = torch.compile(model)

    # ======================== 关键修正：Prepare 顺序 ========================
    # 必须把 test_loader 也放进去，accelerate 才会自动切分数据
    model, test_loader = acc.prepare(model, test_loader, device_placement=[True, False])
    model = model.eval()

    # 传给 Prefetcher 的是已经被 accelerate 包装过的 loader
    test_prefetcher = DataPrefetcher_pose(test_loader, device)

    test(acc, test_prefetcher, preprocessor, model, device, cfg)

if __name__ == "__main__":
    main()