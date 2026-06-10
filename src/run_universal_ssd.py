# 文件名: run_universal_ssd.py
import os
os.environ["HF_HUB_OFFLINE"] = "1" 

import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from diffusers import StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from tqdm import tqdm
import open_clip
from torchmetrics.image.lpip import _LPIPS as LPIPS
import gsplat
from gsplat.strategy import DefaultStrategy
import argparse
import warnings

warnings.filterwarnings('ignore')

def get_spherical_camera(elevation_deg, azimuth_deg, radius):
    elevation = math.radians(elevation_deg)
    azimuth = math.radians(azimuth_deg)
    x = radius * math.cos(elevation) * math.sin(azimuth)
    y = radius * math.sin(elevation)
    z = radius * math.cos(elevation) * math.cos(azimuth)
    camera_pos = torch.tensor([x, y, z], dtype=torch.float32).cuda()
    
    target = torch.tensor([0., 0., 0.], dtype=torch.float32).cuda()
    up_guide = torch.tensor([0., 1., 0.], dtype=torch.float32).cuda()
    
    forward = F.normalize(target - camera_pos, dim=0) 
    right = F.normalize(torch.linalg.cross(forward, up_guide), dim=0) 
    down = F.normalize(torch.linalg.cross(forward, right), dim=0) 
    
    R = torch.stack([right, down, forward], dim=1) 
    viewmat = torch.eye(4, dtype=torch.float32).cuda()
    viewmat[:3, :3] = R.T
    viewmat[:3, 3] = -R.T @ camera_pos
    return viewmat, camera_pos

class GaussianSplatting(nn.Module):
    def __init__(self, num_points=5000):
        super().__init__()
        phi = torch.acos(1 - 2 * torch.rand(num_points))
        theta = 2 * math.pi * torch.rand(num_points)
        r = 0.5 * torch.rand(num_points)**(1/3)
        x = r * torch.sin(phi) * torch.cos(theta)
        y = r * torch.sin(phi) * torch.sin(theta)
        z = r * torch.cos(phi)
        sphere_means = torch.stack([x,y,z], dim=1).float()
        
        self.splats = nn.ParameterDict({
            "means": nn.Parameter(sphere_means),
            "scales": nn.Parameter(torch.ones(num_points, 3, dtype=torch.float32) * -3.0),
            "quats": nn.Parameter(torch.randn(num_points, 4, dtype=torch.float32)),
            "opacities": nn.Parameter(torch.zeros(num_points, dtype=torch.float32)),
            "sh0": nn.Parameter(torch.zeros(num_points, 1, 3, dtype=torch.float32))
        })

    def render(self, viewmat, K, camera_pos, width=512, height=512, bg_color=None):
        quats = self.splats["quats"] / self.splats["quats"].norm(dim=-1, keepdim=True)
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])
        colors = torch.sigmoid(self.splats["sh0"][:, 0, :])
        
        render_colors, render_alphas, info = gsplat.rasterization(
            means=self.splats["means"], quats=quats, scales=scales,
            opacities=opacities, colors=colors, viewmats=viewmat[None],
            Ks=K[None], width=width, height=height, packed=False
        )
        if bg_color is None:
            bg_color = torch.rand(3, device=render_colors.device)
        image = render_colors[0] + (1.0 - render_alphas[0]) * bg_color
        return image.clamp(0,1), info

    def save_ply(self, path):
        opacs_sig = torch.sigmoid(self.splats["opacities"]).detach().cpu()
        mask = opacs_sig > 0.5 
        
        xyz = self.splats["means"][mask].detach().cpu().numpy()
        valid_mask = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) < 10.0)
        xyz = xyz[valid_mask]
        
        xyz[:, 1] = -xyz[:, 1] 
        xyz[:, 2] = -xyz[:, 2] 
        normals = np.zeros_like(xyz)
        
        colors = torch.sigmoid(self.splats["sh0"][mask, 0, :]).detach().cpu().numpy()[valid_mask]
        f_dc = (colors - 0.5) / 0.282095
        opacities = opacs_sig[mask].numpy()[valid_mask].reshape(-1, 1)
        scales = self.splats["scales"][mask].detach().cpu().numpy()[valid_mask]
        rots = self.splats["quats"][mask].detach().cpu().numpy()[valid_mask]
        
        dtype_full = [(attr, 'f4') for attr in 
                      ['x', 'y', 'z', 'nx', 'ny', 'nz', 
                       'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 
                       'scale_0', 'scale_1', 'scale_2', 
                       'rot_0', 'rot_1', 'rot_2', 'rot_3']]
        
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, opacities, scales, rots), axis=1)
        elements[:] = list(map(tuple, attributes))
        PlyData([PlyElement.describe(elements, 'vertex')]).write(path)

class AdaptivePrior:
    def __init__(self, use_lora=True):
        self.pipe = StableDiffusionPipeline.from_pretrained("/home/liwei/myshare/sd-2-1-base", torch_dtype=torch.float16).to("cuda")
        self.unet = self.pipe.unet
        if use_lora:
            lora_config = LoraConfig(r=16, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
            self.unet = get_peft_model(self.unet, lora_config)
        self.scheduler = self.pipe.scheduler
        self.text_encoder = self.pipe.text_encoder
        self.tokenizer = self.pipe.tokenizer
        self.vae = self.pipe.vae

def adapt_loss(prior, images, dir_prompts):
    norm_images = [(img * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).half() for img in images]
    latents = torch.cat([prior.vae.encode(img).latent_dist.mode() for img in norm_images])
    latents = latents * prior.vae.config.scaling_factor
    
    input_ids = prior.tokenizer(dir_prompts, padding="max_length", return_tensors="pt", truncation=True, max_length=prior.tokenizer.model_max_length).input_ids.to("cuda")
    with torch.no_grad():
        text_emb = prior.text_encoder(input_ids)[0]
        
    t = torch.randint(0, prior.scheduler.config.num_train_timesteps, (len(images),), device="cuda").long()
    noise = torch.randn_like(latents)
    noisy_latents = prior.scheduler.add_noise(latents, noise, t)
    pred_noise = prior.unet(noisy_latents, t, encoder_hidden_states=text_emb).sample
    return F.mse_loss(pred_noise, noise)

def compute_metrics(renders, prompt):
    clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    clip_model.cuda()
    text_token = open_clip.tokenize([prompt]).cuda()
    
    with torch.no_grad():
        text_feat = clip_model.encode_text(text_token)
        image_feats = []
        for r in renders:
            img_pil = Image.fromarray((r * 255).astype(np.uint8))
            img_tensor = preprocess(img_pil).unsqueeze(0).cuda()
            image_feats.append(clip_model.encode_image(img_tensor))
            
    clip_score = torch.mean(torch.stack([torch.cosine_similarity(text_feat, img_feat) for img_feat in image_feats]))
    
    lpips = LPIPS(net='vgg').cuda()
    lpips_scores = []
    with torch.no_grad():
        for i in range(len(renders) - 1):
            img1 = torch.from_numpy(renders[i]).permute(2, 0, 1).unsqueeze(0).cuda().float()
            img2 = torch.from_numpy(renders[i+1]).permute(2, 0, 1).unsqueeze(0).cuda().float()
            lpips_scores.append(lpips(img1, img2))
            
    lpips_avg = torch.mean(torch.stack(lpips_scores))
    return clip_score.item(), lpips_avg.item()

def get_view_prompt(azimuth, elevation, args):
    az_mod = azimuth % 360
    
    # [核心修复] 大幅扩张背面(无脸区)的角度范围！
    # 原本是 135~225，现在扩张为 110~250，彻底斩断在侧后方画眼睛的可能性。
    if az_mod < 45 or az_mod > 315: 
        return f"{args.prompt}, {args.front_prompt}"
    elif 45 <= az_mod <= 110: 
        return f"{args.prompt}, {args.right_prompt}"
    elif 110 < az_mod < 250: 
        return f"{args.prompt}, {args.back_prompt}"
    else: 
        return f"{args.prompt}, {args.left_prompt}"

def run_experiment(args):
    print(f"\n{'='*50}")
    mode_str = "STATIC PRIOR BASELINE" if args.baseline else "SYMBIOTIC SCORE DISTILLATION (SSD)"
    print(f"🚀 Running EXP | {args.obj_name.upper()} | {mode_str}")
    print(f"📝 Prompt: {args.prompt}")
    print(f"{'='*50}")
    
    prior = AdaptivePrior(use_lora=not args.baseline)
    prior.pipe.set_progress_bar_config(disable=True)
    
    gaussian = GaussianSplatting(num_points=5000).cuda()
    
    opt_means = optim.AdamW([gaussian.splats["means"]], lr=1.6e-3)
    opt_sh0 = optim.AdamW([gaussian.splats["sh0"]], lr=0.025)
    opt_scales = optim.AdamW([gaussian.splats["scales"]], lr=5.0e-3)
    opt_quats = optim.AdamW([gaussian.splats["quats"]], lr=1.0e-3)
    opt_opacities = optim.AdamW([gaussian.splats["opacities"]], lr=0.05)
    optimizers_dict = { "means": opt_means, "scales": opt_scales, "quats": opt_quats, "opacities": opt_opacities, "sh0": opt_sh0 }
    
    if not args.baseline:
        opt_lora = optim.Adam(prior.unet.parameters(), lr=1.0e-5)
    
    densify_strategy = DefaultStrategy(
        refine_start_iter=500, 
        refine_every=100, 
        refine_stop_iter=3000, 
        grow_grad2d=0.0005
    )
    densify_strategy.check_sanity(gaussian.splats, optimizers_dict)
    strategy_state = densify_strategy.initialize_state()
    
    K = torch.tensor([[300., 0., 256.], [0., 300., 256.], [0., 0., 1.]], dtype=torch.float32).cuda()
    
    uncond_input = prior.tokenizer(args.neg_prompt, padding="max_length", max_length=prior.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to("cuda")
    
    with torch.no_grad():
        uncond_embeddings = prior.text_encoder(uncond_input)[0]

    steps = 5000
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    
    for step in tqdm(range(steps), desc=f"Optimizing ({'Baseline' if args.baseline else 'SSD'})"):
        azimuth = np.random.uniform(0, 360)
        elevation = np.random.uniform(5, 45)
        radius = np.random.uniform(2.8, 3.2) 
        
        viewmat, camera_pos = get_spherical_camera(elevation, azimuth, radius)
        dir_prompt = get_view_prompt(azimuth, elevation, args)
            
        bg_color = torch.rand(3, device="cuda")
        img, info = gaussian.render(viewmat, K, camera_pos, bg_color=bg_color)
        
        img_norm = img * 2.0 - 1.0
        latents = prior.vae.encode(img_norm.permute(2, 0, 1).unsqueeze(0).half()).latent_dist.mode()
        latents = latents * prior.vae.config.scaling_factor
        
        progress = step / steps
        max_t = int(980 - progress * 800)
        min_t = int(20 + progress * 50)
        t = torch.randint(min_t, max_t, (1,), device="cuda").long()
        
        noise = torch.randn_like(latents)
        noisy_latents = prior.scheduler.add_noise(latents, noise, t)
        
        text_input = prior.tokenizer(dir_prompt, padding="max_length", max_length=prior.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to("cuda")
        
        with torch.no_grad():
            text_embeddings = prior.text_encoder(text_input)[0]
            emb_batch = torch.cat([text_embeddings, uncond_embeddings])
        
        with torch.no_grad():
            noise_pred = prior.unet(torch.cat([noisy_latents, noisy_latents]), torch.cat([t, t]), encoder_hidden_states=emb_batch).sample
            
        noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)
        
        pred_noise = noise_pred_uncond + 10.0 * (noise_pred_text - noise_pred_uncond)
        
        w = (1 - prior.scheduler.alphas_cumprod[t]).to("cuda")
        grad = w * (pred_noise - noise) * 0.05
        
        target = (latents - grad).detach().to(latents.dtype)
        loss_sds = 0.5 * F.mse_loss(latents, target, reduction="sum") / latents.shape[0]
        
        opacs = torch.sigmoid(gaussian.splats["opacities"])
        reg_weight = min(1.0, step / 2000.0) 
        
        scales_exp = torch.exp(gaussian.splats["scales"])
        loss_scale = torch.mean(scales_exp) * 0.01 * reg_weight
        loss_opacity_entropy = torch.mean(opacs * (1.0 - opacs)) * 0.1 * reg_weight
        loss_center = torch.mean(torch.sum(gaussian.splats["means"]**2, dim=-1)) * 0.005 * reg_weight
        
        loss_total = loss_sds + loss_scale + loss_opacity_entropy + loss_center
        
        allow_densify = gaussian.splats["means"].shape[0] < 80000 
        
        if allow_densify: densify_strategy.step_pre_backward(gaussian.splats, optimizers_dict, strategy_state, step, info)
        for opt in optimizers_dict.values(): opt.zero_grad()
        loss_total.backward()
        
        if "radii" in info and info["radii"].dim() == 1: info["radii"] = info["radii"].unsqueeze(0)
        if "means2d" in info and info["means2d"].dim() == 2:
            orig_grad = info["means2d"].grad
            info["means2d"] = info["means2d"].unsqueeze(0)
            if orig_grad is not None: info["means2d"].grad = orig_grad.unsqueeze(0)
                
        if allow_densify: densify_strategy.step_post_backward(gaussian.splats, optimizers_dict, strategy_state, step, info)
        for opt in optimizers_dict.values(): opt.step()
        
        if not args.baseline and step > 1000 and step % 25 == 0:
            orthogonal_azimuths = [0, 90, 180, 270]
            images, dir_prompts_batch = [], []
            
            for base_az in orthogonal_azimuths: 
                az = base_az + np.random.uniform(-5, 5)
                el = np.random.uniform(15, 45)
                rv, rp = get_spherical_camera(el, az, radius=3.2)
                img, _ = gaussian.render(rv, K, rp, bg_color=torch.ones(3, device="cuda"))
                images.append(img)
                dir_prompts_batch.append(get_view_prompt(base_az, el, args))
                
            loss_adapt = adapt_loss(prior, images, dir_prompts_batch)
            opt_lora.zero_grad()
            loss_adapt.backward()
            opt_lora.step()

    end_time = time.time()
    wall_clock_mins = (end_time - start_time) / 60.0

    print("\n[Evaluating Metrics...]")
    renders = []
    for i in range(12):
        rv, rp = get_spherical_camera(0, i * 30.0, radius=3.2)
        render, _ = gaussian.render(rv, K, rp, bg_color=torch.tensor([1.,1.,1.], device="cuda"))
        renders.append(render.cpu().detach().numpy())
    
    clip_score, lpips_score = compute_metrics(renders, args.prompt)
    
    ply_name = f"output_{'Baseline' if args.baseline else 'SSD'}_{args.obj_name.capitalize()}.ply"
    gaussian.save_ply(ply_name)
    
    print(f"\n📊 --- [Result Report: {args.obj_name.upper()} ({'BASELINE' if args.baseline else 'SSD'})] ---")
    print(f"  * CLIP Score (↑): {clip_score:.3f}")
    print(f"  * LPIPS      (↓): {lpips_score:.3f}")
    print(f"  * Wall-time  (m): {wall_clock_mins:.1f} mins")
    print(f"  * Asset Saved To: {ply_name}")
    print(f"{'-'*50}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Symbiotic Score Distillation (SSD) - Universal Mode")
    parser.add_argument('--prompt', type=str, required=True, help="主提示词")
    parser.add_argument('--obj_name', type=str, required=True, help="物体简称 (用于保存的文件命名)")
    parser.add_argument('--baseline', action='store_true', help="开启则运行静态先验基线")
    
    parser.add_argument('--front_prompt', type=str, default="front view", help="正面视觉引导词")
    parser.add_argument('--right_prompt', type=str, default="right side view", help="右侧面视觉引导词")
    parser.add_argument('--back_prompt', type=str, default="back view, completely no face", help="背面视觉引导词")
    parser.add_argument('--left_prompt', type=str, default="left side view", help="左侧面视觉引导词")
    parser.add_argument('--neg_prompt', type=str, default="multiple faces, mutated, blurry, bad geometry, face on back", help="负面提示词")
    
    args = parser.parse_args()
    run_experiment(args)
