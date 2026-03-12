#https://github.com/threestudio-project/threestudio/blob/main/threestudio/models/guidance/deep_floyd_guidance.py

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import IFPipeline
from diffusers.utils.pil_utils import pt_to_pil
from tqdm import tqdm

class DeepFloydGuidance(nn.Module):
    def __init__(self, guidance_scale=None, device='cuda', t_range=[0.02, 0.98]):
        super().__init__()
        # Create model
        #torch.manual_seed(cfg.seed)
        self.device = device
        self.model_name = "/mnt/d/ckpts/DeepFloyd/IF-I-XL-v1.0"
        self.dtype = torch.float16
        self.variant="fp16"
        self.guidance_scale = guidance_scale

        self.pipe = IFPipeline.from_pretrained(
            self.model_name,
            variant=self.variant, 
            torch_dtype=self.dtype,
            #text_encoder=None,
            safety_checker=None,
            watermarker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(device)
        #self.pipe.enable_xformers_memory_efficient_attention()
        # if cfg.cpu_offload:
        #     self.pipe.enable_sequential_cpu_offload()
        #self.pipe.enable_attention_slicing(1)
        self.pipe.unet.to(memory_format=torch.channels_last)
        #p.requires_grad_(False)
        self.scheduler = self.pipe.scheduler
        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        self.min_step = 1
        self.max_step = 49
        self.alphas = self.scheduler.alphas_cumprod.to(
            self.device
        )

    @torch.cuda.amp.autocast(enabled=False)
    def forward_unet(self, latents, t, text_embeds):
        input_dtype = latents.dtype
        return self.pipe.unet(
            latents.to(self.dtype),
            t.to(self.dtype),
            text_embeds.to(self.dtype),
        ).sample.to(input_dtype)

    def SDS(
        self,
        rgb,
        text_embeds,
        **kwargs,
    ):
        batch_size = rgb.shape[0]
        rgb = rgb * 2.0 - 1.0  # scale to [-1, 1] to match the diffusion range
        latents = F.interpolate(
            rgb, (64, 64), mode="bilinear", align_corners=False
        )
        #we can potentially do this later
        # timestep ~ U(0.02, 0.98) to avoid very high/low noise level
        t = torch.randint(
            self.min_step,
            int((self.max_step + 1)),
            [batch_size],
            dtype=torch.long,
            device=self.device,
        )
        t = t * 20
        # predict the noise residual with unet, NO grad!
        with torch.no_grad():
            # add noise
            noise = torch.randn_like(latents)  # TODO: use torch generator
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            # pred noise
            latent_model_input = torch.cat([latents_noisy] * 2, dim=0)
            noise_pred = self.forward_unet(
                latent_model_input,
                torch.cat([t] * 2),
                text_embeds,
            )  # (B, 6, 64, 64)
        noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)
        noise_pred_text, _ = noise_pred_text.split(3, dim=1)
        noise_pred_uncond, _ = noise_pred_uncond.split(3, dim=1)
        noise_pred = noise_pred_text + self.guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
        w = (1 - self.alphas[t]).view(-1, 1, 1, 1)
        grad = w * (noise_pred - noise)
        grad = torch.nan_to_num(grad)
        target = (latents - grad).detach()
        # d(loss)/d(latents) = latents - target = latents - (latents - grad) = grad
        loss_sds = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size
        return {
            "loss_sds": loss_sds,
            "grad_norm": grad.norm(),
            "grad": grad,
        }
   
    def train_step(
        self, 
        pred_rgb, 
        prompt_embeds, 
        style_latents=None,
        grad_clamp=False
    ):
        batch_size = pred_rgb.shape[0]
        pred_rgb = pred_rgb * 2.0 - 1.0
        latents = F.interpolate(
            pred_rgb, (64, 64), mode='bilinear', align_corners=False
        )
            
        # timestep ~ U(0.02, 0.98) to avoid very high/low noise level
        i = torch.randint(self.min_step, self.max_step + 1, (batch_size,), dtype=torch.long, device=self.device)
        t = i * 20            
        # predict the noise residual with unet, NO grad!
        with torch.no_grad():
            noise = torch.randn_like(latents)
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            # [style_uncond, input_uncond, style_cond, input_cond]
            if style_latents is not None:
                tt = torch.cat([t] * 4)
                latent_model_input = torch.cat([style_latents[i+1], latents_noisy] * 2)
            else:
                tt = torch.cat([t] * 2)
                latent_model_input = torch.cat([latents_noisy] * 2)
                prompt_embeds = torch.cat([prompt_embeds[batch_size:2*batch_size], prompt_embeds[3*batch_size:]])
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            noise_pred = self.forward_unet(
                latent_model_input, 
                tt, 
                prompt_embeds
            )

        # perform guidance, [style_uncond, input_uncond, style_cond, input_cond]
        # _, noise_pred_uncond, _, noise_pred_text = noise_pred.chunk(4)
        if style_latents is not None:
            _, noise_pred_text, _, noise_pred_uncond = noise_pred.chunk(4)
        else:
            noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)
        noise_pred_uncond, _ = noise_pred_uncond.split(3, dim=1)
        noise_pred_text, _ = noise_pred_text.split(3, dim=1)
        noise_pred = noise_pred_text + self.guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
        
        # w(t), sigma_t^2
        w = (1 - self.alphas[t]).view(-1, 1, 1, 1)
        grad = w * (noise_pred - noise)
        grad = torch.nan_to_num(grad)
        if grad_clamp:
            grad = grad.clamp(-1, 1)
        target = (latents - grad).detach()
        loss_sds = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size

        return {
            "loss_sds": loss_sds,
            "grad_norm": grad.norm(),
            "grad": grad,
        }

    def train_step_v3(
        self, 
        pred_rgb, 
        prompt_embeds, 
        prompt_num,
        grad_clamp=False
    ):
        '''
        pred_rgb.shape: [bs * prompt_num, 3, h, w]
        prompt_embeds.shape: [bs * prompt_num * 2, 77, 4096]
        '''
        batch_size = pred_rgb.shape[0] // prompt_num
        pred_rgb = pred_rgb * 2.0 - 1.0
        latents = F.interpolate(
            pred_rgb, (64, 64), mode='bilinear', align_corners=False
        )
        src_latents = latents[:batch_size]
        opt_latents = latents[batch_size:]
            
        # timestep ~ U(0.02, 0.98) to avoid very high/low noise level
        i = torch.randint(self.min_step, self.max_step + 1, (batch_size,), dtype=torch.long, device=self.device)
        t = torch.cat([i * 20] * prompt_num)
        # predict the noise residual with unet, NO grad!
        with torch.no_grad():
            noise = torch.cat([torch.randn_like(src_latents)] * prompt_num)
            latents_noisy = self.scheduler.add_noise(
                latents, 
                noise, 
                torch.cat([t[:batch_size] // 20 // 2 * 20, t[batch_size:]])
            )     #[bs * n_prompts, 3, 64, 64]
            latents_noisy[:batch_size] = latents[:batch_size]
            # [style_uncond, input_uncond, style_cond, input_cond]
            latent_model_input = torch.cat([latents_noisy] * 2)
            noise_pred = self.forward_unet(
                latent_model_input, 
                torch.cat([t] * 2), 
                prompt_embeds
            )

        # perform guidance, [style_uncond, input_uncond, style_cond, input_cond]
        noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)
        noise_pred_text, noise_pred_uncond = noise_pred_text[batch_size:], noise_pred_uncond[batch_size:]
        noise_pred_uncond, _ = noise_pred_uncond.split(3, dim=1)
        noise_pred_text, _ = noise_pred_text.split(3, dim=1)
        noise_pred = noise_pred_text + self.guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
        
        # w(t), sigma_t^2
        w = (1 - self.alphas[t[batch_size:]]).view(-1, 1, 1, 1)
        grad = w * (noise_pred - noise[batch_size:])
        grad = torch.nan_to_num(grad)
        if grad_clamp:
            grad = grad.clamp(-1, 1)
        target = (opt_latents - grad).detach()
        # 重新分组为 [num_groups, group_size, C, H, W]
        num_groups = target.shape[0] // batch_size
        grouped_tensor1 = opt_latents.view(num_groups, batch_size, *opt_latents.shape[1:])
        grouped_tensor2 = target.view(num_groups, batch_size, *target.shape[1:])
        
        # 2. 计算每组内的 MSE（结果形状 [num_groups, C, H, W]）
        mse_per_group = F.mse_loss(grouped_tensor1, grouped_tensor2, reduction='none')
        mse_per_group = mse_per_group.sum(dim=1)  # 对 group_size 维度求平均
        
        # 3. 对每个组的 C、H、W 维度求平均
        final_mse = mse_per_group.sum(dim=[1, 2, 3])
        loss_sds = 0.5 * final_mse / batch_size

        return {
            "loss_sds": loss_sds,
            "grad_norm": grad.norm(),
            "grad": grad,
        }
   
    @torch.no_grad()
    def sample(
        self,
        prompt=None,
        prompt_embeds=None, 
        negative_prompt_embeds=None,
        num_inference_steps=50,
        guidance_scale=7.5,
        latents=None,
        style_latents=None,
        return_type="pt",
    ):
        if latents is None:
            latents = torch.randn([1, 3, 64, 64], device=self.device, dtype=self.dtype)
        else:
            latents = F.interpolate(
                latents, (64, 64), mode='bilinear', align_corners=False
            )
        
        if prompt is not None:
            prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(prompt)
            
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        
        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps
        
        pbar = tqdm(timesteps, desc="Sample")
        for i, t in enumerate(pbar):
            with torch.no_grad():
                if style_latents is not None:
                    latents[0] = style_latents[i+1]
                # expand the latents if we are doing classifier free guidance
                latent_model_input = torch.cat([latents] * 2)
                latent_model_input = self.scheduler.scale_model_input(
                    latent_model_input, t
                )
                # predict the noise residual
                noise_pred = self.forward_unet(
                    latent_model_input,
                    t,
                    prompt_embeds,
                )

                # perform guidance
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
                

            latents = self.scheduler.step(
                noise_pred, t, latents, return_dict=False
            )[0]

        # Offload all models
        # self.unet.to("cpu")
        self.pipe.maybe_free_model_hooks()
        if return_type == "pt":
            return latents
        else:
            return pt_to_pil(latents)
        
    @torch.no_grad()
    def sample_with_share_attention(
        self,
        prompt=None,
        prompt_embeds=None, 
        negative_prompt_embeds=None,
        num_inference_steps=50,
        guidance_scale=7.5,
        style_latents=None,
        num_views=4,
        num_prompts=3,
        return_type="PIL",
    ):
        latents = torch.randn([num_views * (num_prompts + 1), 3, 64, 64], device=self.device, dtype=self.dtype)
        
        if prompt is not None:
            prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(prompt)
            
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        
        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps
        
        pbar = tqdm(timesteps, desc="Sample")
        for i, t in enumerate(pbar):
            with torch.no_grad():
                latents[:num_views] = style_latents[:, i+1]
                # expand the latents if we are doing classifier free guidance
                latent_model_input = torch.cat([latents] * 2)
                latent_model_input = self.scheduler.scale_model_input(
                    latent_model_input, t
                )
                # predict the noise residual
                noise_pred = self.forward_unet(
                    latent_model_input,
                    t,
                    prompt_embeds,
                )

                # perform guidance
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
                

            latents = self.scheduler.step(
                noise_pred, t, latents, return_dict=False
            )[0]

        # Offload all models
        # self.unet.to("cpu")
        self.pipe.maybe_free_model_hooks()
        if return_type == "pt":
            return latents
        else:
            return pt_to_pil(latents)
        
    @torch.no_grad()
    def sample_with_share_attention_v3(
        self,
        input_latents,
        prompt=None,
        prompt_embeds=None, 
        negative_prompt_embeds=None,
        num_inference_steps=50,
        guidance_scale=7.5,
        return_type="PIL",
    ):
        input_latents =  F.interpolate(
            input_latents * 2.0 - 1.0, (64, 64), mode='bilinear', align_corners=False
        )
        latents = torch.randn_like(input_latents, device=self.device, dtype=self.dtype)
        
        if prompt is not None:
            prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(prompt)
            
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        
        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps
        
        pbar = tqdm(timesteps, desc="Sample")
        for i, timestep in enumerate(pbar):
            t = torch.stack([timestep] * input_latents.shape[0]).to(self.device)
            noise = torch.randn_like(input_latents[:4], device=self.device, dtype=self.dtype)
            t[0:4] = t[0:4] // 20 // 2 * 20
            with torch.no_grad():
                latents[:4] = self.scheduler.add_noise(input_latents[:4], noise, t[:4])
                # latents[:4] = input_latents[:4]
                # expand the latents if we are doing classifier free guidance
                latent_model_input = torch.cat([latents] * 2)
                # predict the noise residual
                noise_pred = self.forward_unet(
                    latent_model_input,
                    # torch.cat([t] * 2),
                    timestep,
                    prompt_embeds,
                )

                # perform guidance
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
                
            latents = self.scheduler.step(
                noise_pred, timestep, latents, return_dict=False
            )[0]

        # Offload all models
        # self.unet.to("cpu")
        self.pipe.maybe_free_model_hooks()
        if return_type == "pt":
            return latents
        else:
            return pt_to_pil(latents)
        
    def load_embeddings(self, embed_path, placeholder_token):
        """加载预训练的embedding"""
        if embed_path and os.path.exists(embed_path):
            learned_embeds = torch.load(embed_path, map_location="cpu")
            learned_embeds = learned_embeds.to(self.device, dtype=self.dtype)
            
            # 获取当前embedding层
            token_embeds = self.pipe.text_encoder.get_input_embeddings().weight.data
            
            tokenizer = self.pipe.tokenizer
            tokenizer.add_tokens([placeholder_token])
            placeholder_token_ids = tokenizer.convert_tokens_to_ids([placeholder_token])
            # 替换placeholder token的embedding
            with torch.no_grad():
                for i, token_id in enumerate(placeholder_token_ids):
                    if i < learned_embeds.shape[0]:
                        token_embeds[token_id] = learned_embeds[i]
        
            print("---------------- Embeddings loaded successfully! -------------------")
        else:
            raise FileNotFoundError(f"embeddings not found in {embed_path}")
        
   