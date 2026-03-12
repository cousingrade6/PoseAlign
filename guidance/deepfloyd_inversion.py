from __future__ import annotations
from typing import Callable
from diffusers import DiffusionPipeline
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np


T = torch.Tensor
InversionCallback = Callable[[DiffusionPipeline, int, T, dict[str, T]], dict[str, T]]


def _encode_image(image, device: torch.device, dtype: torch.dtype) -> T:
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image).to(device=device, dtype=dtype) / 255.
        image = image.permute(2, 0, 1).unsqueeze(0)
    image = image * 2.0 - 1.0
    return F.interpolate(
            image, (64, 64), mode="bilinear", align_corners=False
        )


def _get_noise_pred(model: DiffusionPipeline, latent: T, t: T, text_embeds: T, guidance_scale: float):
    latents_input = torch.cat([latent] * 2)
    noise_pred = model.unet(latents_input, t, text_embeds)["sample"]
    noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
    return noise_pred


def _ddim_loop(model: DiffusionPipeline, z0, prompt, guidance_scale) -> T:
    bs = z0.shape[0]
    all_latent = [z0.unsqueeze(1)]
    prompt_embeds, negative_embeds = model.encode_prompt(prompt)
    negative_embeds = torch.concat([negative_embeds] * bs)
    prompt_embeds = torch.concat([prompt_embeds] * bs)
    latent = z0.clone().detach().half()
    for i in tqdm(range(model.scheduler.num_inference_steps)):
        t = model.scheduler.timesteps[len(model.scheduler.timesteps) - i - 1]
        noise_pred = _get_noise_pred(model, latent, t, torch.concat([negative_embeds, prompt_embeds]), guidance_scale)
        latent = model.scheduler.step(
                noise_pred, t, latent, return_dict=False
            )[0]
        all_latent.append(latent.unsqueeze(1))
    return torch.cat(all_latent, dim=1).flip(1)


@torch.no_grad()
def ddim_inversion(model: DiffusionPipeline, x0, prompt: str, num_inference_steps: int, guidance_scale,) -> T:
    z0 = _encode_image(x0, device=model.device, dtype=model.dtype)
    model.scheduler.set_timesteps(num_inference_steps, device=z0.device)
    zs = _ddim_loop(model, z0, prompt, guidance_scale)
    return zs
