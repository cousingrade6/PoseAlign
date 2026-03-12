import clip
import kornia
import os
import pathlib
import pymeshlab
import torch
import torchvision
from torch.nn import CosineSimilarity
import yaml
import numpy as np
import nvdiffrast.torch as dr

from easydict import EasyDict

from NeuralJacobianFields import SourceMesh

from nvdiffmodeling.src import obj, mesh, render, texture

from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

try:
    from utilities.uv import get_uvmap
except ModuleNotFoundError:
    print("No module named 'utilities.uv'")

from utilities.video import Video
from utilities.helpers import create_scene
from utilities.camera import CameraBatch, get_camera_params
from utilities.resize_right import resize, cubic
from guidance.deepfloyd_sa import DeepFloydGuidance
from guidance import sa_dfhandler_v2 as sa_handler

################################################################################    
glctx = dr.RasterizeCudaContext()

tex_map = texture.create_trainable(np.random.uniform(size=[512]*2 + [3], low=0.0, high=1.0), [512]*2, True)
norm_map = texture.create_trainable(np.array([0, 0, 1]), [512]*2, True)
spec_map = texture.create_trainable(np.array([0, 0, 0]), [512]*2, True)


class Visualizer:
    def __init__(self, out_path: pathlib.Path, cfg: EasyDict, tb: SummaryWriter):
        self.out_path = out_path
        self.cfg = cfg
        self.tb = tb
        os.makedirs(self.out_path / "images", exist_ok=True)

    @torch.no_grad()
    def log_mesh(self, step: int, m: mesh.Mesh, cam_params: dict, video: Video, glctx, device):
        m = mesh.unit_size(m.eval(cam_params))
        img = render.render_mesh(
            glctx,
            m,
            cam_params["mvp"],
            cam_params["campos"],
            cam_params["lightpos"],
            self.cfg.log_light_power,
            self.cfg.log_res,
            1,
            background=torch.ones(1, self.cfg.log_res, self.cfg.log_res, 3, device=device),
        )
        video.ready_image(img)
        self.tb.add_mesh("predicted_mesh", vertices=m.v_pos.unsqueeze(0), faces=m.t_pos_idx.unsqueeze(0), global_step=step)

    def save_epoch(self, epoch: int, train_render: torch.Tensor):
        idx_list = torch.arange(5)

        grid = torchvision.utils.make_grid(train_render[idx_list])
        ndarr = (
            grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        )
        Image.fromarray(ndarr).save(self.out_path / "images" / f"current_image.png")
        Image.fromarray(ndarr).save(self.out_path / "images" / f"epoch_{epoch + 1}.png")


class Deformer:
    
    def __init__(self, cfg):
        self.cfg = EasyDict(cfg)
        self.device = torch.device("cuda")
                
        out_path_root = pathlib.Path(self.cfg["output_path"])
        out_path_root = out_path_root / self.cfg.style_object.split()[-1]
        out_path_root.mkdir(parents=True, exist_ok=True)
        with open(out_path_root / "config.yml", "w") as f:
            yaml.dump(self.cfg, f)
        print("Output directory", self.cfg.output_path)
        # misc dirs
        os.makedirs(out_path_root / "tmp", exist_ok=True)
        self.out_path_root = out_path_root
        self.output_paths = []
        self.tbs = []
        self.visulizers = []
        self.videos = []
        self.n_prompts = len(self.cfg.text_prompt)
        for p in self.cfg.text_prompt:
            output_path = out_path_root / p.split()[-1]
            self.output_paths.append(output_path)
            os.makedirs(output_path / "mesh_final", exist_ok=True)
            os.makedirs(output_path / "images", exist_ok=True)
            os.makedirs(output_path / "jacobians", exist_ok=True)
        
            tb = SummaryWriter(str(output_path / "logs"))
            self.tbs.append(tb)
            self.visulizers.append(Visualizer(output_path, self.cfg, tb))
            self.videos.append(Video(str(output_path)))
        self.log = 'v4 running: Image loss = {:.6f}, jacobian regulation loss = {:.6f}'
        self.start_epoch = 0
                    
        self.ms = pymeshlab.MeshSet()
        self.ms.load_new_mesh(self.cfg.mesh)
        
        self.batch_size = self.cfg.batch_size
        self.cams = torch.utils.data.DataLoader(
            CameraBatch(
                self.cfg.train_res,
                [self.cfg.dist_min, self.cfg.dist_max],
                [self.cfg.azim_min, self.cfg.azim_max],
                [self.cfg.elev_alpha, self.cfg.elev_beta, self.cfg.elev_max],
                [self.cfg.fov_min, self.cfg.fov_max],
                self.cfg.aug_loc,
                self.cfg.aug_light,
                self.cfg.aug_bkg,
                self.batch_size,
                rand_solid=True,
            ),
            self.batch_size,
            num_workers=0,
            pin_memory=True,
        )     
        self.cam_rot = 0.0
        
        self.load_mesh = None
        self.base_scene = None
        self.curr_meshes = [None] * self.n_prompts
        self.curr_verts = None  # [n_prompts, n_verts, 3]
        self.f_indicator_local = None
        self.prepare_mesh()
        
        self.clip_model, _ = clip.load("ViT-B/32", device=self.device)
        self.guidance = DeepFloydGuidance(guidance_scale=self.cfg.guidance_scale)      
        self.src_prompt = self.cfg.desc_prompt.format(self.cfg.style_object)  
        # self.text_prompt = [f"{p} {self.cfg.desc_prompt}" for p in self.cfg.text_prompt] 
        self.text_prompt = [self.cfg.desc_prompt.format(p) for p in self.cfg.text_prompt] 
        
        self.text_embeds = None
        self.encode_text()
        
        self.handler = sa_handler.Handler(self.guidance.pipe)
        sa_args = sa_handler.StyleAlignedArgs(
            share_group_norm=True, share_layer_norm=True, share_attention=True,
            adain_queries=True, adain_keys=False, adain_values=False,
            shared_score_shift=np.log(self.cfg.shared_score_shift), 
            shared_score_scale=self.cfg.shared_score_scale,)
        self.handler.register(sa_args)          

    @torch.cuda.amp.autocast(enabled=False)
    @torch.no_grad()
    def encode_text(self):
        print("Source style prompt:", self.src_prompt)
        print("Target text prompt:", self.text_prompt)  
        
        if self.cfg.do_inversion:
            for p in self.cfg.text_prompt:
                if p.endswith('>'):
                    self.guidance.load_embeddings(self.cfg.embed_path, p) 
             
        src_prompt_embeds, src_negative_prompt_embeds = self.guidance.pipe.encode_prompt(self.src_prompt)
        tgt_prompt_embeds, tgt_negative_prompt_embeds = self.guidance.pipe.encode_prompt(self.text_prompt)
        # [style_uncond * bs, input_uncond * bs, style_cond * bs, input_cond * bs]
        self.text_embeds = torch.cat([src_prompt_embeds, tgt_prompt_embeds, src_negative_prompt_embeds, tgt_negative_prompt_embeds])
        self.text_embeds = self.text_embeds.repeat_interleave(self.batch_size, dim=0)
        
        # clip embeds
        if self.clip_model is None:
            return
        clip_text_embeds = clip.tokenize(self.text_prompt).to(self.device)
        clip_text_embeds = self.clip_model.encode_text(clip_text_embeds).detach()
        self.clip_text_embeds = clip_text_embeds.clone() / clip_text_embeds.norm(dim=1, keepdim=True)
        self.clip_text_embeds = self.clip_text_embeds.repeat_interleave(self.batch_size, dim=0)
        self.clip_mean = torch.tensor([0.48154660, 0.45782750, 0.40821073], device=self.device)
        self.clip_std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device)
    
    def prepare_mesh(self):
        # mesh prep
        if self.cfg.retriangulate:
            self.ms.meshing_isotropic_explicit_remeshing()
        if not self.ms.current_mesh().has_wedge_tex_coord():
            self.ms.compute_texcoord_parametrization_triangle_trivial_per_wedge(textdim=10000)
        self.ms.save_current_mesh(str(self.out_path_root / "tmp" / "mesh.obj"))
        self.load_mesh = obj.load_obj(str(self.out_path_root / "tmp" / "mesh.obj"))
        self.load_mesh = mesh.unit_size(self.load_mesh)
        self.ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=self.load_mesh.v_pos.cpu().numpy(), 
                face_matrix=self.load_mesh.t_pos_idx.cpu().numpy()
                )
            )
        self.ms.save_current_mesh(str(self.out_path_root / "tmp" / "mesh.obj"), save_vertex_color=False)

        self.load_mesh = mesh.Mesh(
            material={"bsdf": self.cfg.bsdf, "kd": tex_map, "ks": spec_map, "normal": norm_map},
            base=self.load_mesh,
        )
        self.curr_verts = torch.stack([self.load_mesh.v_pos] * self.n_prompts, dim=0)
        
        self.src_mesh = SourceMesh.SourceMesh(0, str(self.out_path_root / "tmp" / "mesh.obj"), {}, 1, ttype=torch.float)
        self.src_mesh.load(); 
        self.src_mesh.to(self.device)
        
        # init and blur textures
        def _blur(tex):
            return kornia.filters.gaussian_blur2d(tex.permute(0, 3, 1, 2), (7, 7), (3, 3)).permute(0, 2, 3, 1).contiguous().detach()
        self.ready_kd = texture.Texture2D(_blur(self.load_mesh.material["kd"].data))
        self.ready_ks = texture.Texture2D(_blur(self.load_mesh.material["ks"].data))
        self.ready_nm = texture.Texture2D(_blur(self.load_mesh.material["normal"].data))
        self.kd_flat  = texture.Texture2D(torch.full_like(self.ready_kd.data, 0.5))        

        self.base_scene = create_scene([mesh.Mesh(
            self.load_mesh.v_pos, self.load_mesh.t_pos_idx, 
            material={
                "bsdf":     self.cfg.bsdf, 
                "kd":       self.kd_flat, 
                "ks":       self.ready_ks, 
                "normal":   self.ready_nm
            }, 
            base=self.load_mesh
        ).eval()], sz=512)
        self.base_scene = mesh.compute_tangents(mesh.auto_normals(self.base_scene))
            
    def compute_clip_loss(self, train_render):
        train_render = resize(train_render, out_shape=(224, 224), interp_method=cubic)
        # CLIP similarity losses
        image_embeds = self.clip_model.encode_image(
            (train_render[self.batch_size:] - self.clip_mean[None, :, None, None]) / self.clip_std[None, :, None, None]
        )
        norm_image_embeds = image_embeds.clone() / image_embeds.norm(dim=1, keepdim=True)
        
        clip_loss = -CosineSimilarity()(norm_image_embeds, self.clip_text_embeds)
        clip_loss = clip_loss.reshape(self.n_prompts, -1).mean(dim=1)
        return clip_loss
    
    def compute_vertex_density_penalty(self, vertices, k=5, threshold=0.05):
        """基于K近邻距离的顶点密度惩罚（抑制自相交）"""        
        # 快速近似计算（无需精确碰撞检测）
        dist_matrix = torch.cdist(vertices, vertices)
        topk_dist = torch.topk(dist_matrix, k=k+1, largest=False, dim=1).values  # [n, k+1]
        avg_dist = topk_dist[:, 1:].mean(dim=1)  # 排除自身距离
        
        # 惩罚距离过近的顶点
        penalty = torch.where(avg_dist < threshold, 
                            (threshold - avg_dist) / threshold, 
                            torch.zeros_like(avg_dist))
        return penalty.mean()     
    
    def jacobian_opt_loop(self):
        total_epochs = self.cfg.epochs_jac 
        if(total_epochs == 0):
            return
        
        with torch.no_grad():
            jacobians = self.src_mesh.jacobians_from_vertices(self.curr_verts)   #(n_prompts, nF, 3, 3)
            # jacobians = torch.cat([jacobians] * self.n_prompts)
        jacobians.requires_grad_(True)
        opt = torch.optim.Adam([jacobians], lr=self.cfg.lr_jac)
            
        loop_bar = tqdm(range(self.start_epoch, self.start_epoch + total_epochs))
        self.start_epoch = self.start_epoch + total_epochs + 1
        for epoch in loop_bar:
            # verts from jacobians
            self.curr_verts = self.src_mesh.vertices_from_jacobians(jacobians)
            # print(f"curr_verts.max()={self.curr_verts.max().item()}, curr_verts.min()={self.curr_verts.min().item()}")
            
            cam_batch = next(iter(self.cams))
            for k in cam_batch:
                cam_batch[k] = cam_batch[k].to(self.device)
            
            renderings = []
            renderings.append(render.render_mesh(
                glctx, 
                self.base_scene.eval(cam_batch), 
                cam_batch["mvp"], 
                cam_batch["campos"], 
                cam_batch["lightpos"], 
                self.cfg.light_power, 
                self.cfg.train_res, 
                spp=1, 
                num_layers=1, 
                msaa=False, 
                background=cam_batch['bkgs']
            ).permute(0, 3, 1, 2))
                
            for i in range(self.n_prompts):
                curr_mesh = mesh.Mesh(
                    self.curr_verts[i], self.load_mesh.t_pos_idx, 
                    material={
                        "bsdf":     self.cfg.bsdf, 
                        "kd":       self.kd_flat, 
                        "ks":       self.ready_ks, 
                        "normal":   self.ready_nm
                    }, 
                    base=self.load_mesh
                )
                self.curr_meshes[i] = curr_mesh
                scene = create_scene([curr_mesh.eval()], sz=512)
                scene = mesh.compute_tangents(mesh.auto_normals(scene))

                # tb mesh
                if (epoch + 1) % self.cfg.log_interval_im == 0 or epoch == 0:
                    cam_p = get_camera_params(
                        self.cfg.log_elev, 
                        self.cam_rot, 
                        self.cfg.log_dist, 
                        self.cfg.log_res, 
                        self.cfg.log_fov)
                    self.cam_rot += 1
                    self.visulizers[i].log_mesh(epoch, scene, cam_p, self.videos[i], glctx, self.device)

                # adapt dist
                if self.cfg.adapt_dist and epoch > 0:
                    with torch.no_grad():
                        vp = curr_mesh.v_pos
                        vp -= (vp.amin(0) + vp.amax(0)) / 2
                        mult = torch.cat([vp.amin(0), vp.amax(0)]).abs().amax().cpu()
                        self.cams.dataset.dist_min = self.cfg.dist_min * mult
                        self.cams.dataset.dist_max = self.cfg.dist_max * mult
                        self.cams.dataset.dist_fixed = self.cfg.dist_fixed * mult

                final_m = scene.eval(cam_batch)
                renderings.append(render.render_mesh(
                    glctx, 
                    final_m, 
                    cam_batch["mvp"], 
                    cam_batch["campos"], 
                    cam_batch["lightpos"], 
                    self.cfg.light_power, 
                    self.cfg.train_res, 
                    spp=1, 
                    num_layers=1, 
                    msaa=False, 
                    background=cam_batch['bkgs']
                    # background=torch.zeros(1, self.cfg.log_res, self.cfg.log_res, 3, device=self.device)
                ).permute(0, 3, 1, 2))

            train_r = torch.cat(renderings)
            
            for _ in range(self.cfg.accum_iter):
                rt = self.guidance.train_step_v3(
                    train_r, 
                    self.text_embeds, 
                    self.n_prompts + 1,
                )
                
                img_loss = rt["loss_sds"]
                jac_reg = ((jacobians - torch.eye(3, device=self.device)) ** 2).mean()
                total_loss = (
                    jac_reg * self.cfg.regularize_jacobians_weight
                    + img_loss * self.cfg.image_weight 
                )
                for loss in total_loss:
                    opt.zero_grad()
                    loss.backward(retain_graph=True)
                    opt.step()
                
                loop_bar.set_description(
                    self.log.format(
                        img_loss.mean().item(), 
                        jac_reg.item(), 
                    )
                )
                
            if (epoch + 1) % self.cfg.log_interval_im == 0 or epoch == 0:
                for i, output_path in enumerate(self.output_paths):
                    self.visulizers[i].save_epoch(epoch, train_r[self.batch_size * (i + 1):self.batch_size * (i + 2)])
                    obj.write_obj(str(output_path / "mesh_final"), self.curr_meshes[i].eval())
                    # np.save(output_path / "jacobians" / f"jacobians_epoch_{epoch + 1}.npy", jacobians[i].detach().cpu().numpy())
                    
                    if epoch in [99, 199, 299, 499, 999]:
                        os.makedirs(str(output_path / f"mesh_{epoch}"), exist_ok=True)
                        obj.write_obj(str(output_path / f"mesh_{epoch}"), self.curr_meshes[i].eval())

            del rt["grad"]
            
    def laplacian_opt_loop(self):
        total_epochs = self.cfg.epochs_lap 
        if(total_epochs == 0):
            return
        
        with torch.no_grad():
            laplacians = self.src_mesh.laplacians_from_vertices(self.curr_verts)
            # laplacians = torch.cat([laplacians] * self.n_prompts)
        laplacians.requires_grad_(True)
        opt = torch.optim.Adam([laplacians], lr=self.cfg.lr_lap)
        
        loop_bar = tqdm(range(self.start_epoch, self.start_epoch + total_epochs))
        self.start_epoch = self.start_epoch + total_epochs + 1
        for epoch in loop_bar:
            # verts from jacobians
            self.curr_verts = self.src_mesh.vertices_from_laplacians(laplacians)
            
            cam_batch = next(iter(self.cams))
            for k in cam_batch:
                cam_batch[k] = cam_batch[k].to(self.device)
            
            renderings = []
            renderings.append(render.render_mesh(
                glctx, 
                self.base_scene.eval(cam_batch), 
                cam_batch["mvp"], 
                cam_batch["campos"], 
                cam_batch["lightpos"], 
                self.cfg.light_power, 
                self.cfg.train_res, 
                spp=1, 
                num_layers=1, 
                msaa=False, 
                background=cam_batch['bkgs']
            ).permute(0, 3, 1, 2))
                
            for i in range(self.n_prompts):
                curr_mesh = mesh.Mesh(
                    self.curr_verts[i], self.load_mesh.t_pos_idx, 
                    material={
                        "bsdf":     self.cfg.bsdf, 
                        "kd":       self.kd_flat, 
                        "ks":       self.ready_ks, 
                        "normal":   self.ready_nm
                    }, 
                    base=self.load_mesh
                )
                self.curr_meshes[i] = curr_mesh
                scene = create_scene([curr_mesh.eval()], sz=512)
                scene = mesh.compute_tangents(mesh.auto_normals(scene))

                # tb mesh
                if (epoch + 1) % self.cfg.log_interval_im == 0 or epoch == 0:
                    cam_p = get_camera_params(
                        self.cfg.log_elev, 
                        self.cam_rot, 
                        self.cfg.log_dist, 
                        self.cfg.log_res, 
                        self.cfg.log_fov)
                    self.cam_rot += 1
                    self.visulizers[i].log_mesh(epoch, scene, cam_p, self.videos[i], glctx, self.device)

                # adapt dist
                if self.cfg.adapt_dist and epoch > 0:
                    with torch.no_grad():
                        vp = curr_mesh.v_pos
                        vp -= (vp.amin(0) + vp.amax(0)) / 2
                        mult = torch.cat([vp.amin(0), vp.amax(0)]).abs().amax().cpu()
                        self.cams.dataset.dist_min = self.cfg.dist_min * mult
                        self.cams.dataset.dist_max = self.cfg.dist_max * mult
                        self.cams.dataset.dist_fixed = self.cfg.dist_fixed * mult

                final_m = scene.eval(cam_batch)
                renderings.append(render.render_mesh(
                    glctx, 
                    final_m, 
                    cam_batch["mvp"], 
                    cam_batch["campos"], 
                    cam_batch["lightpos"], 
                    self.cfg.light_power, 
                    self.cfg.train_res, 
                    spp=1, 
                    num_layers=1, 
                    msaa=False, 
                    background=cam_batch['bkgs']
                ).permute(0, 3, 1, 2))

            train_r = torch.cat(renderings)
            
            for _ in range(self.cfg.accum_iter):
                # rt = self.guidance.train_step_v3(
                #     train_r, 
                #     self.text_embeds, 
                #     self.n_prompts + 1,
                # )
                # total_loss = rt["loss_sds"]
                
                total_loss = self.compute_clip_loss(train_r)

                for loss in total_loss:
                    opt.zero_grad()
                    loss.backward(retain_graph=True)
                    opt.step()
                
                loop_bar.set_description(
                    self.log.format(
                        total_loss.mean().item(), 
                        torch.zeros([1]).item(), 
                    )
                )
                
            if (epoch + 1) % self.cfg.log_interval_im == 0 or epoch == 0:
                for i, output_path in enumerate(self.output_paths):
                    self.visulizers[i].save_epoch(epoch, train_r[self.batch_size * (i + 1):self.batch_size * (i + 2)])
                    obj.write_obj(str(output_path / "mesh_final"), self.curr_meshes[i].eval())
                    if epoch == 99 or epoch == 199 or epoch == 999:
                        os.makedirs(str(output_path / f"mesh_{epoch}"), exist_ok=True)
                        obj.write_obj(str(output_path / f"mesh_{epoch}"), self.curr_meshes[i].eval())

            # del rt["grad"]
        del self.clip_model
        del self.clip_text_embeds

    def deform(self):
        self.laplacian_opt_loop()
        self.jacobian_opt_loop()
        self.handler.remove()
        for i, output_path in enumerate(self.output_paths):
            obj.write_obj(str(output_path / "mesh_final"), self.curr_meshes[i].eval())
            print(f"Saved mesh at: {str(output_path / 'mesh_final')}")
            self.videos[i].close()
        

def loop(cfg):
    deformer = Deformer(cfg=cfg)
    deformer.deform()


