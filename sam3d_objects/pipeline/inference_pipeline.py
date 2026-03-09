# Copyright (c) Meta Platforms, Inc. and affiliates.
import os

from tqdm import tqdm
import torch
import torch.nn.functional as F
from loguru import logger
from functools import wraps
from torch.utils._pytree import tree_map_only
import gc


def set_attention_backend():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    logger.info(f"GPU name is {gpu_name}")
    if "A100" in gpu_name or "H100" in gpu_name or "H200" in gpu_name:
        # logger.info("Use flash_attn")
        os.environ["ATTN_BACKEND"] = "flash_attn"
        os.environ["SPARSE_ATTN_BACKEND"] = "flash_attn"

set_attention_backend()

from typing import List, Union, Optional, Literal, Any
from hydra.utils import instantiate
from omegaconf import OmegaConf
import numpy as np

from PIL import Image
from sam3d_objects.pipeline import preprocess_utils
from sam3d_objects.data.dataset.tdfy.img_and_mask_transforms import (
    get_mask, pad_to_square_centered
)
from sam3d_objects.pipeline.inference_utils import (
    get_pose_decoder,
    get_pose_encoder, 
    SLAT_MEAN,
    SLAT_STD,
    downsample_sparse_structure,
    prune_sparse_structure,
    raw_layout_post_estimation,
    save_voxel_attention_data,
    transform_intrinsics
)

from sam3d_objects.model.io import (
    load_model_from_checkpoint,
    filter_and_remove_prefix_state_dict_fn,
)

from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils
from safetensors.torch import load_file


class InferencePipeline:
    def __init__(
        self,
        ss_generator_config_path,
        ss_generator_ckpt_path,
        slat_generator_config_path,
        slat_generator_ckpt_path,
        ss_decoder_config_path,
        ss_decoder_ckpt_path,
        slat_decoder_gs_config_path,
        slat_decoder_gs_ckpt_path,
        slat_decoder_mesh_config_path,
        slat_decoder_mesh_ckpt_path,
        slat_decoder_gs_4_config_path=None,
        slat_decoder_gs_4_ckpt_path=None,
        ss_encoder_config_path=None,
        ss_encoder_ckpt_path=None,
        decode_formats=["gaussian", "mesh"],
        dtype="bfloat16",
        pad_size=1.0,
        version="v0",
        device="cuda",
        ss_preprocessor=preprocess_utils.get_default_preprocessor(),
        slat_preprocessor=preprocess_utils.get_default_preprocessor(),
        ss_condition_input_mapping=["image"],
        slat_condition_input_mapping=["image"],
        pose_decoder_name="default",
        workspace_dir="",
        downsample_ss_dist=0,  # the distance we use to downsample
        ss_inference_steps=25,
        ss_rescale_t=3,
        ss_cfg_strength=7,
        ss_cfg_interval=[0, 500],
        ss_cfg_strength_pm=0.0,
        slat_inference_steps=25,
        slat_rescale_t=3,
        slat_cfg_strength=5,
        slat_cfg_interval=[0, 500],
        rendering_engine: str = "nvdiffrast",  # nvdiffrast OR pytorch3d,
        shape_model_dtype=None,
        compile_model=False,
        slat_mean=SLAT_MEAN,
        slat_std=SLAT_STD,
    ):
        self.rendering_engine = rendering_engine
        self.device = torch.device(device)
        self.compile_model = compile_model
        logger.info(f"self.device: {self.device}")
        logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', None)}")
        logger.info(f"Actually using GPU: {torch.cuda.current_device()}")
        with self.device:
            self.decode_formats = decode_formats
            self.pad_size = pad_size
            self.version = version
            self.ss_condition_input_mapping = ss_condition_input_mapping
            self.slat_condition_input_mapping = slat_condition_input_mapping
            self.workspace_dir = workspace_dir
            self.downsample_ss_dist = downsample_ss_dist
            self.ss_inference_steps = ss_inference_steps
            self.ss_rescale_t = ss_rescale_t
            self.ss_cfg_strength = ss_cfg_strength
            self.ss_cfg_interval = ss_cfg_interval
            self.ss_cfg_strength_pm = ss_cfg_strength_pm
            self.slat_inference_steps = slat_inference_steps
            self.slat_rescale_t = slat_rescale_t
            self.slat_cfg_strength = slat_cfg_strength
            self.slat_cfg_interval = slat_cfg_interval

            self.dtype = self._get_dtype(dtype)
            if shape_model_dtype is None:
                self.shape_model_dtype = self.dtype
            else:
                self.shape_model_dtype = self._get_dtype(shape_model_dtype) 


            # Setup preprocessors
            self.pose_decoder = self.init_pose_decoder(ss_generator_config_path, pose_decoder_name)
            self.pose_encoder = self.init_pose_encoder(pose_decoder_name)
            self.ss_preprocessor = self.init_ss_preprocessor(ss_preprocessor, ss_generator_config_path)
            self.slat_preprocessor = slat_preprocessor
    
            logger.info("Loading model weights...")

            ss_generator = self.init_ss_generator(
                ss_generator_config_path, ss_generator_ckpt_path
            )
            slat_generator = self.init_slat_generator(
                slat_generator_config_path, slat_generator_ckpt_path
            )
            ss_decoder = self.init_ss_decoder(
                ss_decoder_config_path, ss_decoder_ckpt_path
            )
            ss_encoder = self.init_ss_encoder(
                ss_encoder_config_path, ss_encoder_ckpt_path
            )
            slat_decoder_gs = self.init_slat_decoder_gs(
                slat_decoder_gs_config_path, slat_decoder_gs_ckpt_path
            )
            slat_decoder_gs_4 = self.init_slat_decoder_gs(
                slat_decoder_gs_4_config_path, slat_decoder_gs_4_ckpt_path
            )
            slat_decoder_mesh = self.init_slat_decoder_mesh(
                slat_decoder_mesh_config_path, slat_decoder_mesh_ckpt_path
            )

            # Load conditioner embedder so that we only load it once
            ss_condition_embedder = self.init_ss_condition_embedder(
                ss_generator_config_path, ss_generator_ckpt_path
            )
            slat_condition_embedder = self.init_slat_condition_embedder(
                slat_generator_config_path, slat_generator_ckpt_path
            )

            self.condition_embedders = {
                "ss_condition_embedder": ss_condition_embedder,
                "slat_condition_embedder": slat_condition_embedder,
            }

            # override generator and condition embedder setting
            self.override_ss_generator_cfg_config(
                ss_generator,
                cfg_strength=ss_cfg_strength,
                inference_steps=ss_inference_steps,
                rescale_t=ss_rescale_t,
                cfg_interval=ss_cfg_interval,
                cfg_strength_pm=ss_cfg_strength_pm,
            )
            self.override_slat_generator_cfg_config(
                slat_generator,
                cfg_strength=slat_cfg_strength,
                inference_steps=slat_inference_steps,
                rescale_t=slat_rescale_t,
                cfg_interval=slat_cfg_interval,
            )

            self.models = torch.nn.ModuleDict(
                {
                    "ss_generator": ss_generator,
                    "slat_generator": slat_generator,
                    "ss_encoder": ss_encoder,
                    "ss_decoder": ss_decoder,
                    "slat_decoder_gs": slat_decoder_gs,
                    "slat_decoder_gs_4": slat_decoder_gs_4,
                    "slat_decoder_mesh": slat_decoder_mesh,
                }
            )
            logger.info("Loading model weights completed!")

            if self.compile_model:
                logger.info("Compiling model...")
                self._compile()
                logger.info("Model compilation completed!")
            self.slat_mean = torch.tensor(slat_mean)
            self.slat_std = torch.tensor(slat_std)

            self.ss_generator_initial_noise = None
            self.slat_generator_initial_noise = None
            self.pose_sample_step = 10 # pose_sample_step如果不是None，那么必须与cached_step值保持相同
            self.cached_step = 10

    def _compile(self):
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 2048
        torch._dynamo.config.capture_scalar_outputs = True
        compile_mode = "max-autotune"
        logger.info(f"Compile mode {compile_mode}")

        def clone_output_wrapper(f):
            @wraps(f)
            def wrapped(*args, **kwargs):
                outputs = f(*args, **kwargs)
                return tree_map_only(
                    torch.Tensor, lambda t: t.clone() if t.is_cuda else t, outputs
                )

            return wrapped

        self.embed_condition = clone_output_wrapper(
            torch.compile(
                self.embed_condition,
                mode=compile_mode,
                fullgraph=True,  # _preprocess_input in dino is not compatible with fullgraph
            )
        )
        self.models["ss_generator"].reverse_fn.inner_forward = clone_output_wrapper(
            torch.compile(
                self.models["ss_generator"].reverse_fn.inner_forward,
                mode=compile_mode,
                fullgraph=True,
            )
        )

        self.models["ss_decoder"].forward = clone_output_wrapper(
            torch.compile(
                self.models["ss_decoder"].forward,
                mode=compile_mode,
                fullgraph=True,
            )
        )

        self._warmup()

    def _warmup(self, num_warmup_iters=3):
        test_image = np.ones((512, 512, 4), dtype=np.uint8) * 255
        test_image[:, :, :3] = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        image = Image.fromarray(test_image)
        mask = None
        image = self.merge_image_and_mask(image, mask)

        for _ in tqdm(range(num_warmup_iters)):
            ss_input_dict = self.preprocess_image(image, self.ss_preprocessor)
            slat_input_dict = self.preprocess_image(image, self.slat_preprocessor)
            ss_return_dict = self.sample_sparse_structure(ss_input_dict)
            coords = ss_return_dict["coords"]
            slat = self.sample_slat(slat_input_dict, coords)

    def instantiate_and_load_from_pretrained(
        self,
        config,
        ckpt_path,
        state_dict_fn=None,
        state_dict_key="state_dict",
        device="cuda", 
    ):
        model = instantiate(config)

        if ckpt_path.endswith(".safetensors"):
            state_dict = load_file(ckpt_path, device="cuda")
            if state_dict_fn is not None:
                state_dict = state_dict_fn(state_dict)
            model.load_state_dict(state_dict, strict=False)
            model.eval()
        else:
            model = load_model_from_checkpoint(
                model,
                ckpt_path,
                strict=True,
                device="cpu",
                freeze=True,
                eval=True,
                state_dict_key=state_dict_key,
                state_dict_fn=state_dict_fn,
            )
        model = model.to(device)

        return model

    def init_pose_decoder(self, ss_generator_config_path, pose_decoder_name):
        if pose_decoder_name is None:
            pose_decoder_name = OmegaConf.load(os.path.join(self.workspace_dir, ss_generator_config_path))["module"]["pose_target_convention"]
        logger.info(f"Using pose decoder: {pose_decoder_name}")
        return get_pose_decoder(pose_decoder_name)
    
    def init_pose_encoder(self, pose_encoder_name):
        assert pose_encoder_name is not None
        logger.info(f"Using pose decoder: {pose_encoder_name}")
        return get_pose_encoder(pose_encoder_name)

    def _decode_all_view_poses(
        self, 
        all_view_poses_raw: List[dict], 
        view_ss_input_dicts: List[dict],
    ) -> list:
        """
        Decode raw pose predictions for all views.
        
        Each view uses its OWN pointmap_scale/shift for decoding, because:
        1. Each view's pointmap is independently normalized
        2. The network predicts pose in the normalized space of that view
        3. To get the correct metric pose, we must use that view's normalization factors
        
        If the network predictions are correct and consistent, then all views
        should decode to the SAME metric pose (same object position/scale in world).
        
        Args:
            all_view_poses_raw: list of Dict with keys like 'scale', 'translation', etc.
                Each value has shape (batch, ...)
            view_ss_input_dicts: List of input dicts for each view
                
        Returns:
            List of decoded pose dicts, one per view
        """
        num_views = len(all_view_poses_raw)
        decoded_poses = []
        
        # Determine target device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32  # pose_decoder expects float32
        
        for view_idx in range(num_views):
            # Extract raw pose for this view and ensure all on same device with float32
            pose_raw = all_view_poses_raw[view_idx]

            view_pose_raw = {}
            for k in pose_raw.keys():
                v = pose_raw[k]
                if not torch.is_tensor(v):
                    v = torch.tensor(v, device=device, dtype=dtype)
                else:
                    v = v.to(device=device, dtype=dtype)

                # 保证 input 形状符合 Converter 要求 (batch, ...)
                if v.ndim == 1: 
                    v = v.unsqueeze(0)
                elif v.ndim == 3:
                    v = v.squeeze(0)
                view_pose_raw[k] = v
            
            # Add shape (required by pose_decoder but not used for pose)
            if 'shape' not in view_pose_raw:
                sample_tensor = list(view_pose_raw.values())[0]
                view_pose_raw['shape'] = torch.zeros(
                    sample_tensor.shape[0], 4096, 8, 
                    device=device, 
                    dtype=dtype
                )
            
            # Use THIS view's pointmap_scale/shift for decoding
            pointmap_scale = view_ss_input_dicts[view_idx].get("pointmap_scale", None)
            pointmap_shift = view_ss_input_dicts[view_idx].get("pointmap_shift", None)
            if pointmap_scale is not None and torch.is_tensor(pointmap_scale):
                pointmap_scale = pointmap_scale.to(device=device, dtype=dtype)
            if pointmap_shift is not None and torch.is_tensor(pointmap_shift):
                pointmap_shift = pointmap_shift.to(device=device, dtype=dtype)
            
            # Decode pose
            decoded = self.pose_decoder(
                view_pose_raw,
                scene_scale=pointmap_scale,
                scene_shift=pointmap_shift,
            )
            
            # Convert tensors to numpy for easier handling
            decoded_np = {}
            for key, value in decoded.items():
                if torch.is_tensor(value):
                    decoded_np[key] = value.detach().cpu().numpy()
                else:
                    decoded_np[key] = value
            
            # Save the pointmap scale/shift used for this view
            if pointmap_scale is not None:
                decoded_np['pointmap_scale'] = pointmap_scale.detach().cpu().numpy() if torch.is_tensor(pointmap_scale) else pointmap_scale
            if pointmap_shift is not None:
                decoded_np['pointmap_shift'] = pointmap_shift.detach().cpu().numpy() if torch.is_tensor(pointmap_shift) else pointmap_shift
            
            decoded_poses.append(decoded_np)
        
        return decoded_poses

    def _encode_all_view_poses(
        self, 
        all_view_poses_metric: list, 
    ) -> dict:
        """
        Args:
            all_view_poses_metric: List[dict], 每个 dict 包含 translation, rotation, scale
        Returns:
            all_view_poses_raw: List[Dict], 每个 value 形状为 (batch, ...)
        """
        num_views = len(all_view_poses_metric)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        encoded_views_list = []

        for view_idx in range(num_views):
            metric_pose = all_view_poses_metric[view_idx]

            # 准备数据并确保有 batch 维度
            instance_dict = {}
            for k in ["translation", "rotation", "scale", "pointmap_scale", "pointmap_shift"]:
                v = metric_pose[k]
                if not torch.is_tensor(v):
                    v = torch.tensor(v, device=device, dtype=dtype)
                else:
                    v = v.to(device=device, dtype=dtype)

                # 保证 input 形状符合 Converter 要求 (batch, ...)
                if v.ndim == 1: 
                    v = v.unsqueeze(0)
                instance_dict[k] = v

            # 执行编码
            encoded_raw = self.pose_encoder(instance_dict)
            encoded_views_list.append(encoded_raw)

        return encoded_views_list

    def init_ss_preprocessor(self, ss_preprocessor, ss_generator_config_path):
        if ss_preprocessor is not None:
            return ss_preprocessor
        config = OmegaConf.load(os.path.join(self.workspace_dir, ss_generator_config_path))["tdfy"]["val_preprocessor"]
        return instantiate(config)

    def init_ss_generator(self, ss_generator_config_path, ss_generator_ckpt_path):
        config = OmegaConf.load(
            os.path.join(self.workspace_dir, ss_generator_config_path)
        )["module"]["generator"]["backbone"]

        state_dict_prefix_func = filter_and_remove_prefix_state_dict_fn(
            "_base_models.generator."
        )

        return self.instantiate_and_load_from_pretrained(
            config,
            os.path.join(self.workspace_dir, ss_generator_ckpt_path),
            state_dict_fn=state_dict_prefix_func,
            device=self.device,
        )

    def init_slat_generator(self, slat_generator_config_path, slat_generator_ckpt_path):
        config = OmegaConf.load(
            os.path.join(self.workspace_dir, slat_generator_config_path)
        )["module"]["generator"]["backbone"]
        state_dict_prefix_func = filter_and_remove_prefix_state_dict_fn(
            "_base_models.generator."
        )
        return self.instantiate_and_load_from_pretrained(
            config,
            os.path.join(self.workspace_dir, slat_generator_ckpt_path),
            state_dict_fn=state_dict_prefix_func,
            device=self.device,
        )

    def init_ss_encoder(self, ss_encoder_config_path, ss_encoder_ckpt_path):
        if ss_encoder_ckpt_path is not None:
            # override to avoid problem loading
            config = OmegaConf.load(
                os.path.join(self.workspace_dir, ss_encoder_config_path)
            )
            if "pretrained_ckpt_path" in config:
                del config["pretrained_ckpt_path"]
            return self.instantiate_and_load_from_pretrained(
                config,
                os.path.join(self.workspace_dir, ss_encoder_ckpt_path),
                device=self.device,
                state_dict_key=None,
            )
        else:
            return None

    def init_ss_decoder(self, ss_decoder_config_path, ss_decoder_ckpt_path):
        # override to avoid problem loading
        config = OmegaConf.load(
            os.path.join(self.workspace_dir, ss_decoder_config_path)
        )
        if "pretrained_ckpt_path" in config:
            del config["pretrained_ckpt_path"]
        return self.instantiate_and_load_from_pretrained(
            config,
            os.path.join(self.workspace_dir, ss_decoder_ckpt_path),
            device=self.device,
            state_dict_key=None,
        )

    def init_slat_decoder_gs(
        self, slat_decoder_gs_config_path, slat_decoder_gs_ckpt_path
    ):
        if slat_decoder_gs_config_path is None:
            return None
        else:
            return self.instantiate_and_load_from_pretrained(
                OmegaConf.load(
                    os.path.join(self.workspace_dir, slat_decoder_gs_config_path)
                ),
                os.path.join(self.workspace_dir, slat_decoder_gs_ckpt_path),
                device=self.device,
                state_dict_key=None,
            )

    def init_slat_decoder_mesh(
        self, slat_decoder_mesh_config_path, slat_decoder_mesh_ckpt_path
    ):
        return self.instantiate_and_load_from_pretrained(
            OmegaConf.load(
                os.path.join(self.workspace_dir, slat_decoder_mesh_config_path)
            ),
            os.path.join(self.workspace_dir, slat_decoder_mesh_ckpt_path),
            device=self.device,
            state_dict_key=None,
        )

    def init_ss_condition_embedder(
        self, ss_generator_config_path, ss_generator_ckpt_path
    ):
        conf = OmegaConf.load(
            os.path.join(self.workspace_dir, ss_generator_config_path)
        )
        if "condition_embedder" in conf["module"]:
            return self.instantiate_and_load_from_pretrained(
                conf["module"]["condition_embedder"]["backbone"],
                os.path.join(self.workspace_dir, ss_generator_ckpt_path),
                state_dict_fn=filter_and_remove_prefix_state_dict_fn(
                    "_base_models.condition_embedder."
                ),
                device=self.device,
            )
        else:
            return None

    def init_slat_condition_embedder(
        self, slat_generator_config_path, slat_generator_ckpt_path
    ):
        return self.init_ss_condition_embedder(
            slat_generator_config_path, slat_generator_ckpt_path
        )


    def override_ss_generator_cfg_config(
        self,
        ss_generator,
        cfg_strength=7,
        inference_steps=25,
        rescale_t=3,
        cfg_interval=[0, 500],
        cfg_strength_pm=0.0,
    ):
        # override generator setting
        ss_generator.inference_steps = inference_steps
        ss_generator.reverse_fn.strength = cfg_strength
        ss_generator.reverse_fn.interval = cfg_interval
        ss_generator.rescale_t = rescale_t
        ss_generator.reverse_fn.backbone.condition_embedder.normalize_images = True
        ss_generator.reverse_fn.unconditional_handling = "add_flag"
        ss_generator.reverse_fn.strength_pm = cfg_strength_pm

        logger.info(
            "ss_generator parameters: inference_steps={}, cfg_strength={}, cfg_interval={}, rescale_t={}, cfg_strength_pm={}",
            inference_steps,
            cfg_strength,
            cfg_interval,
            rescale_t,
            cfg_strength_pm,
        )

    def override_slat_generator_cfg_config(
        self,
        slat_generator,
        cfg_strength=5,
        inference_steps=25,
        rescale_t=3,
        cfg_interval=[0, 500],
    ):
        slat_generator.inference_steps = inference_steps
        slat_generator.reverse_fn.strength = cfg_strength
        slat_generator.reverse_fn.interval = cfg_interval
        slat_generator.rescale_t = rescale_t

        logger.info(
            "slat_generator parameters: inference_steps={}, cfg_strength={}, cfg_interval={}, rescale_t={}",
            inference_steps,
            cfg_strength,
            cfg_interval,
            rescale_t,
        )


    def run(
        self,
        image: Union[None, Image.Image, np.ndarray],
        mask: Union[None, Image.Image, np.ndarray] = None,
        seed=42,
        stage1_only=False,
        with_mesh_postprocess=True,
        with_texture_baking=True,
        use_vertex_color=False,
        stage1_inference_steps=None,
        stage2_inference_steps=None,
        use_stage1_distillation=False,
        use_stage2_distillation=False,
        decode_formats=None,
        attention_logger: Optional[Any] = None,
    ) -> dict:
        """
        Parameters:
        - image (Image): The input image to be processed.
        - seed (int, optional): The random seed for reproducibility. Default is 42.
        - stage1_only (bool, optional): If True, only the sparse structure is sampled and returned. Default is False.
        - with_mesh_postprocess (bool, optional): If True, performs mesh post-processing. Default is True.
        - with_texture_baking (bool, optional): If True, applies texture baking to the 3D model. Default is True.
        Returns:
        - dict: A dictionary containing the GLB file and additional data from the sparse structure sampling.
        """
        # This should only happen if called from demo
        image = self.merge_image_and_mask(image, mask)
        with self.device:
            ss_input_dict = self.preprocess_image(image, self.ss_preprocessor)
            slat_input_dict = self.preprocess_image(image, self.slat_preprocessor)
            torch.manual_seed(seed)
            if attention_logger is not None:
                attention_logger.start_stage("ss")
                attention_logger.set_num_views(1)
                attention_logger.set_view(0)
            ss_return_dict = self.sample_sparse_structure(
                ss_input_dict,
                inference_steps=stage1_inference_steps,
                use_distillation=use_stage1_distillation,
                attention_logger=attention_logger,
            )

            ss_return_dict.update(self.pose_decoder(ss_return_dict))

            if "scale" in ss_return_dict:
                logger.info(f"Rescaling scale by {ss_return_dict['downsample_factor']}")
                ss_return_dict["scale"] = ss_return_dict["scale"] * ss_return_dict["downsample_factor"]
            if stage1_only:
                logger.info("Finished!")
                ss_return_dict["voxel"] = ss_return_dict["coords"][:, 1:] / 64 - 0.5
                return ss_return_dict

            coords = ss_return_dict["coords"]
            if attention_logger is not None:
                attention_logger.start_stage("slat")
                attention_logger.set_num_views(1)
                attention_logger.set_view(0)
            slat = self.sample_slat(
                slat_input_dict,
                coords,
                inference_steps=stage2_inference_steps,
                use_distillation=use_stage2_distillation,
                attention_logger=attention_logger,
            )
            outputs = self.decode_slat(
                slat, self.decode_formats if decode_formats is None else decode_formats
            )
            outputs = self.postprocess_slat_output(
                outputs, with_mesh_postprocess, with_texture_baking, use_vertex_color
            )
            logger.info("Finished!")

            return {
                **ss_return_dict,
                **outputs,
            }

    def postprocess_slat_output(
        self, outputs, with_mesh_postprocess, with_texture_baking, use_vertex_color
    ):
        # GLB files can be extracted from the outputs
        logger.info(
            f"Postprocessing mesh with option with_mesh_postprocess {with_mesh_postprocess}, with_texture_baking {with_texture_baking}..."
        )
        if "mesh" in outputs:
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                # Optional parameters
                simplify=0.95,  # Ratio of triangles to remove in the simplification process
                texture_size=1024,  # Size of the texture used for the GLB
                verbose=False,
                with_mesh_postprocess=with_mesh_postprocess,
                with_texture_baking=with_texture_baking,
                use_vertex_color=use_vertex_color,
                rendering_engine=self.rendering_engine,
            )

        # glb.export("sample.glb")
        else:
            glb = None

        outputs["glb"] = glb

        if "gaussian" in outputs:
            outputs["gs"] = outputs["gaussian"][0]

        if "gaussian_4" in outputs:
            outputs["gs_4"] = outputs["gaussian_4"][0]

        return outputs

    def merge_image_and_mask(
        self,
        image: Union[np.ndarray, Image.Image],
        mask: Union[None, np.ndarray, Image.Image],
    ):
        """
        Merge mask into image's alpha channel (RGBA),
        Keep single-view path consistent with multi-view processing to avoid mask issues due to dtype/range differences.
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        if mask is not None:
            mask = np.array(mask)
            # Keep dtype handling consistent with multi-view path
            if mask.dtype == bool:
                mask = mask.astype(np.uint8) * 255
            elif mask.dtype != np.uint8:
                # If 0-1 float or other low-range values, stretch to 0-255 first then convert to uint8
                if mask.max() <= 1.0:
                    mask = (mask * 255).astype(np.uint8)
                else:
                    mask = mask.astype(np.uint8)

            if mask.ndim == 2:
                mask = mask[..., None]

            logger.info(f"Replacing alpha channel with the provided mask")
            assert mask.shape[:2] == image.shape[:2]

            # Support RGB or existing RGBA, both cases consistent with multi-view
            if image.shape[-1] == 3:
                image = np.concatenate([image[..., :3], mask], axis=-1).astype(np.uint8)
            elif image.shape[-1] == 4:
                image = np.concatenate([image[..., :3], mask], axis=-1).astype(np.uint8)
            else:
                raise ValueError(f"Unexpected image shape: {image.shape}")

        # Ensure final result is numpy array
        image = np.array(image)
        return image

    def decode_slat(
        self,
        slat: sp.SparseTensor,
        formats: List[str] = ["mesh", "gaussian"],
    ) -> dict:
        """
        Decode the structured latent.

        Args:
            slat (sp.SparseTensor): The structured latent.
            formats (List[str]): The formats to decode the structured latent to.

        Returns:
            dict: The decoded structured latent.
        """
        logger.info("Decoding sparse latent...")
        ret = {}
        with torch.no_grad():
            if "mesh" in formats:
                ret["mesh"] = self.models["slat_decoder_mesh"](slat)
            if "gaussian" in formats:
                ret["gaussian"] = self.models["slat_decoder_gs"](slat)
            if "gaussian_4" in formats:
                ret["gaussian_4"] = self.models["slat_decoder_gs_4"](slat)
        # if "radiance_field" in formats:
        #     ret["radiance_field"] = self.models["slat_decoder_rf"](slat)
        return ret

    def is_mm_dit(self, model_name="ss_generator"):
        return hasattr(self.models[model_name].reverse_fn.backbone, "latent_mapping")

    def embed_condition(self, condition_embedder, *args, **kwargs):
        if condition_embedder is not None:
            tokens = condition_embedder(*args, **kwargs)
            return tokens, None, None
        return None, args, kwargs

    def get_condition_input(self, condition_embedder, input_dict, input_mapping):
        condition_args = self.map_input_keys(input_dict, input_mapping)
        condition_kwargs = {
            k: v for k, v in input_dict.items() if k not in input_mapping
        }
        logger.info("Running condition embedder ...")
        embedded_cond, condition_args, condition_kwargs = self.embed_condition(
            condition_embedder, *condition_args, **condition_kwargs
        )
        logger.info("Condition embedder finishes!")
        if embedded_cond is not None:
            condition_args = (embedded_cond,)
            condition_kwargs = {}

        return condition_args, condition_kwargs

    def sample_sparse_structure(
        self, ss_input_dict: dict, inference_steps=None, use_distillation=False, attention_logger: Optional[Any] = None
    ):
        ss_generator = self.models["ss_generator"]
        ss_decoder = self.models["ss_decoder"]
        if use_distillation:
            ss_generator.no_shortcut = False
            ss_generator.reverse_fn.strength = 0
            ss_generator.reverse_fn.strength_pm = 0
        else:
            ss_generator.no_shortcut = True
            ss_generator.reverse_fn.strength = self.ss_cfg_strength
            ss_generator.reverse_fn.strength_pm = self.ss_cfg_strength_pm

        prev_inference_steps = ss_generator.inference_steps
        if inference_steps:
            ss_generator.inference_steps = inference_steps

        image = ss_input_dict["image"]
        bs = image.shape[0]
        logger.info(
            "Sampling sparse structure: inference_steps={}, strength={}, interval={}, rescale_t={}, cfg_strength_pm={}",
            ss_generator.inference_steps,
            ss_generator.reverse_fn.strength,
            ss_generator.reverse_fn.interval,
            ss_generator.rescale_t,
            ss_generator.reverse_fn.strength_pm,
        )

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                if self.is_mm_dit():
                    latent_shape_dict = {
                        k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                        for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
                    }
                else:
                    latent_shape_dict = (bs,) + (4096, 8)

                condition_args, condition_kwargs = self.get_condition_input(
                    self.condition_embedders["ss_condition_embedder"],
                    ss_input_dict,
                    self.ss_condition_input_mapping,
                )
                return_dict = ss_generator(
                    latent_shape_dict,
                    image.device,
                    *condition_args,
                    **condition_kwargs,
                )
                if not self.is_mm_dit():
                    return_dict = {"shape": return_dict}

                shape_latent = return_dict["shape"]
                ss = ss_decoder(
                    shape_latent.permute(0, 2, 1)
                    .contiguous()
                    .view(shape_latent.shape[0], 8, 16, 16, 16)
                )
                coords = torch.argwhere(ss > 0)[:, [0, 2, 3, 4]].int()

                # downsample output
                return_dict["coords_original"] = coords
                original_shape = coords.shape
                if self.downsample_ss_dist > 0:
                    coords = prune_sparse_structure(
                        coords,
                        max_neighbor_axes_dist=self.downsample_ss_dist,
                    )
                coords, downsample_factor = downsample_sparse_structure(coords)
                logger.info(
                    f"Downsampled coords from {original_shape[0]} to {coords.shape[0]}"
                )
                return_dict["coords"] = coords
                return_dict["downsample_factor"] = downsample_factor

        ss_generator.inference_steps = prev_inference_steps
        return return_dict

    def sample_slat(
        self,
        slat_input: dict,
        coords: torch.Tensor,
        inference_steps=25,
        use_distillation=False,
        attention_logger: Optional[Any] = None,
    ) -> sp.SparseTensor:
        image = slat_input["image"]
        DEVICE = image.device
        slat_generator = self.models["slat_generator"]
        latent_shape = (image.shape[0],) + (coords.shape[0], 8)
        prev_inference_steps = slat_generator.inference_steps
        if inference_steps:
            slat_generator.inference_steps = inference_steps
        if use_distillation:
            slat_generator.no_shortcut = False
            slat_generator.reverse_fn.strength = 0
        else:
            slat_generator.no_shortcut = True
            slat_generator.reverse_fn.strength = self.slat_cfg_strength

        logger.info(
            "Sampling sparse latent: inference_steps={}, strength={}, interval={}, rescale_t={}",
            slat_generator.inference_steps,
            slat_generator.reverse_fn.strength,
            slat_generator.reverse_fn.interval,
            slat_generator.rescale_t,
        )

        with torch.autocast(device_type="cuda", dtype=self.dtype):
            with torch.no_grad():
                condition_args, condition_kwargs = self.get_condition_input(
                    self.condition_embedders["slat_condition_embedder"],
                    slat_input,
                    self.slat_condition_input_mapping,
                )
                condition_args += (coords.cpu().numpy(),)
                slat = slat_generator(
                    latent_shape, DEVICE, *condition_args, **condition_kwargs
                )
                slat = sp.SparseTensor(
                    coords=coords,
                    feats=slat[0],
                ).to(DEVICE)
                slat = slat * self.slat_std.to(DEVICE) + self.slat_mean.to(DEVICE)

        slat_generator.inference_steps = prev_inference_steps
        return slat

    def _apply_transform(self, input: torch.Tensor, transform):
        if input is not None:
            input = transform(input)

        return input

    def _preprocess_image_and_mask(
        self, rgb_image, mask_image, img_mask_joint_transform
    ):
        for trans in img_mask_joint_transform:
            rgb_image, mask_image = trans(rgb_image, mask_image)
        return rgb_image, mask_image

    def map_input_keys(self, item, condition_input_mapping):
        output = [item[k] for k in condition_input_mapping]

        return output

    def image_to_float(self, image):
        image = np.array(image)
        image = image / 255
        image = image.astype(np.float32)
        return image

    def preprocess_image(
        self, image: Union[Image.Image, np.ndarray], preprocessor
    ) -> torch.Tensor:
        # canonical type is numpy
        if not isinstance(image, np.ndarray):
            image = np.array(image)

        assert image.ndim == 3  # no batch dimension as of now
        assert image.shape[-1] == 4  # rgba format
        assert image.dtype == np.uint8  # [0,255] range

        rgba_image = torch.from_numpy(self.image_to_float(image))
        rgba_image = rgba_image.permute(2, 0, 1).contiguous()
        rgb_image = rgba_image[:3]
        rgb_image_mask = (get_mask(rgba_image, None, "ALPHA_CHANNEL") > 0).float()
        processed_rgb_image, processed_mask = self._preprocess_image_and_mask(
            rgb_image, rgb_image_mask, preprocessor.img_mask_joint_transform
        )

        # transform tensor to model input
        processed_rgb_image = self._apply_transform(
            processed_rgb_image, preprocessor.img_transform
        )
        processed_mask = self._apply_transform(
            processed_mask, preprocessor.mask_transform
        )

        # full image, with only processing from the image
        rgb_image = self._apply_transform(rgb_image, preprocessor.img_transform)
        rgb_image_mask = self._apply_transform(
            rgb_image_mask, preprocessor.mask_transform
        )
        item = {
            "mask": processed_mask[None].to(self.device),
            "image": processed_rgb_image[None].to(self.device),
            "rgb_image": rgb_image[None].to(self.device),
            "rgb_image_mask": rgb_image_mask[None].to(self.device),
        }

        return item

    @staticmethod
    def _get_dtype(dtype):
        if dtype == "bfloat16":
            return torch.bfloat16
        elif dtype == "float16":
            return torch.float16
        elif dtype == "float32":
            return torch.float32
        else:
            raise NotImplementedError

    def get_multi_view_condition_input(
        self, 
        condition_embedder, 
        view_input_dicts: List[dict], 
        input_mapping
    ):
        """
        Prepare conditions for multi-view input
        
        Args:
            condition_embedder: Condition embedder
            view_input_dicts: List of input dicts for each view
            input_mapping: Input mapping
            
        Returns:
            condition_args: Condition args (containing condition tokens for all views)
            condition_kwargs: Condition keyword args
        """
        # Extract conditions for each view separately
        view_conditions = []
        for view_input_dict in view_input_dicts:
            condition_args = self.map_input_keys(view_input_dict, input_mapping)
            condition_kwargs = {
                k: v for k, v in view_input_dict.items() if k not in input_mapping
            }
            embedded_cond, _, _ = self.embed_condition(
                condition_embedder, *condition_args, **condition_kwargs
            )
            if embedded_cond is not None:
                view_conditions.append(embedded_cond)
            else:
                # If no embedding, use original args
                view_conditions.append(condition_args)
        
        # Stack conditions from all views together
        # Shape: (num_views, batch_size, num_tokens, dim)
        if isinstance(view_conditions[0], torch.Tensor):
            # If tensor, stack
            all_conditions = torch.stack(view_conditions, dim=0)
        else:
            # If other type, keep as list
            all_conditions = view_conditions
        
        return (all_conditions,), {}

    def sample_sparse_structure_multi_view( #TODO：可能需要在这个地方添加权重的计算机制，用于过滤掉多余的输入图片
        self, 
        view_ss_input_dicts: List[dict], 
        inference_steps=None, 
        use_distillation=False,
        mode: Literal['stochastic', 'multidiffusion'] = 'multidiffusion',
        attention_logger: Optional[Any] = None,
    ):
        """
        Multi-view sparse structure generation
        
        Args:
            view_ss_input_dicts: List of input dicts for each view
            inference_steps: Number of inference steps
            use_distillation: Whether to use distillation
            mode: 'stochastic' or 'multidiffusion'
        """
        from sam3d_objects.pipeline.multi_view_utils import inject_generator_multi_view
        
        ss_generator = self.models["ss_generator"]
        ss_decoder = self.models["ss_decoder"]
        num_views = len(view_ss_input_dicts)
        if attention_logger is not None:
            attention_logger.start_stage("ss")
            attention_logger.set_num_views(num_views)
            attention_logger.set_view(0)
        
        if use_distillation:
            ss_generator.no_shortcut = False
            ss_generator.reverse_fn.strength = 0
            ss_generator.reverse_fn.strength_pm = 0
        else:
            ss_generator.no_shortcut = True
            ss_generator.reverse_fn.strength = self.ss_cfg_strength
            ss_generator.reverse_fn.strength_pm = self.ss_cfg_strength_pm

        prev_inference_steps = ss_generator.inference_steps
        if inference_steps:
            ss_generator.inference_steps = inference_steps

        image = view_ss_input_dicts[0]["image"]
        bs = image.shape[0]
        logger.info(
            f"Sampling sparse structure with {num_views} views: "
            f"inference_steps={ss_generator.inference_steps}, mode={mode}"
        )

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                if self.is_mm_dit():
                    latent_shape_dict = {
                        k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                        for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
                    }
                    logger.info(f"[Stage 1] Latent shape (MM-DiT): {latent_shape_dict}")
                else:
                    latent_shape_dict = (bs,) + (4096, 8)
                    logger.info(f"[Stage 1] Latent shape: {latent_shape_dict}")
                
                if self.ss_generator_initial_noise is None:
                    initial_noise = ss_generator._generate_noise(latent_shape_dict, image.device)
                    self.ss_generator_initial_noise = initial_noise
                # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                original_generate_noise = ss_generator._generate_noise
                def fixed_noise_generator(shape, device):
                    return {k: v.to(device) for k, v in self.ss_generator_initial_noise.items()}
                ss_generator._generate_noise = fixed_noise_generator

                # Prepare multi-view conditions
                condition_args, _ = self.get_multi_view_condition_input(
                    self.condition_embedders["ss_condition_embedder"],
                    view_ss_input_dicts,
                    self.ss_condition_input_mapping,
                )
                
                # Inject multi-view support 
                with inject_generator_multi_view(
                    ss_generator, 
                    num_views=num_views, 
                    num_steps=ss_generator.inference_steps,
                    mode=mode,
                    attention_logger=attention_logger,
                ) as all_view_poses_storage:
                    return_dict = ss_generator(
                        latent_shape_dict,
                        image.device,
                        *condition_args,
                        **{"cached_step": list(range(ss_generator.inference_steps))[-self.cached_step:]},
                    )
                
                ss_generator._generate_noise = original_generate_noise
                
                if not self.is_mm_dit():
                    return_dict = {"shape": return_dict}

                shape_latent = return_dict["shape"]
                logger.info(f"[Stage 1 Multi-view] Generated shape_latent shape: {shape_latent.shape}")
                ss = ss_decoder(
                    shape_latent.permute(0, 2, 1)
                    .contiguous()
                    .view(shape_latent.shape[0], 8, 16, 16, 16)
                )
                logger.info(f"[Stage 1 Multi-view] Decoded sparse structure shape: {ss.shape}")
                coords = torch.argwhere(ss > 0)[:, [0, 2, 3, 4]].int()
                logger.info(f"[Stage 1 Multi-view] Extracted coords shape: {coords.shape}")

                # downsample output
                return_dict["coords_original"] = coords
                original_shape = coords.shape
                if self.downsample_ss_dist > 0:
                    coords = prune_sparse_structure(
                        coords,
                        max_neighbor_axes_dist=self.downsample_ss_dist,
                    )
                coords, downsample_factor = downsample_sparse_structure(coords)
                logger.info(
                    f"[Stage 1 Multi-view] Downsampled coords from {original_shape[0]} to {coords.shape[0]}"
                )
                return_dict["coords"] = coords
                return_dict["downsample_factor"] = downsample_factor

        ss_generator.inference_steps = prev_inference_steps
        return return_dict

    #TODO：add sample_sparse_structure_multi_view_weighted
    def sample_sparse_structure_multi_view_weighted(
        self, 
        view_ss_input_dicts: List[dict], 
        inference_steps=None, 
        use_distillation=False,
        attention_logger: Optional[Any] = None,
        weighting_config: Optional[Any] = None,
    ):
        """
        Multi-view sparse structure generation（带加权融合，两阶段方法）
        1. Warmup Pass: 跑one step 收集 attention，compute weights
        2. Main Pass: 用计算出的权重，从头start完整迭代
        
        Args:
            view_ss_input_dicts: List of input dicts for each view
            inference_steps: Number of inference steps
            use_distillation: Whether to use distillation
            mode: 'stochastic' or 'multidiffusion'
            weighting_config: 加权config
            save_stage2_init: 是否保存 Stage 2 初始 latent
            save_stage2_init_path: 保存路径
        """
        from sam3d_objects.pipeline.multi_view_weighted import (
            inject_weighted_multi_view_with_precomputed_weights,
            inject_generator_multi_view_with_collector,
            AttentionCollector,
        )
        from sam3d_objects.utils.latent_weighting import LatentWeightManager, WeightingConfig

        from sam3d_objects.pipeline.multi_view_utils import inject_generator_multi_view
        
        ss_generator = self.models["ss_generator"]
        ss_decoder = self.models["ss_decoder"]
        num_views = len(view_ss_input_dicts)
        if attention_logger is not None:
            attention_logger.start_stage("ss")
            attention_logger.set_num_views(num_views)
            attention_logger.set_view(0)
        
        if use_distillation:
            ss_generator.no_shortcut = False
            ss_generator.reverse_fn.strength = 0
            ss_generator.reverse_fn.strength_pm = 0
        else:
            ss_generator.no_shortcut = True
            ss_generator.reverse_fn.strength = self.ss_cfg_strength
            ss_generator.reverse_fn.strength_pm = self.ss_cfg_strength_pm

        prev_inference_steps = ss_generator.inference_steps
        if inference_steps:
            ss_generator.inference_steps = inference_steps

        image = view_ss_input_dicts[0]["image"]
        bs = image.shape[0]
        
        #===================================
        # Createweight manager
        if weighting_config is None:
            weighting_config = WeightingConfig()
        weight_manager = LatentWeightManager(weighting_config)
        #===================================

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                if self.is_mm_dit():
                    latent_shape_dict = {
                        k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                        for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
                    }
                    logger.info(f"[Stage 1] Latent shape (MM-DiT): {latent_shape_dict}")
                else:
                    latent_shape_dict = (bs,) + (4096, 8)
                    logger.info(f"[Stage 1] Latent shape: {latent_shape_dict}")

                # Prepare multi-view conditions
                condition_args, condition_kwargs = self.get_multi_view_condition_input(
                    self.condition_embedders["ss_condition_embedder"],
                    view_ss_input_dicts,
                    self.ss_condition_input_mapping,
                )

                # =============================================
                # ============ Phase 1: Warmup Pass (1 step) ============
                logger.info("[Stage 1 Weighted] Phase 1: Warmup pass to collect attention...")
                
                # 临时设置为只跑 1 步
                original_steps = ss_generator.inference_steps
                ss_generator.inference_steps = 1
                
                if attention_logger is not None:
                    attention_logger.start_stage("ss")
                    attention_logger.set_num_views(num_views)
                    attention_logger.set_view(0)
                
                # Createone 临时的 attention 收集器
                attention_collector = AttentionCollector(
                    num_views=num_views,
                    target_layer=weighting_config.attention_layer,
                    target_mot_part="shape",
                )

                # 用simple average跑一步，同时收集 attention 到内存
                with inject_generator_multi_view_with_collector(
                    ss_generator,
                    num_views=num_views,
                    num_steps=1,
                    attention_collector=attention_collector,
                    attention_logger=attention_logger,
                ):
                    one_step_return_dict = ss_generator(
                        latent_shape_dict, image.device, *condition_args, **condition_kwargs
                    )
                
                # 从内存中的 attention compute weights
                collected_attentions = attention_collector.get_attentions()
                if collected_attentions:
                    for view_idx, attn in collected_attentions.items():
                        weight_manager.add_view_attention(view_idx, attn, step=0)
                    logger.info(f"[Stage 1 Weighted] Collected attention for {len(collected_attentions)} views")
                
                # shape_latent.permute(0, 2, 1) # (B, )
                #     .contiguous()
                #     .view(shape_latent.shape[0], 8, 16, 16, 16)
                b, i, j, k = torch.meshgrid(
                    torch.arange(latent_shape_dict['shape'][0]), 
                    torch.arange(16),
                    torch.arange(16),
                    torch.arange(16),
                    indexing="ij"
                )
                downsampled_coords = torch.stack([b, i, j, k], dim=-1)
                downsampled_coords = downsampled_coords.contiguous().view(-1, 4)

                b, i, j, k = torch.meshgrid(
                    torch.arange(latent_shape_dict['shape'][0]), 
                    torch.arange(64),
                    torch.arange(64),
                    torch.arange(64),
                    indexing="ij"
                )
                original_coords = torch.stack([b, i, j, k], dim=-1)
                original_coords = original_coords.contiguous().view(-1, 4)
                weight_manager.set_downsample_mapping(None, original_coords, downsampled_coords)
                
                # Computedownsample维度的权重
                weights_downsampled = weight_manager.compute_weights()
 
                if weights_downsampled and len(weights_downsampled) == num_views:
                    logger.info(f"[Stage 1 Weighted] Downsampled weights computed for {num_views} views")
                    for v, w in weights_downsampled.items():
                        logger.info(f"  View {v} (downsampled): mean={w.mean():.4f}, std={w.std():.4f}")
                    
                # =============================================
                # ============ Phase 2: Main Pass (full steps with weights) ============
                logger.info(f"[Stage 1 Weighted] Phase 2: Main pass with {original_steps} steps...")
                
                # restore完整步数
                ss_generator.inference_steps = original_steps
                
                # 重新start attention logger（如果need保存完整的 attention）
                if attention_logger is not None:
                    attention_logger.start_stage("ss")
                    attention_logger.set_num_views(num_views)
                
                # Generate初始噪声（用于保存和迭代）
                initial_noise = ss_generator._generate_noise(latent_shape_dict, image.device)
                
                # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                original_generate_noise = ss_generator._generate_noise
                def fixed_noise_generator(shape, device):
                    return {k: v.to(device) for k, v in initial_noise.items()}
                #TODO：注意一下ss_generator有没有这些属性
                ss_generator._generate_noise = fixed_noise_generator
                # =============================================
    
                # Inject multi-view support 
                # 用扩展后的权重进行完整迭代（使用指定的初始噪声）
                try:
                    with inject_weighted_multi_view_with_precomputed_weights(
                        ss_generator,
                        num_views=num_views,
                        num_steps=original_steps,
                        precomputed_weights=weights_downsampled,  # Use扩展后的权重
                        attention_logger=attention_logger,
                    ):
                        return_dict = ss_generator(
                            latent_shape_dict, image.device, *condition_args, **condition_kwargs
                        )
                finally:
                   # restoreoriginal的 _generate_noise 方法
                    ss_generator._generate_noise = original_generate_noise
                
                if not self.is_mm_dit():
                    return_dict = {"shape": return_dict}

                shape_latent = return_dict["shape"]
                logger.info(f"[Stage 1 Multi-view] Generated shape_latent shape: {shape_latent.shape}")
                ss = ss_decoder(
                    shape_latent.permute(0, 2, 1)
                    .contiguous()
                    .view(shape_latent.shape[0], 8, 16, 16, 16)
                )
                # =========================
                one_step_shape_latent = one_step_return_dict["shape"]
                one_step_ss = ss_decoder(
                    one_step_shape_latent.permute(0, 2, 1)
                    .contiguous()
                    .view(one_step_shape_latent.shape[0], 8, 16, 16, 16)
                )
                weight_manager._expanded_weights = {0: one_step_ss.reshape(-1)}
                # =========================
                logger.info(f"[Stage 1 Multi-view] Decoded sparse structure shape: {ss.shape}")
                coords = torch.argwhere(ss > 0)[:, [0, 2, 3, 4]].int()
                logger.info(f"[Stage 1 Multi-view] Extracted coords shape: {coords.shape}")

                # downsample output
                return_dict["coords_original"] = coords
                original_shape = coords.shape
                if self.downsample_ss_dist > 0:
                    coords = prune_sparse_structure(
                        coords,
                        max_neighbor_axes_dist=self.downsample_ss_dist,
                    )
                coords, downsample_factor = downsample_sparse_structure(coords)
                logger.info(
                    f"[Stage 1 Multi-view] Downsampled coords from {original_shape[0]} to {coords.shape[0]}"
                )
                return_dict["coords"] = coords
                return_dict["downsample_factor"] = downsample_factor

        ss_generator.inference_steps = prev_inference_steps
        return return_dict, weight_manager

    def sample_slat_multi_view(
        self,
        view_slat_input_dicts: List[dict],
        coords: torch.Tensor,
        inference_steps=25,
        use_distillation=False,
        mode: Literal['stochastic', 'multidiffusion'] = 'multidiffusion',
        attention_logger: Optional[Any] = None,
    ) -> sp.SparseTensor:
        """
        多视角结构化潜在生成
        
        Args:
            view_slat_input_dicts: each view的输入字典列表
            coords: 坐标（从Stage 1得到）
            inference_steps: Number of inference steps
            use_distillation: Whether to use distillation
            mode: 'stochastic' or 'multidiffusion'
        """
        from sam3d_objects.pipeline.multi_view_utils import inject_generator_multi_view
        
        image = view_slat_input_dicts[0]["image"]
        DEVICE = image.device
        slat_generator = self.models["slat_generator"]
        num_views = len(view_slat_input_dicts)
        if attention_logger is not None:
            attention_logger.start_stage("slat")
            attention_logger.set_num_views(num_views)
            attention_logger.set_view(0)
        latent_shape = (image.shape[0],) + (coords.shape[0], 8)
        logger.info(f"[Stage 2] Coords shape: {coords.shape}")
        logger.info(f"[Stage 2] Latent shape: {latent_shape}")
        prev_inference_steps = slat_generator.inference_steps
        if inference_steps:
            slat_generator.inference_steps = inference_steps
        if use_distillation:
            slat_generator.no_shortcut = False
            slat_generator.reverse_fn.strength = 0
        else:
            slat_generator.no_shortcut = True
            slat_generator.reverse_fn.strength = self.slat_cfg_strength

        logger.info(
            f"Sampling sparse latent with {num_views} views: "
            f"inference_steps={slat_generator.inference_steps}, mode={mode}"
        )

        with torch.autocast(device_type="cuda", dtype=self.dtype):
            with torch.no_grad():
                # Prepare multi-view conditions
                condition_args, condition_kwargs = self.get_multi_view_condition_input(
                    self.condition_embedders["slat_condition_embedder"],
                    view_slat_input_dicts,
                    self.slat_condition_input_mapping,
                )
                condition_args += (coords.cpu().numpy(),)
                
                # Inject multi-view support
                with inject_generator_multi_view(
                    slat_generator,
                    num_views=num_views,
                    num_steps=slat_generator.inference_steps,
                    mode=mode,
                    attention_logger=attention_logger,
                ):
                    slat = slat_generator(
                        latent_shape, DEVICE, *condition_args, **condition_kwargs
                    )
                
                logger.info(f"[Stage 2] Generated slat shape (before SparseTensor): {slat[0].shape if isinstance(slat, (list, tuple)) else slat.shape}")
                slat = sp.SparseTensor(
                    coords=coords,
                    feats=slat[0],
                ).to(DEVICE)
                slat = slat * self.slat_std.to(DEVICE) + self.slat_mean.to(DEVICE)
                logger.info(f"[Stage 2] Final slat: coords={slat.coords.shape}, feats={slat.feats.shape}")

        slat_generator.inference_steps = prev_inference_steps
        return slat

    def sample_slat_multi_view_weighted(
        self,
        view_slat_input_dicts: List[dict],
        coords: torch.Tensor,
        inference_steps=25,
        use_distillation=False,
        attention_logger: Optional[Any] = None,
        weighting_config: Optional[Any] = None,
        save_stage2_init: bool = False,
        save_stage2_init_path: Optional[Any] = None,
    ) -> sp.SparseTensor:
        """
        多视角结构化潜在生成（带加权融合，两阶段方法）
        
        流程：
        1. Warmup Pass: 跑one step 收集 attention，compute weights
        2. Main Pass: 用计算出的权重，从头start完整迭代
        
        Args:
            view_slat_input_dicts: each view的输入字典列表
            coords: 坐标（从Stage 1得到）
            inference_steps: Number of inference steps
            use_distillation: Whether to use distillation
            attention_logger: 注意力记录器
            weighting_config: 加权config
            save_stage2_init: 是否保存 Stage 2 初始 latent
            save_stage2_init_path: 保存路径
        """
        from sam3d_objects.pipeline.multi_view_weighted import (
            inject_weighted_multi_view_with_precomputed_weights,
            inject_generator_multi_view_with_collector,
            AttentionCollector,
        )
        from sam3d_objects.utils.latent_weighting import LatentWeightManager, WeightingConfig
        
        image = view_slat_input_dicts[0]["image"]
        DEVICE = image.device
        slat_generator = self.models["slat_generator"]
        num_views = len(view_slat_input_dicts)
        
        latent_shape = (image.shape[0],) + (coords.shape[0], 8)
        logger.info(f"[Stage 2 Weighted] Coords shape: {coords.shape}")
        logger.info(f"[Stage 2 Weighted] Latent shape: {latent_shape}")
        
        prev_inference_steps = slat_generator.inference_steps
        if inference_steps:
            slat_generator.inference_steps = inference_steps
        if use_distillation:
            slat_generator.no_shortcut = False
            slat_generator.reverse_fn.strength = 0
        else:
            slat_generator.no_shortcut = True
            slat_generator.reverse_fn.strength = self.slat_cfg_strength

        # Createweight manager
        if weighting_config is None:
            weighting_config = WeightingConfig()
        weight_manager = LatentWeightManager(weighting_config)

        with torch.autocast(device_type="cuda", dtype=self.dtype):
            with torch.no_grad():
                # Prepare multi-view conditions
                condition_args, condition_kwargs = self.get_multi_view_condition_input(
                    self.condition_embedders["slat_condition_embedder"],
                    view_slat_input_dicts,
                    self.slat_condition_input_mapping,
                )
                condition_args += (coords.cpu().numpy(),)
                
                # ============ Phase 1: Warmup Pass (1 step) ============
                logger.info("[Stage 2 Weighted] Phase 1: Warmup pass to collect attention...")
                
                # 临时设置为只跑 1 步
                original_steps = slat_generator.inference_steps
                slat_generator.inference_steps = 1

                # Generate初始噪声（用于保存和迭代）
                initial_noise = self.slat_generator_initial_noise 
                if initial_noise is None:
                    initial_noise = slat_generator._generate_noise(latent_shape, DEVICE)
                    self.slat_generator_initial_noise = initial_noise
                # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                original_generate_noise = slat_generator._generate_noise
                def fixed_noise_generator(shape, device):
                    return initial_noise.to(device)
                slat_generator._generate_noise = fixed_noise_generator
                
                if attention_logger is not None:
                    attention_logger.start_stage("slat")
                    attention_logger.set_num_views(num_views)
                    attention_logger.set_view(0)
                
                # Createone 临时的 attention 收集器
                attention_collector = AttentionCollector(
                    num_views=num_views,
                    target_layer=weighting_config.attention_layer,
                )
                
                # 用simple average跑一步，同时收集 attention 到内存
                with inject_generator_multi_view_with_collector(
                    slat_generator,
                    num_views=num_views,
                    num_steps=1,
                    attention_collector=attention_collector,
                    attention_logger=attention_logger,
                ):
                    _ = slat_generator(
                        latent_shape, DEVICE, *condition_args, **condition_kwargs
                    )
                
                # 从内存中的 attention compute weights
                collected_attentions = attention_collector.get_attentions()
                if collected_attentions:
                    for view_idx, attn in collected_attentions.items():
                        weight_manager.add_view_attention(view_idx, attn, step=0)
                    logger.info(f"[Stage 2 Weighted] Collected attention for {len(collected_attentions)} views")
                
                # Set downsample 映射（用于将权重从downsample维度expand tooriginal维度）
                downsample_idx = attention_collector.get_downsample_idx()
                original_coords = attention_collector.get_original_coords()
                downsampled_coords = attention_collector.get_downsampled_coords()
                
                if downsample_idx is not None:
                    weight_manager.set_downsample_mapping(
                        downsample_idx, 
                        original_coords, 
                        downsampled_coords
                    )
                    logger.info(f"[Stage 2 Weighted] Downsample mapping set")
                else:
                    logger.warning("[Stage 2 Weighted] No downsample mapping found!")
                
                # Ifneed visibility，调用相应的 callback 计算
                if weighting_config.weight_source in ["visibility", "mixed"]:
                    if weighting_config.visibility_callback is not None:
                        if downsampled_coords is not None:
                            logger.info(f"[Stage 2 Weighted] Computing visibility for {num_views} views on {downsampled_coords.shape[0]} downsampled coords...")
                            # Convert to numpy for visibility computation
                            coords_np = downsampled_coords.cpu().numpy() if hasattr(downsampled_coords, 'cpu') else downsampled_coords
                            # Get object pose (set by run_multi_view after Stage 1)
                            object_pose = weighting_config.object_pose
                            if object_pose is None:
                                logger.warning("[Stage 2 Weighted] object_pose not set! Visibility computation may fail.")
                            try:
                                visibility_matrix = weighting_config.visibility_callback(coords_np, num_views, object_pose)
                                # Convert to torch tensor
                                if not isinstance(visibility_matrix, torch.Tensor):
                                    visibility_matrix = torch.from_numpy(visibility_matrix).float()
                                weight_manager.set_visibility_matrix(visibility_matrix)
                                logger.info(f"[Stage 2 Weighted] Visibility matrix set: shape={visibility_matrix.shape}")
                            except Exception as e:
                                logger.error(f"[Stage 2 Weighted] Visibility callback failed: {e}")
                                import traceback
                                traceback.print_exc()
                                if weighting_config.weight_source == "visibility":
                                    raise  # Re-raise for visibility-only mode
                                else:
                                    logger.warning("[Stage 2 Weighted] Falling back to entropy-only weights")
                        else:
                            logger.warning("[Stage 2 Weighted] No downsampled coords available for visibility computation!")
                    else:
                        logger.warning(
                            f"[Stage 2 Weighted] weight_source={weighting_config.weight_source} requires visibility_callback, "
                            "but none provided! Falling back to entropy-only if available."
                        )
                
                # Computedownsample维度的权重
                weights_downsampled = weight_manager.compute_weights()
                
                if weights_downsampled and len(weights_downsampled) == num_views:
                    logger.info(f"[Stage 2 Weighted] Downsampled weights computed for {num_views} views")
                    for v, w in weights_downsampled.items():
                        logger.info(f"  View {v} (downsampled): mean={w.mean():.4f}, std={w.std():.4f}")
                    
                    # 扩展权重到original维度
                    weights_expanded = weight_manager.get_expanded_weights()
                    if weights_expanded:
                        logger.info(f"[Stage 2 Weighted] Expanded weights to original dimension")
                        for v, w in weights_expanded.items():
                            logger.info(f"  View {v} (expanded): shape={w.shape}, mean={w.mean():.4f}")
                else:
                    weights_expanded = None
                    logger.warning("[Stage 2 Weighted] Failed to compute weights, will use simple average")
                
                # ============ Phase 2: Main Pass (full steps with weights) ============
                logger.info(f"[Stage 2 Weighted] Phase 2: Main pass with {original_steps} steps...")
                
                # restore完整步数
                slat_generator.inference_steps = original_steps
                
                # 重新start attention logger（如果need保存完整的 attention）
                if attention_logger is not None:
                    attention_logger.start_stage("slat")
                    attention_logger.set_num_views(num_views)
                
                # Save Stage 2 初始 latent（如果need）
                if save_stage2_init and save_stage2_init_path is not None:
                    logger.info(f"[Stage 2 Weighted] Saving Stage 2 initial latent to {save_stage2_init_path}")
                    # Save所有need的info
                    stage2_init_data = {
                        "coords": coords.cpu(),
                        "initial_noise": initial_noise.cpu() if torch.is_tensor(initial_noise) else initial_noise,
                        "latent_shape": latent_shape,
                        "num_views": num_views,
                        "inference_steps": original_steps,
                        # Save条件编码（already embed 过的）
                        "condition_args": tuple(
                            arg.cpu() if torch.is_tensor(arg) else arg 
                            for arg in condition_args[:-1]  # 排除 coords numpy
                        ),
                        # Saveconfig
                        "slat_cfg_strength": self.slat_cfg_strength,
                        "use_distillation": use_distillation,
                    }
                    torch.save(stage2_init_data, save_stage2_init_path)
                    logger.info(f"[Stage 2 Weighted] Stage 2 init saved: noise shape={initial_noise.shape if torch.is_tensor(initial_noise) else 'dict'}")

                
                # 用扩展后的权重进行完整迭代（使用指定的初始噪声）
                try:
                    with inject_weighted_multi_view_with_precomputed_weights(
                        slat_generator,
                        num_views=num_views,
                        num_steps=original_steps,
                        precomputed_weights=weights_expanded,  # Use扩展后的权重
                        attention_logger=attention_logger,
                    ):
                        slat = slat_generator(
                            latent_shape, DEVICE, *condition_args, **condition_kwargs
                        )
                finally:
                    # restoreoriginal的 _generate_noise 方法
                    slat_generator._generate_noise = original_generate_noise
                
                logger.info(f"[Stage 2 Weighted] Generated slat shape: {slat[0].shape if isinstance(slat, (list, tuple)) else slat.shape}")
                slat = sp.SparseTensor(
                    coords=coords,
                    feats=slat[0],
                ).to(DEVICE)
                slat = slat * self.slat_std.to(DEVICE) + self.slat_mean.to(DEVICE)
                logger.info(f"[Stage 2 Weighted] Final slat: coords={slat.coords.shape}, feats={slat.feats.shape}")

        slat_generator.inference_steps = prev_inference_steps
        return slat, weight_manager

    def select_views_weighted(
        self,
        view_ss_input_dicts: List[dict],
        max_view_num: int,
        weighting_config: None,
    ) -> List[int]:
        """
        根据权重选择有效视图
        
        Args:
            view_ss_input_dicts: each view的 sparse structure input dict
            max_view_num: 最大视图数
        
        Returns:
            List[int]: 选中的视图索引
        """
        from sam3d_objects.pipeline.multi_view_weighted import (
            inject_generator_multi_view_with_collector,
            AttentionCollector,
        )
        from sam3d_objects.utils.latent_weighting import LatentWeightManager, WeightingConfig
        import copy
        
        ss_generator = self.models["ss_generator"]
        num_views = len(view_ss_input_dicts)

        image = view_ss_input_dicts[0]["image"]
        bs = image.shape[0]
        
        #===================================
        # Createweight manager
        if weighting_config is None:
            weighting_config = WeightingConfig()
        weight_manager = LatentWeightManager(weighting_config)
        #===================================

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                if self.is_mm_dit():
                    latent_shape_dict = {
                        k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                        for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
                    }
                    logger.info(f"[Stage 1] Latent shape (MM-DiT): {latent_shape_dict}")
                else:
                    latent_shape_dict = (bs,) + (4096, 8)
                    logger.info(f"[Stage 1] Latent shape: {latent_shape_dict}")
                
                initial_noise = ss_generator._generate_noise(latent_shape_dict, image.device)
                self.ss_generator_initial_noise = initial_noise
                # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                original_generate_noise = ss_generator._generate_noise
                def fixed_noise_generator(shape, device):
                    return {k: v.to(device) for k, v in initial_noise.items()}
                #TODO：注意一下ss_generator有没有这些属性
                ss_generator._generate_noise = fixed_noise_generator

                # Prepare multi-view conditions
                condition_args, condition_kwargs = self.get_multi_view_condition_input(
                    self.condition_embedders["ss_condition_embedder"],
                    view_ss_input_dicts,
                    self.ss_condition_input_mapping,
                )

                # =============================================
                # ============ Phase 1: Warmup Pass (1 step) ============
                logger.info("Warmup pass to collect attention...")
                
                # 临时设置为只跑 1 步
                original_steps = ss_generator.inference_steps
                ss_generator.inference_steps = 1
                
                # Createone 临时的 attention 收集器
                attention_collector = AttentionCollector(
                    num_views=num_views,
                    target_layer=weighting_config.attention_layer,
                    target_mot_part="shape",
                )

                original_blocks = list(ss_generator.reverse_fn.backbone.blocks)
                ss_generator.reverse_fn.backbone.blocks = ss_generator.reverse_fn.backbone.blocks[:weighting_config.attention_layer+1]

                # 用simple average跑一步，同时收集 attention 到内存
                with inject_generator_multi_view_with_collector(
                    ss_generator,
                    num_views=num_views,
                    num_steps=1,
                    attention_collector=attention_collector,
                ):
                    _ = ss_generator(
                        latent_shape_dict, image.device, *condition_args, **condition_kwargs
                    )

                ss_generator.inference_steps = original_steps
                ss_generator.reverse_fn.backbone.blocks = torch.nn.ModuleList(original_blocks)
                ss_generator._generate_noise = original_generate_noise
                
                # 从内存中的 attention compute weights
                collected_attentions = attention_collector.get_attentions()
                for view_idx, attn in collected_attentions.items():
                    weight_manager.add_view_attention(view_idx, attn, step=0)
                #logger.info(f"[Stage 1 Weighted] Collected attention for {len(collected_attentions)} views")
                
                # Computedownsample维度的权重
                per_view_weight = weight_manager.compute_weights()
                per_view_weight = torch.stack([per_view_weight[k] for k in sorted(per_view_weight.keys())],dim=0)
                weight_accumulation = per_view_weight[0].clone() # N
                valid_view_ids = [0]
                per_view_weight[0] = 0.0
                for _ in range(1, max_view_num):
                    score = torch.mean(per_view_weight / (weight_accumulation.unsqueeze(0) + 1e-6), dim=-1)
                    max_weight_viewidx = torch.argmax(score)
                    # # 如果接下来的所有视角都不能提供更多的信息，就不再添加新的视角
                    # if score[max_weight_viewidx] < 0.5:
                    #     break
                    weight_accumulation = weight_accumulation + per_view_weight[max_weight_viewidx]
                    per_view_weight[max_weight_viewidx] = 0.0
                    valid_view_ids.append(max_weight_viewidx)

        return sorted(valid_view_ids)
    
    def slat_attn_for_all_views(
        self,
        view_slat_input_dicts: List[dict],
        view_ss_input_dicts: List[dict],
        coords: torch.Tensor, #[M] 
        weighting_config: Optional[Any] = None,
        attention_logger: Optional[Any] = None,
    ):
        from sam3d_objects.pipeline.multi_view_weighted import (
            inject_generator_multi_view_with_collector,
            AttentionCollector,
        )
        from sam3d_objects.utils.latent_weighting import LatentWeightManager, WeightingConfig
        
        slat_generator = self.models["slat_generator"]
        num_views = len(view_slat_input_dicts)

        image = view_slat_input_dicts[0]["image"]
        DEVICE = image.device
        slat_generator = self.models["slat_generator"]
        num_views = len(view_slat_input_dicts)

        latent_shape = (image.shape[0],) + (coords.shape[0], 8)
        
        #===================================
        # Createweight manager
        if weighting_config is None:
            weighting_config = WeightingConfig()
        weighting_config.entropy_alpha = 2.0
        weighting_config.weight_source = "stats"
        weighting_config.across_latents = True
        weight_manager = LatentWeightManager(weighting_config)
        #===================================

        if attention_logger is not None:
            attention_logger.start_stage("slat")
            attention_logger.set_num_views(num_views)
            attention_logger.set_view(0)

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                 # Generate初始噪声（用于保存和迭代）
                initial_noise = self.slat_generator_initial_noise 
                if initial_noise is None:
                    initial_noise = slat_generator._generate_noise(latent_shape, DEVICE)
                    self.slat_generator_initial_noise = initial_noise
                # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                original_generate_noise = slat_generator._generate_noise
                def fixed_noise_generator(shape, device):
                    return initial_noise.to(device)
                slat_generator._generate_noise = fixed_noise_generator

                # Prepare multi-view conditions
                condition_args, condition_kwargs = self.get_multi_view_condition_input(
                    self.condition_embedders["slat_condition_embedder"],
                    view_slat_input_dicts,
                    self.slat_condition_input_mapping,
                )
                condition_args += (coords.cpu().numpy(),)

                # =============================================
                # ============ Phase 1: Warmup Pass (1 step) ============
                logger.info("Warmup pass to collect attention...")
                
                # 临时设置为只跑 1 步
                original_steps = slat_generator.inference_steps
                slat_generator.inference_steps = 1
                
                # Createone 临时的 attention 收集器
                attention_collector = AttentionCollector(
                    num_views=num_views,
                    target_layer=weighting_config.attention_layer,
                )

                original_blocks = list(slat_generator.reverse_fn.backbone.blocks)
                slat_generator.reverse_fn.backbone.blocks = slat_generator.reverse_fn.backbone.blocks[:weighting_config.attention_layer+1]

                # 用simple average跑一步，同时收集 attention 到内存
                with inject_generator_multi_view_with_collector(
                    slat_generator,
                    num_views=num_views,
                    num_steps=1,
                    attention_collector=attention_collector,
                    attention_logger=attention_logger,
                ):
                    _ = slat_generator(
                        latent_shape, DEVICE, *condition_args, **condition_kwargs
                    )

                slat_generator.inference_steps = original_steps
                slat_generator.reverse_fn.backbone.blocks = torch.nn.ModuleList(original_blocks)
                slat_generator._generate_noise = original_generate_noise
                
                # 从内存中的 attention compute weights
                collected_attentions = attention_collector.get_attentions()
                if collected_attentions:
                    for view_idx, attn in collected_attentions.items():
                        weight_manager.add_view_attention(view_idx, attn, step=0)
                    logger.info(f"[Raw Pose Estimate] Collected attention for {len(collected_attentions)} views")

                # Set downsample 映射（用于将权重从downsample维度expand tooriginal维度）
                downsample_idx = attention_collector.get_downsample_idx()
                original_coords = attention_collector.get_original_coords()
                downsampled_coords = attention_collector.get_downsampled_coords()

                if downsample_idx is not None:
                    weight_manager.set_downsample_mapping(
                        downsample_idx, 
                        original_coords, 
                        downsampled_coords
                    )
                else:
                    logger.warning("[Raw Pose Estimate] No downsample mapping found!")
                
                # Computedownsample维度的权重
                weights_downsampled = weight_manager.compute_weights(across_latents=True)
                
                if weights_downsampled and len(weights_downsampled) == num_views:
                    # 扩展权重到original维度
                    weights_expanded = weight_manager.get_expanded_weights()
                else:
                    weights_expanded = None
                    logger.warning("[Raw Pose Estimate] Failed to compute weights, will use simple average")
                
        volume_regist_dicts = []
        for i, ss_input_dict in enumerate(view_ss_input_dicts):
            # add raw points
            pts = ss_input_dict["raw_pointmap"]
            mask = ss_input_dict["rgb_image_mask"]
            K = ss_input_dict["intrinsic"]
            weight = weights_expanded[i][..., 0]

            # add voxel pose in rendered image
            pos = weights_expanded[i][..., 1:] # h, w
            bbox = ss_input_dict["bbox"] # w0, h0, w1, h1
            pos[..., 1] = pos[..., 1] * (bbox[2] - bbox[0]) + bbox[0]
            pos[..., 0] = pos[..., 0] * (bbox[3] - bbox[1]) + bbox[1]

            volume_regist_dicts.append({
                "pts": pts[0].to(DEVICE), # [3, H, W]
                "mask": mask[0,0].to(DEVICE), # [H, W]
                "weight": weight.to(DEVICE), # [N] N is volume num
                "pos": pos.to(DEVICE),
                "K": K.to(DEVICE),
            })

        # 保存物体attn分布可视化数据，使用viz_attn_layout.py进行可视化
        # Debug：visualize attention distribution, use viz_attn_layout.py
        masks, poses_rgb, poses_obj, weights, attn_map = [], [], [], [], []
        for i, ss_input_dict in enumerate(view_ss_input_dicts):
            mask = ss_input_dict["rgb_image_mask"]

            downsample_pos = weights_downsampled[i][..., 1:].clone() # h, w
            bbox = ss_input_dict["bbox"] # w0, h0, w1, h1
            downsample_pos[..., 1] = downsample_pos[..., 1] * (bbox[2] - bbox[0]) + bbox[0]
            downsample_pos[..., 0] = downsample_pos[..., 0] * (bbox[3] - bbox[1]) + bbox[1]

            masks.append(mask[0,0])
            poses_rgb.append(downsample_pos)
            poses_obj.append(weights_downsampled[i][..., 1:])
            weights.append(weights_downsampled[i][..., 0])
            attn_map.append(collected_attentions[i][0])

        masks = torch.stack(masks)
        poses_rgb = torch.stack(poses_rgb)
        poses_obj = torch.stack(poses_obj)
        weights = torch.stack(weights)
        attn_map = torch.stack(attn_map)

        downsampled_coords_xyz = downsampled_coords[:, 1:] / 32
        save_voxel_attention_data(downsampled_coords_xyz, weights, poses_obj, poses_rgb, collected_attentions, masks, filename="voxel_attn_data.npz")
        exit(0)
        return volume_regist_dicts #[dict(rotation,translation,scale)]
    
    def opt_pose_for_all_view_seq(
        self,
        first_view_pose: dict,
        volume_regist_dicts: List[dict], 
        coords: torch.Tensor, #[M] 
    ):
        from sam3d_objects.utils.visible_volume_seq import VolumeOptimizer
        device = coords.device

        num_view = len(volume_regist_dicts)

        weights = torch.stack([regist_dict["weight"] for regist_dict in volume_regist_dicts])
        uv = torch.stack([regist_dict["pos"] for regist_dict in volume_regist_dicts])
        masks = torch.stack([regist_dict["mask"] for regist_dict in volume_regist_dicts])
        pts = torch.stack([regist_dict["pts"] for regist_dict in volume_regist_dicts])
        Ks = torch.stack([regist_dict["K"] for regist_dict in volume_regist_dicts])

        render_size = pts.shape[-1]
        depths = pts[:, 2,...].to(device)
        masks = (masks > 0.1).to(device)

        all_view_poses = [first_view_pose.copy() for _ in range(num_view)]

        visible_volume_getter = VolumeOptimizer(coords[...,1:], weights, Ks=Ks, init_poses=all_view_poses, render_size=render_size)
        poses = visible_volume_getter.get_pose(masks, depths, uv)
        
        return poses

    def sample_poses_for_all_views(
        self, 
        view_ss_input_dicts: List[dict], 
        ss_return_dicts: dict,
        inference_steps=None, 
    ) -> List[dict]:
        # all_view_poses_raw: Dict with keys like 'scale', 'translation', etc.
        #         Each value has shape (num_views, batch, ...)
        # !! Assume the image must be continued, which means neighbor images has close pose
        ss_generator = self.models["ss_generator"]
        num_views = len(view_ss_input_dicts)

        prev_inference_steps = ss_generator.inference_steps
        if inference_steps:
            ss_generator.inference_steps = inference_steps

        image = view_ss_input_dicts[0]["image"]
        bs = image.shape[0]

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                latent_shape_dict = {
                    k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                    for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
                }
                del latent_shape_dict["shape"]
                lst = ss_generator.reverse_fn.backbone.input_latent_mappings
                lst[:] = [x for x in lst if x != "shape"]
                first_view_pose_dict = {k:v for k,v in ss_return_dicts.items() if k in lst}
                logger.info(f"[Stage 1.5] Poses for all {num_views} views")

                # Prepare multi-view conditions
                condition_args, _ = self.get_multi_view_condition_input(
                    self.condition_embedders["ss_condition_embedder"],
                    view_ss_input_dicts,
                    self.ss_condition_input_mapping,
                )

                original_generate_noise = ss_generator._generate_noise
                if self.ss_generator_initial_noise is not None:
                    # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                    def fixed_noise_generator(shape, device):
                        return {k: v.to(device) for k, v in self.ss_generator_initial_noise.items() if k != "shape"}
                    #TODO：注意一下ss_generator有没有这些属性
                    ss_generator._generate_noise = fixed_noise_generator
                
                # Inject multi-view support TODO: add batch support
                initial_step = (ss_generator.inference_steps - self.pose_sample_step) if self.pose_sample_step else 0 # 10 must be consistent with ss
                freeze_keys = ["scale"]
                return_dicts = [first_view_pose_dict]
                for view_idx in range(1, num_views):
                    condition = condition_args[0][view_idx]
                    pt_scale_view = view_ss_input_dicts[view_idx].get("pointmap_scale", None)
                    pt_scale_last_view = view_ss_input_dicts[view_idx-1].get("pointmap_scale", None)
                    x_1 = {k: v.clone() for k, v in return_dicts[-1].items()}
                    x_1["scale"] = x_1["scale"] + torch.log(pt_scale_last_view / pt_scale_view) # keep the final scale same
                    return_dict = ss_generator(
                        latent_shape_dict,
                        image.device,
                        condition,
                        **{
                            "x_1": x_1,
                            "start_step": initial_step,
                            "freeze_keys": freeze_keys,
                            "use_cache": True
                        },
                    )
                    return_dicts.append(return_dict)
                
                ss_generator._generate_noise = original_generate_noise
                lst.append("shape")
                
        logger.info(f"[Stage 1.5] Finish!")
        ss_generator.inference_steps = prev_inference_steps
        return return_dicts

    def sample_poses_for_all_views_with_optimization(
        self, 
        view_ss_input_dicts: List[dict], 
        ss_return_dicts: dict,
        volume_regist_dicts: List[dict],
        coords: torch.Tensor, #[M] 
        fov: float,
        inference_steps=None, 
        chunck_size=20, # 必须大于3
    ) -> List[dict]:
        # all_view_poses_raw: Dict with keys like 'scale', 'translation', etc.
        #         Each value has shape (num_views, batch, ...)
        # !! Assume the image must be continued, which means neighbor images has close pose
        from sam3d_objects.utils.visible_volume_seq import VolumeOptimizer

        ss_generator = self.models["ss_generator"]
        num_views = len(view_ss_input_dicts)

        prev_inference_steps = ss_generator.inference_steps
        if inference_steps:
            ss_generator.inference_steps = inference_steps
        
        device = coords.device

        image = view_ss_input_dicts[0]["image"]
        bs = image.shape[0]

        weights = torch.stack([regist_dict["weight"] for regist_dict in volume_regist_dicts])
        masks = torch.stack([regist_dict["mask"] for regist_dict in volume_regist_dicts])
        pts = torch.stack([regist_dict["pts"] for regist_dict in volume_regist_dicts])
        pts = F.interpolate(
                    pts, 
                    size=(128, 128), 
                    mode='bilinear', 
                    align_corners=True
                ) # (B, 3, H, W)
        depths = pts[:, 2,...].to(device)
        masks = F.interpolate(
            masks.unsqueeze(1).float(), # 必须先转为 float
            size=(128, 128), 
            mode='nearest' # 使用 nearest 可以保持掩码的二值性（0 或 1），不会产生中间模糊值
        ).squeeze(1) # (B, H, W)
        masks = (masks > 0.1).to(device)

        with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
            latent_shape_dict = {
                k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
            }
            del latent_shape_dict["shape"]
            lst = ss_generator.reverse_fn.backbone.input_latent_mappings
            lst[:] = [x for x in lst if x != "shape"]
            first_view_pose_dict = {k:v for k,v in ss_return_dicts.items() if k in lst}
            logger.info(f"[Stage 1.5] Poses for all {num_views} views")

            # Prepare multi-view conditions
            condition_args, _ = self.get_multi_view_condition_input(
                self.condition_embedders["ss_condition_embedder"],
                view_ss_input_dicts,
                self.ss_condition_input_mapping,
            )

            original_generate_noise = ss_generator._generate_noise
            if self.ss_generator_initial_noise is not None:
                # 临时替换 _generate_noise 方法，让它返回我们预先生成的噪声
                def fixed_noise_generator(shape, device):
                    return {k: v.to(device) for k, v in self.ss_generator_initial_noise.items() if k != "shape"}
                #TODO：注意一下ss_generator有没有这些属性
                ss_generator._generate_noise = fixed_noise_generator
        
            # Inject multi-view support TODO: add batch support
            initial_step = (ss_generator.inference_steps - self.pose_sample_step) if self.pose_sample_step else 0 # 10 must be consistent with ss
            freeze_keys = ["scale"]
            return_dicts = [first_view_pose_dict]
            chunck_start = 0
            for view_idx in range(1, num_views):
                condition = condition_args[0][view_idx]
                pt_scale_view = view_ss_input_dicts[view_idx].get("pointmap_scale", None)
                pt_scale_last_view = view_ss_input_dicts[view_idx-1].get("pointmap_scale", None)
                x_1 = {k: v.clone() for k, v in return_dicts[-1].items()}
                x_1["scale"] = x_1["scale"] + torch.log(pt_scale_last_view / pt_scale_view) # keep the final scale same

                with torch.no_grad():
                    return_dict = ss_generator(
                        latent_shape_dict,
                        image.device,
                        condition,
                        **{
                            "x_1": x_1,
                            "start_step": initial_step,
                            "freeze_keys": freeze_keys,
                            "use_cache": True
                        },
                    ) # translation scale
                    return_dicts.append(return_dict)

                if view_idx % chunck_size == 0 or view_idx==num_views-1: # conduct optimize 
                    raw_poses = self._decode_all_view_poses(return_dicts[chunck_start:view_idx+1], view_ss_input_dicts[chunck_start:view_idx+1])
                    visible_volume_getter = VolumeOptimizer(coords[...,1:], weights[chunck_start:view_idx+1], init_poses=raw_poses, init_fov=fov)
                    poses = visible_volume_getter.get_pose(masks[chunck_start:view_idx+1], depths[chunck_start:view_idx+1], freeze_scale=chunck_start>0)
                    encoded_pose = self._encode_all_view_poses(poses)
                    return_dicts[chunck_start:view_idx+1] = encoded_pose
                    chunck_start = view_idx - 2 # 保留这一chunck的最后三帧用作下一次chunck优化

            ss_generator._generate_noise = original_generate_noise
            lst.append("shape")
                
        logger.info(f"[Stage 1.5] Finish!")
        ss_generator.inference_steps = prev_inference_steps
        return return_dicts
        
    
    def run_multi_view_sequential_input(
        self,
        view_images: List[Union[np.ndarray, Image.Image]],
        view_masks: List[Optional[Union[None, np.ndarray, Image.Image]]] = None,
        view_pointmaps: Optional[List[Optional[np.ndarray]]] = None,  # 外部 pointmap
        num_samples: int = 1,
        max_view_num: int = 7,
        seed: Optional[int] = None,
        stage1_inference_steps: Optional[int] = None,
        stage2_inference_steps: Optional[int] = None,
        use_stage1_distillation: bool = False,
        use_stage2_distillation: bool = False,
        decode_formats: Optional[List[str]] = None,
        with_mesh_postprocess: bool = True,
        with_texture_baking: bool = True,
        use_vertex_color: bool = False,
        stage1_only: bool = False,
        mode: Literal['stochastic', 'multidiffusion'] = 'multidiffusion',
        attention_logger: Optional[Any] = None,
        weighting_config: Optional[Any] = None,  # Weighting config
        save_stage2_init: bool = False,  # Whether to save Stage 2 initial latent
        save_stage2_init_path: Optional[Any] = None,  # Save path
    ) -> dict:
        """
        Main multi-view inference function
        
        Args:
            view_images: each view的图像列表
            view_masks: each view的掩码列表（可选）
            view_pointmaps: each view的外部 pointmap 列表（可选）
                - 格式: (3, H, W) 的 numpy array，PyTorch3D 坐标系
                - 如果提供，将使用外部 pointmap 而不是内置深度模型计算
                - can来自 DA3 等外部深度估计模型
            num_samples: 生成样本数
            seed: 随机种子
            stage1_inference_steps: Stage 1推理步数
            stage2_inference_steps: Stage 2推理步数
            use_stage1_distillation: 是否使用Stage 1蒸馏
            use_stage2_distillation: 是否使用Stage 2蒸馏
            decode_formats: 解码格式
            with_mesh_postprocess: 是否进行网格后处理
            with_texture_baking: 是否进行纹理烘焙
            use_vertex_color: Whether to use vertex color
            stage1_only: Whether to only run Stage 1
            mode: 'stochastic' or 'multidiffusion'
        """
        num_views = len(view_images)
        if view_masks is None:
            view_masks = [None] * num_views
        assert len(view_masks) == num_views, "Number of masks must match number of images"
        
        # Process外部 pointmap
        if view_pointmaps is not None:
            assert len(view_pointmaps) == num_views, "Number of pointmaps must match number of images"
            logger.info(f"Using external pointmaps for {sum(1 for p in view_pointmaps if p is not None)}/{num_views} views")
        else:
            view_pointmaps = [None] * num_views
        
        if seed is not None:
            torch.manual_seed(seed)
        
        logger.info(f"Running multi-view inference with {num_views} views, mode={mode}")
        
        # 预处理each view
        # Note：need先将mask合并到图像的alpha通道，then调用preprocess_image
        view_ss_input_dicts = []
        view_slat_input_dicts = []
        pointmaps: List[torch.Tensor] = []
        input_idx_map = []
        for i, (image, mask, ext_pointmap) in enumerate(zip(view_images, view_masks, view_pointmaps)):
            logger.info(f"Preprocessing view {i+1}/{num_views}")
            
            # 将mask合并到图像的alpha通道（RGBA格式）
            # Ifimagealready是RGBA格式（从mask的alpha通道加载），maskpossible是None
            if mask is not None:
                # 确保image是numpy数组
                if isinstance(image, Image.Image):
                    image = np.array(image)
                else:
                    image = np.array(image)
                
                # 确保mask是numpy数组
                mask = np.array(mask)

                # 判断mask是否有可见的像素，没有的话就过滤掉
                if mask.sum() == 0:
                    continue
                
                # Ifmask是bool类型，转换为uint8
                if mask.dtype == bool:
                    mask = mask.astype(np.uint8) * 255
                elif mask.dtype != np.uint8:
                    # Ifmask是0-1范围的float，转换为0-255
                    if mask.max() <= 1.0:
                        mask = (mask * 255).astype(np.uint8)
                    else:
                        mask = mask.astype(np.uint8)
                
                if mask.ndim == 2:
                    mask = mask[..., None]
                
                # 合并mask到alpha通道
                if image.shape[-1] == 3:  # RGB
                    rgba_image = np.concatenate([image, mask], axis=-1).astype(np.uint8)
                elif image.shape[-1] == 4:  # already是RGBA，替换alpha通道
                    rgba_image = np.concatenate([image[..., :3], mask], axis=-1).astype(np.uint8)
                else:
                    raise ValueError(f"Unexpected image shape: {image.shape}")
            else:
                # If没有mask，假设imagealready是RGBA格式
                if isinstance(image, Image.Image):
                    rgba_image = np.array(image)
                else:
                    rgba_image = np.array(image)
            
            # Convert为PIL Image（preprocess_imageneed）
            rgba_image_pil = Image.fromarray(rgba_image)
            
            # 调用preprocess_image（注意：InferencePipelinePointMapneedpointmap）
            # 先检查是否是InferencePipelinePointMap
            if hasattr(self, 'compute_pointmap'):
                # 这是InferencePipelinePointMap，need计算或使用外部pointmap
                if ext_pointmap is not None:
                    # Use外部提供的 pointmap（来自 DA3 等）
                    # ext_pointmap 格式: (3, H, W) numpy array
                    # 
                    # 重要：need调用 compute_pointmap 来应用坐标变换！
                    # compute_pointmap 会：
                    #   1. 对 DA3 pointmap 翻转 Y 和 Z（使其与 MoGe original输出一致）
                    #   2. 应用 camera_to_pytorch3d_camera 变换
                    #   3. 返回 PyTorch3D 空间的 pointmap
                    #logger.info(f"  View {i+1}: Using external pointmap, shape={ext_pointmap.shape}")
                    ext_pointmap_tensor = torch.from_numpy(ext_pointmap).float()
                    pointmap_dict = self.compute_pointmap(rgba_image_pil, pointmap=ext_pointmap_tensor)
                    pointmap = pointmap_dict["pointmap"]
                else:
                    # 用内置模型计算 pointmap
                    pointmap_dict = self.compute_pointmap(rgba_image_pil, pointmap=None) # pts_color:[3,H,W]0-1,pointmap:[3,H,W]
                    pointmap = pointmap_dict["pointmap"]
                
                pointmaps.append(pointmap)
                
                # Save真实尺度的 pointmap（用于visualization对齐）
                # Note：此时 pointmap already在 PyTorch3D 空间，无论是 MoGe 还是 DA3
                # if pointmap is not None:
                #     pointmap_metric = pointmap.detach()
                #     if hasattr(type(self), "_down_sample_img"):
                #         pointmap_metric = type(self)._down_sample_img(pointmap_metric)
                #     pointmap_metric = pointmap_metric.cpu().permute(1, 2, 0)  # HxWx3
                #     raw_view_pointmaps.append(pointmap_metric.numpy())
                
                ss_input_dict = self.preprocess_image(
                    rgba_image_pil, self.ss_preprocessor, pointmap=pointmap
                )
                slat_input_dict = self.preprocess_image(
                    rgba_image_pil, self.slat_preprocessor
                )
                
            else:
                # 这是InferencePipeline，不needpointmap
                if ext_pointmap is not None:
                    logger.warning(f"View {i+1}: External pointmap provided but pipeline doesn't support it (not InferencePipelinePointMap)")
                ss_input_dict = self.preprocess_image(
                    rgba_image_pil, self.ss_preprocessor
                )
                slat_input_dict = self.preprocess_image(
                    rgba_image_pil, self.slat_preprocessor
                )
            
            view_ss_input_dicts.append(ss_input_dict)
            view_slat_input_dicts.append(slat_input_dict)
            input_idx_map.append(i)
        
        # Stage 0: 过滤掉冗余的 view
        valid_view_ids = None
        if len(view_ss_input_dicts) > max_view_num:
            logger.warning(f"Input view num exceed the upper bound, using attn weight to select {max_view_num} views")
            valid_view_ids = self.select_views_weighted(view_ss_input_dicts, max_view_num, weighting_config)
            valid_view_ss_input_dicts = [view_ss_input_dicts[i] for i in valid_view_ids]
            valid_view_slat_input_dicts = [view_slat_input_dicts[i] for i in valid_view_ids]   
        else:
            valid_view_ids = list(range(len(view_ss_input_dicts)))
            valid_view_ss_input_dicts = view_ss_input_dicts
            valid_view_slat_input_dicts = view_slat_input_dicts
        
        # Stage 1: 生成稀疏结构
        logger.info("Stage 1: Sampling sparse structure...")
        weight_manager_stage1 = None
        # if weighting_config is not None:
        #     # Use加权融合
        #     logger.info("Using weighted multi-view fusion")
        #     # 这一阶段不使用visibility来计算权重
        #     #TODO: 设置weight查看一下效果
        #     ss_return_dict, weight_manager_stage1 = self.sample_sparse_structure_multi_view_weighted(
        #         view_ss_input_dicts,
        #         inference_steps=stage1_inference_steps,
        #         use_distillation=use_stage1_distillation,
        #         attention_logger=attention_logger,
        #         weighting_config=weighting_config,
        #     )
        # else:
        #Useoriginal的simple average融合
        ss_return_dict = self.sample_sparse_structure_multi_view(
            valid_view_ss_input_dicts,
            inference_steps=stage1_inference_steps,
            use_distillation=use_stage1_distillation,
            mode=mode,
            attention_logger=attention_logger,
        )

        # Stage 2: 生成结构化潜在
        coords = ss_return_dict["coords"]
    
        first_view_pose = self.pose_decoder(ss_return_dict)
        raw_pose_list, weight_manager_pose = self.estimate_raw_poses_for_all_views(view_slat_input_dicts, view_ss_input_dicts, first_view_pose, coords, weighting_config)
        
        # 使用归一化后的几何进行可视化
        # all_view_poses_decoded = raw_pose_list

        # 使用归一化前的几何进行可视化
        pose_encoded_list = self._encode_all_view_poses(raw_pose_list) # 先编码再解码目的是让pose解除归一化
        all_view_poses_decoded = self._decode_all_view_poses( 
            pose_encoded_list,
            view_ss_input_dicts,
        )
        # pose_return_dict = self.sample_poses_for_all_views(view_ss_input_dicts, ss_return_dict, stage1_inference_steps)
        # all_view_poses_decoded = self._decode_all_view_poses(
        #     pose_return_dict,
        #     view_ss_input_dicts,
        # )
        ss_return_dict["all_view_poses_decoded"] = all_view_poses_decoded
        logger.info(f"[Multi-view] Decoded poses for {len(all_view_poses_decoded)} views")
        
        if "scale" in ss_return_dict:
            logger.info(f"Rescaling scale by {ss_return_dict['downsample_factor']}")
            ss_return_dict["scale"] = ss_return_dict["scale"] * ss_return_dict["downsample_factor"]
        
        # clear cache stored in "sample_sparse_structure_multi_view"
        del self.models["ss_generator"]
        gc.collect()
        torch.cuda.empty_cache()

        logger.info("Stage 2: Sampling structured latent...")
        
        weight_manager_stage2 = None
        if weighting_config is not None:
            # Use加权融合
            logger.info("Using weighted multi-view fusion")
            slat, weight_manager_stage2 = self.sample_slat_multi_view_weighted(
                valid_view_slat_input_dicts,
                coords,
                inference_steps=stage2_inference_steps,
                use_distillation=use_stage2_distillation,
                attention_logger=attention_logger,
                weighting_config=weighting_config,
                save_stage2_init=save_stage2_init,
                save_stage2_init_path=save_stage2_init_path,
            )
        else:
            # Useoriginal的simple average融合
            slat = self.sample_slat_multi_view(
                valid_view_slat_input_dicts,
                coords,
                inference_steps=stage2_inference_steps,
                use_distillation=use_stage2_distillation,
                mode=mode,
                attention_logger=attention_logger,
            )
        
        # Decode
        outputs = self.decode_slat(
            slat, self.decode_formats if decode_formats is None else decode_formats
        )
        outputs = self.postprocess_slat_output(
            outputs, with_mesh_postprocess, with_texture_baking, use_vertex_color
        )
        logger.info("Finished!")
        
        result = {
            **ss_return_dict,
            **outputs,
            "view_ss_input_dicts": valid_view_ss_input_dicts,  # Save以便 overlay 使用
            "valid_view_ids": valid_view_ids,
        }
        
        result["input_pointmaps"] = [ss["pointmap"][0] for ss in view_ss_input_dicts] # [pointmap: (3, H, W)]
        result["input_rgbs"] = [ss["image"][0] for ss in view_ss_input_dicts] # [image: (3, H, W)]
        result["raw_pointmaps"] = pointmaps
        
        return result

    def run_multi_view(
        self,
        view_images: List[Union[np.ndarray, Image.Image]],
        view_masks: List[Optional[Union[None, np.ndarray, Image.Image]]],
        view_pointmaps: Optional[List[Optional[np.ndarray]]],  # 外部 pointmap
        view_Ks: Optional[List[torch.Tensor]] = None,
        view_depths: Optional[List[torch.Tensor]] = None,
        max_view_num: int = 7,
        seed: Optional[int] = None,
        stage1_inference_steps: Optional[int] = None,
        stage2_inference_steps: Optional[int] = None,
        use_stage1_distillation: bool = False,
        use_stage2_distillation: bool = False,
        decode_formats: Optional[List[str]] = None,
        with_mesh_postprocess: bool = True,
        with_texture_baking: bool = True,
        use_vertex_color: bool = False,
        hand_pose: List = None,
        mode: Literal['stochastic', 'multidiffusion'] = 'multidiffusion',
        attention_logger: Optional[Any] = None,
        weighting_config: Optional[Any] = None,  # Weighting config
        save_stage2_init: bool = False,  # Whether to save Stage 2 initial latent
        save_stage2_init_path: Optional[Any] = None,  # Save path
        requrie_all_view_poses: bool = False, # Whether to return all view pose
    ) -> dict:
        """
        Main multi-view inference function
        
        Args:
            view_images: each view的图像列表
            view_masks: each view的掩码列表
            view_pointmaps: each view的外部 pointmap 列表
                - 格式: (3, H, W) 的 numpy array，PyTorch3D 坐标系
                - 如果提供，将使用外部 pointmap 而不是内置深度模型计算
                - 来自 DA3 等外部深度估计模型
            seed: 随机种子
            stage1_inference_steps: Stage 1推理步数
            stage2_inference_steps: Stage 2推理步数
            use_stage1_distillation: 是否使用Stage 1蒸馏
            use_stage2_distillation: 是否使用Stage 2蒸馏
            decode_formats: 解码格式
            with_mesh_postprocess: 是否进行网格后处理
            with_texture_baking: 是否进行纹理烘焙
            use_vertex_color: Whether to use vertex color
            stage1_only: Whether to only run Stage 1
            mode: 'stochastic' or 'multidiffusion'
        """
        num_views = len(view_images)
        if seed is not None:
            torch.manual_seed(seed)
        logger.info(f"Running multi-view inference with {num_views} views, mode={mode}")
        right_hand_pose = hand_pose[0] if hand_pose[0] else [None]*num_views
        left_hand_pose = hand_pose[1] if hand_pose[1] else [None]*num_views

        def get_rgba(image, mask):            
            # ===== Mask =====
            # 将mask合并到图像的alpha通道（RGBA格式）
            # Ifimagealready是RGBA格式（从mask的alpha通道加载），maskpossible是None
            # 确保image是numpy数组
            if isinstance(image, Image.Image):
                image = np.array(image)
            else:
                image = np.array(image)

            mask = np.array(mask)
            if mask.sum() == 0:
                return None
            if mask.dtype == bool:
                mask = mask.astype(np.uint8) * 255
            elif mask.dtype != np.uint8:
                if mask.max() <= 1.0:
                    mask = (mask * 255).astype(np.uint8)
                else:
                    mask = mask.astype(np.uint8)
                
            if mask.ndim == 2:
                mask = mask[..., None]
                
            if image.shape[-1] == 3:  # RGB
                rgba_image = np.concatenate([image, mask], axis=-1).astype(np.uint8)
            elif image.shape[-1] == 4:  # already是RGBA，替换alpha通道
                rgba_image = np.concatenate([image[..., :3], mask], axis=-1).astype(np.uint8)
            else:
                raise ValueError(f"Unexpected image shape: {image.shape}")
            
            rgba_image_pil = Image.fromarray(rgba_image)
            return rgba_image_pil
        
        # 预处理each view
        # Note：need先将mask合并到图像的alpha通道，then调用preprocess_image
        view_ss_input_dicts = []
        view_slat_input_dicts = []
        pointmaps: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        images: List[torch.Tensor] = []
        Ks: List[torch.Tensor] = []
        depths: List[torch.Tensor] = []
        fov = None
        for i, (image, mask, ext_pointmap, ext_K, ext_depth, right_pose, left_pose) in enumerate(zip(view_images, view_masks, view_pointmaps, view_Ks, view_depths, right_hand_pose, left_hand_pose)):
            logger.info(f"Preprocessing view {i+1}/{num_views}")
            rgba_image_pil = get_rgba(image, mask)

            # ===== PointMap =====
            # 调用preprocess_image（注意：InferencePipelinePointMapneedpointmap）
            # 这是InferencePipelinePointMap，使用外部pointmap
            # Use外部提供的 pointmap（来自 DA3 等）
            # ext_pointmap 格式: (3, H, W) numpy array
            # 
            # 重要：need调用 compute_pointmap 来应用坐标变换！
            # compute_pointmap 会：
            #   1. 对 DA3 pointmap 翻转 Y 和 Z（使其与 MoGe original输出一致）
            #   2. 应用 camera_to_pytorch3d_camera 变换
            #   3. 返回 PyTorch3D 空间的 pointmap
            #logger.info(f"  View {i+1}: Using external pointmap, shape={ext_pointmap.shape}")
            ext_pointmap_tensor = torch.from_numpy(ext_pointmap).float()
            ext_depth_tensor = torch.from_numpy(ext_depth).float()
            ext_K_tensor = torch.from_numpy(ext_K).float()
            pointmap_dict = self.compute_pointmap(rgba_image_pil, pointmap=ext_pointmap_tensor, depth=ext_depth_tensor, K=ext_K_tensor)
            pointmap = pointmap_dict["pointmap"]
            
            ss_input_dict = self.preprocess_image(
                rgba_image_pil, self.ss_preprocessor, pointmap=pointmap
            )

            h, w = pointmap.shape[1], pointmap.shape[2]
            if h > w:
                fov = 2 * torch.arctan(h / 2 / pointmap_dict["intrinsic"][1,1])
            else:
                fov = 2 * torch.arctan(w / 2 / pointmap_dict["intrinsic"][0,0])
            raw_pointmap = ss_input_dict["rgb_pointmap"].permute(0,2,3,1) * ss_input_dict["rgb_pointmap_scale"] + ss_input_dict["rgb_pointmap_shift"]
            
            ss_input_dict["raw_pointmap"] = raw_pointmap.permute(0,3,1,2)
            ss_input_dict["intrinsic"] = transform_intrinsics(pointmap_dict["intrinsic"], w, h, target_size=pointmap.shape[-1]) # checkpoints/hf/pipeline.yaml

            pointmaps.append(ss_input_dict["raw_pointmap"])
            masks.append(ss_input_dict["rgb_image_mask"])
            images.append(ss_input_dict["rgb_image"])
            Ks.append(ss_input_dict["intrinsic"])
            depths.append(pointmap_dict["depth"])
             
            slat_input_dict = self.preprocess_image(
                rgba_image_pil, self.slat_preprocessor
            )
                
            view_ss_input_dicts.append(ss_input_dict)
            view_slat_input_dicts.append(slat_input_dict)

            # add hand pose
            if left_pose is not None:
                if left_pose['valid'][0]:
                    left_rgba_image_pil = get_rgba(image, left_pose['mask'])
                    left_pose['mask'] = self.preprocess_image(left_rgba_image_pil, self.ss_preprocessor)['rgb_image_mask']
                else:
                    left_pose['mask'] = torch.zeros_like(ss_input_dict["rgb_image_mask"])
            
            if right_pose is not None:
                if right_pose['valid'][0]:
                    right_rgba_image_pil = get_rgba(image, right_pose['mask'])
                    right_pose['mask'] = self.preprocess_image(right_rgba_image_pil, self.ss_preprocessor)['rgb_image_mask']
                else:
                    right_pose['mask'] = torch.zeros_like(ss_input_dict["rgb_image_mask"])
        
        # Stage 0: 过滤掉冗余的 view
        valid_view_ids = None
        if len(view_ss_input_dicts) > max_view_num:
            logger.warning(f"Input view num exceed the upper bound, using attn weight to select {max_view_num} views")
            valid_view_ids = self.select_views_weighted(view_ss_input_dicts, max_view_num, weighting_config)
            valid_view_ss_input_dicts = [view_ss_input_dicts[i] for i in valid_view_ids]
            valid_view_slat_input_dicts = [view_slat_input_dicts[i] for i in valid_view_ids]   
        else:
            valid_view_ids = list(range(len(view_ss_input_dicts)))
            valid_view_ss_input_dicts = view_ss_input_dicts
            valid_view_slat_input_dicts = view_slat_input_dicts
        
        # Stage 1: 生成稀疏结构
        logger.info("Stage 1: Sampling sparse structure...")
        ss_return_dict = self.sample_sparse_structure_multi_view(
            valid_view_ss_input_dicts,
            inference_steps=stage1_inference_steps,
            use_distillation=use_stage1_distillation,
            mode=mode,
            attention_logger=attention_logger,
        )

        # Stage 2: 生成结构化潜在
        coords = ss_return_dict["coords"]

        # # use model get initialized pose for optimization
        # 分段进行模型推理+优化，再传递给模型进行推理，效果非常不好，因为模型后期推理效果十分差，导致优化过程直接崩溃了，也就是损失变成了nan
        # all_view_poses_initalized = None
        # if requrie_all_view_poses:
        #     pose_return_dict = self.sample_poses_for_all_views(view_ss_input_dicts, ss_return_dict, stage1_inference_steps)
        #     all_view_poses_initalized = self._decode_all_view_poses(
        #         pose_return_dict,
        #         view_ss_input_dicts,
        #     )

        #     volume_regist_dicts = self.slat_attn_for_all_views(view_slat_input_dicts, view_ss_input_dicts, coords, weighting_config)
        #     # save information for debug
        #     save_dict = {
        #         "all_view_poses": all_view_poses_initalized,
        #         "volume_regist_dicts": volume_regist_dicts,
        #         "coords": coords,
        #         "fov": fov
        #     }
        #     torch.save(save_dict, "voxel_attn_data.pt")

        #     pose_return_dicts = self.sample_poses_for_all_views_with_optimization(view_ss_input_dicts, ss_return_dict, volume_regist_dicts, coords, fov, stage1_inference_steps)
        #     all_view_poses_decoded = self._decode_all_view_poses(
        #         pose_return_dicts,
        #         view_ss_input_dicts,
        #     )
        #     #exit(0)

        pointmap_scale = view_ss_input_dicts[0].get("pointmap_scale", None)
        pointmap_shift = view_ss_input_dicts[0].get("pointmap_shift", None)
        first_view_pose = self.pose_decoder(ss_return_dict, scene_scale=pointmap_scale, scene_shift=pointmap_shift)
        ss_return_dict.update(first_view_pose)

        # clear cache stored in "sample_sparse_structure_multi_view"
        # 先使用模型进行所有位姿的推理，然后再用优化方法进行整体的优化，缺点是不能处理过长的序列，并且后段的优化非常差，还是因为模型的误差累计原因
        all_view_poses_decoded = None
        if requrie_all_view_poses:
            # pose_return_dict = self.sample_poses_for_all_views(view_ss_input_dicts, ss_return_dict, stage1_inference_steps)
            # all_view_poses_initalized = self._decode_all_view_poses(
            #     pose_return_dict,
            #     view_ss_input_dicts,
            # )

            del self.models["ss_generator"]
            gc.collect()
            torch.cuda.empty_cache()
        
            # use volume optimizer
            #fov = view_ss_input_dicts[0].get("fov", None) 
            volume_regist_dicts = self.slat_attn_for_all_views(view_slat_input_dicts, view_ss_input_dicts, coords, weighting_config)
            #save information for debug
            save_dict = {
                "first_view_pose": first_view_pose,
                "volume_regist_dicts": volume_regist_dicts,
                "hand_pose": [right_hand_pose, left_hand_pose],
                "coords": coords,
                "fov": fov
            }
            torch.save(save_dict, "voxel_attn_data.pt")
            # exit(0)
            all_view_poses_decoded = self.opt_pose_for_all_view_seq(first_view_pose, volume_regist_dicts, coords)
            
            del volume_regist_dicts
            gc.collect()
            torch.cuda.empty_cache()

        # # Get pointmap scale/shift from the first view for pose decoding
        # # These are needed to convert from normalized space to metric space

        # all_view_poses_decoded = None
        # if requrie_all_view_poses:
        #     volume_regist_dicts = self.slat_attn_for_all_views(view_slat_input_dicts, view_ss_input_dicts, coords, weighting_config)
        #     pose_return_dicts = self.sample_poses_for_all_views_with_optimization(view_ss_input_dicts, ss_return_dict, volume_regist_dicts, coords, fov, stage1_inference_steps)
        #     all_view_poses_decoded = self._decode_all_view_poses(
        #         pose_return_dicts,
        #         view_ss_input_dicts,
        #     )

        if "scale" in ss_return_dict:
            logger.info(f"Rescaling scale by {ss_return_dict['downsample_factor']}")
            ss_return_dict["scale"] = ss_return_dict["scale"] * ss_return_dict["downsample_factor"]
        
        logger.info("Stage 2: Sampling structured latent...")
        
        if weighting_config is not None:
            # Use加权融合
            logger.info("Using weighted multi-view fusion")
            slat, _ = self.sample_slat_multi_view_weighted(
                valid_view_slat_input_dicts,
                coords,
                inference_steps=stage2_inference_steps,
                use_distillation=use_stage2_distillation,
                attention_logger=attention_logger,
                weighting_config=weighting_config,
                save_stage2_init=save_stage2_init,
                save_stage2_init_path=save_stage2_init_path,
            )
        else:
            # Useoriginal的simple average融合
            slat = self.sample_slat_multi_view(
                valid_view_slat_input_dicts,
                coords,
                inference_steps=stage2_inference_steps,
                use_distillation=use_stage2_distillation,
                mode=mode,
                attention_logger=attention_logger,
            )
        
        # Decode
        outputs = self.decode_slat(
            slat, self.decode_formats if decode_formats is None else decode_formats
        )
        outputs = self.postprocess_slat_output(
            outputs, with_mesh_postprocess, with_texture_baking, use_vertex_color
        )
        logger.info("Finished!")
        
        result = {
            **ss_return_dict,
            **outputs,
        }

        result["raw_pointmaps"] = pointmaps
        result["raw_masks"] = masks
        result["raw_images"] = images
        result["Ks"] = Ks
        result["depths"] = depths
        result["left_hand_pose"] = left_hand_pose
        result["right_hand_pose"] = right_hand_pose
 
        if requrie_all_view_poses:
            result["all_view_poses"] = all_view_poses_decoded
        
        return result