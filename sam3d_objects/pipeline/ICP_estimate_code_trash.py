def estimate_raw_poses_for_all_views(
        self,
        view_slat_input_dicts: List[dict],
        view_ss_input_dicts: List[dict],
        first_view_pose: dict,
        coords: torch.Tensor, #[M] 
        object_pointclouds: torch.Tensor, # Normalized pointmap with object mask, (view_num, N)
        weighting_config: Optional[Any] = None,
        attention_logger: Optional[Any] = None,
    ):
        from sam3d_objects.pipeline.multi_view_weighted import (
            inject_generator_multi_view_with_collector,
            AttentionCollector,
        )
        from sam3d_objects.utils.latent_weighting import LatentWeightManager, WeightingConfig
        from sam3d_objects.utils.kalman_filter_6d import KalmanFilterTorch
        from sam3d_objects.utils.visible_volume_onlyscore import VolumeOptimizer
        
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
        weighting_config.weight_source = "entropy_across_latents"
        weighting_config.use_topk = True
        weighting_config.use_entropy = False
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
                
        object_pointclouds = []
        for ss_input_dict in view_ss_input_dicts:
            mask = ss_input_dict["mask"]
            pts = ss_input_dict["pointmap"]
            object_pts = pts.permute(0, 2, 3, 1)[mask.squeeze(1) > 0]
            object_pointclouds.append(object_pts)
        
        # 反归一化

        # # Debug：visualize attention distribution, use viz_attn_layout.py
        pointmap_scale = view_ss_input_dicts[0].get("pointmap_scale", None).unsqueeze(-1).unsqueeze(-1)
        pointmap_shift = view_ss_input_dicts[0].get("pointmap_shift", None).unsqueeze(-1).unsqueeze(-1)
        denorm_pointmap = view_ss_input_dicts[0]["pointmap"] * pointmap_scale + pointmap_shift
        fov = view_ss_input_dicts[0].get("fov", None)
        save_voxel_attention_data(coords, weights_expanded[0], view_ss_input_dicts[0]["mask"][0,0], denorm_pointmap[0], first_view_pose, fov[0], filename="voxel_attn_data.npz")
        # downsampled_coords_xyz = downsampled_coords[:, 1:] / 32
        # save_voxel_attention_data(downsampled_coords_xyz, weights_downsampled[0], collected_attentions[0][0], filename="voxel_attn_data1.npz")

        per_view_weight = torch.stack([weights_expanded[k] for k in sorted(weights_expanded.keys())], dim=0).to(coords.device) # [V, M]
        raw_poses = []
        prev_view_pose = first_view_pose
        # use kf to get a smoother result
        kf_filter = KalmanFilterTorch(device=DEVICE)
        visible_volume_getter = VolumeOptimizer(coords[...,1:], per_view_weight[0], init_quat=first_view_pose["rotation"])
        for weight, object_pointcloud in zip(per_view_weight, object_pointclouds):
            view_idx = len(raw_poses)
            visible_coords = visible_volume_getter.get_visible_voxels(weight)
            visible_coords = visible_coords.float() / 64 - 0.5
            # 谨慎用这种方法重新估计scale，很有可能估计不准，因为点云本身就不是很准
            # if len(raw_poses) == 0:
            #     quat, T, scale, _ = raw_layout_post_estimation(visible_coords, object_pointcloud, prev_view_pose["rotation"], prev_view_pose["translation"], prev_view_pose["scale"], estimate_scale=True, save_ply=True)
            # else:
            if view_idx % 5 == 0:
                quat, T, scale, rmse = raw_layout_post_estimation(visible_coords, object_pointcloud, prev_view_pose["rotation"], prev_view_pose["translation"], prev_view_pose["scale"], save_ply_path=f"ICP_result/point_cloud_viz_{view_idx}.html")
            else:
                quat, T, scale, rmse = raw_layout_post_estimation(visible_coords, object_pointcloud, prev_view_pose["rotation"], prev_view_pose["translation"], prev_view_pose["scale"])

            # Kalman Filter
            if view_idx == 0:
                kf_filter.initiate(T, quat)
                raw_pose = {"rotation": quat, "translation": T, "scale": scale}
            else:
                kf_filter.predict()
                kf_filter.update(T, quat, fitness_score=rmse)
                T_smooth, quat_smooth = kf_filter.current_pose
                T_smooth = T_smooth.reshape(*T.shape)
                quat_smooth = quat_smooth.reshape(*quat.shape)
                raw_pose = {"rotation": quat_smooth, "translation": T_smooth, "scale": scale}
            raw_poses.append(raw_pose)
            prev_view_pose = raw_pose
                    
        return raw_poses, weight_manager #[dict(rotation,translation,scale)]
