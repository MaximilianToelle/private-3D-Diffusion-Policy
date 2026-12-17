""" Perception wrapper for `ManiSkillRunner`.

Each builder is a plain function that applies the perception-specific wrappers
(Gaussian-splatting / point-cloud) on top of a base ManiSkill env. The config selects a
builder by `_target_` (as a hydra `_partial_`) and binds its perception-specific params;
`ManiSkillRunner` injects the shared runtime params (`base_env`, `device`, `representation_space`) when it calls the partial.

Adding a new use case = adding a new builder here + a config pointing at it.
"""

import argparse
import json

from omegaconf import OmegaConf

from gsplat_envs.mani_skill.sensors import depth_obs_key
from diffusion_policy_3d.dataset.multi_memmap_dataset import dataset_attrs, discover_dataset_paths
from diffusion_policy_3d.scene_representations.roi_selection import ROI_SELECTIONS
from diffusion_policy_3d.env.maniskill.observation_wrapper.pcd.maniskill_pcd_wrapper import FusedPCDManiSkillDP3Wrapper, ROIManiSkillDP3Wrapper, SingleStepPCDManiSkillDP3Wrapper
from diffusion_policy_3d.env.maniskill.observation_wrapper.pcd.maniskill_pcd_spatial_memory_wrapper import SpatialMemoryPCDManiSkillDP3Wrapper


def wrist_cam_online_gaussian_splatting(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    n_obs_steps,
    n_action_steps,
    scene_gs_cfg_name,
    num_gaussians,
    min_opacity,
    use_gsplat_viewer,
):
    """
    Wrist-camera online Gaussian-splatting perception head.
    """
    assert representation_space in ("abs_joint_pos", "relative_ee_pose"), \
        f"representation_space must be 'abs_joint_pos' or 'relative_ee_pose', got '{representation_space}'"

    # gsworld is installed only in the Gaussian-splatting environments
    # NOTE: importing the gsworld wrappers appends GS_DIR to sys.path, which is what makes the
    # top-level `arguments` module importable — so this import MUST precede `from arguments ...`.
    from gsworld.mani_skill.utils.wrappers import WristCamGSWorldWrapper
    from arguments import PipelineParams
    from diffusion_policy_3d.env.maniskill.observation_wrapper.gaussian_splatting.maniskill_wrist_cam_gs_wrapper import WristCamGSManiskillDP3Wrapper

    robot_pipe = PipelineParams(argparse.ArgumentParser())
    env = WristCamGSWorldWrapper(
        base_env,
        robot_pipe,
        scene_gs_cfg_name=scene_gs_cfg_name,
        device=device,
        use_gsplat_viewer=use_gsplat_viewer,
    )
    env = WristCamGSManiskillDP3Wrapper(
        env,
        representation_space,
        agent_proprio_dim=agent_proprio_dim,
        num_gaussians=num_gaussians,
        min_opacity=min_opacity,
        n_action_steps=n_action_steps,
        n_obs_steps=n_obs_steps,
    )
    return env


def scene_representation_of_datasets(base_env, scene_representation, dataset_path) -> dict:
    """The tripwire of the point-cloud heads: every dataset of the training run must have been
    converted with the scene representation this rollout composes (the config file the converter
    loaded and stamped, e.g. voxel size) and from the depth this env renders, since evaluating a
    policy on a representation it was not trained on would be silently invalid. Returns the
    composed scene representation as plain containers (json round-trip normalizes container
    types on both sides)."""
    composed = json.loads(json.dumps(OmegaConf.to_container(scene_representation, resolve=True)))
    depth_key = depth_obs_key(base_env.unwrapped.depth_mode)
    for path in discover_dataset_paths(dataset_path):
        stored_attrs = dataset_attrs(path)
        assert "scene_representation" in stored_attrs, (
            f"{path} lacks a scene_representation stamp -- reconvert with the current converter.")
        stored = json.loads(json.dumps(stored_attrs["scene_representation"]))
        assert composed == stored, (
            "scene_representation config does not match the one the dataset was "
            f"converted with.\n  composed (config/scene_representation/*.yaml): {composed}\n"
            f"  stored (stamp of {path}): {stored}\n"
            "The dataset was recorded with the stored values -- evaluating with "
            "different ones is invalid. Revert the yaml or reconvert the dataset."
        )
        assert stored_attrs["depth_key"] == depth_key, (
            f"{path} was converted from '{stored_attrs['depth_key']}' but the env renders "
            f"'{depth_key}' (depth_mode {base_env.unwrapped.depth_mode!r}) -- set the task's depth "
            "to the one the dataset was converted from."
        )
    return composed


def single_step_pcd(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    cam_name,
    scene_representation,
    num_points,
    dataset_path,
):
    """
    Point-cloud perception head without memory: the current frame's cloud, sampled down to
    num_points (params of config/scene_representation/single_step_pcd.yaml asserted against the
    datasets' stamp like the spatial-memory head below).

    NOTE: relative_ee_pose is not yet supported for point clouds — RelativeEEControlWrapper
    only transforms gs_* keys, not 'point_cloud'.
    """
    if representation_space == "relative_ee_pose":
        raise NotImplementedError(
            "relative_ee_pose is not yet implemented for the point-cloud representation: "
            "RelativeEEControlWrapper only transforms gs_* keys, not 'point_cloud'."
        )
    composed = scene_representation_of_datasets(base_env, scene_representation, dataset_path)

    return SingleStepPCDManiSkillDP3Wrapper(
        base_env,
        representation_space,
        agent_proprio_dim=agent_proprio_dim,
        cam_name=cam_name,
        num_points=num_points,
        device=device,
    )


def fused_pcd(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    video_cam_name,
    scene_representation,
    num_points,
    point_normals,
    dataset_path,
):
    """
    Fused point-cloud perception head: every camera of the current step, built like the
    datasets of convert_to_fused_pcd_memmap.py (config/scene_representation/fused_pcd_*.yaml,
    asserted against the datasets' stamp). Without a crop box it keeps the segmented robot links
    and the moving actors the datasets were converted with. video_cam_name only picks the camera
    of the evaluation videos.
    """
    assert representation_space in ("abs_joint_pos", "abs_ee_pose"), (
        f"the fused point cloud lies in the robot base frame, so it supports abs_joint_pos and abs_ee_pose only, got '{representation_space}'")
    assert base_env.unwrapped.obs_mode == "state_dict", (
        "the fused point-cloud wrapper renders the cameras itself, so ManiSkill must not render in "
        f"its step (obs_mode state_dict), got '{base_env.unwrapped.obs_mode}'")
    assert base_env.unwrapped.depth_mode == "gt", (
        "the fused point-cloud wrapper reads the renderer's ground-truth depth only, not a depth_mode's")
    composed = scene_representation_of_datasets(base_env, scene_representation, dataset_path)
    moving_actors = {tuple(dataset_attrs(path)["moving_actors"]) for path in discover_dataset_paths(dataset_path)}
    assert len(moving_actors) == 1, f"the datasets were converted with different moving actors: {moving_actors}"

    return FusedPCDManiSkillDP3Wrapper(
        base_env,
        representation_space,
        agent_proprio_dim=agent_proprio_dim,
        video_cam_name=video_cam_name,
        scene_representation=composed,
        num_points=num_points,
        segmented_body_names=composed["segmented_robot_links"] + list(moving_actors.pop()),
        point_normals=point_normals,
        device=device,
    )


def roi_pcd(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    video_cam_name,
    scene_representation,
    num_points,
    roi_selection,
    roi_selection_mode,
    point_normals,
    point_colors,
    dataset_path,
):
    """
    Region-of-interest perception head (config/scene_representation/fused_pcd_roi.yaml): the
    per-region pools of convert_to_fused_pcd_memmap.py --variant roi (stamp asserted, and the
    RoiSelection's dataset_stamp against the one the datasets were converted with), sampled
    by the roi_selection_mode. video_cam_name only picks the camera of the evaluation videos.
    """
    assert representation_space in ("abs_joint_pos", "abs_ee_pose"), (
        f"the ROI point cloud lies in the robot base frame, so it supports abs_joint_pos and abs_ee_pose only, got '{representation_space}'")
    assert base_env.unwrapped.obs_mode == "state_dict", (
        "the ROI point-cloud wrapper renders the cameras itself, so ManiSkill must not render in "
        f"its step (obs_mode state_dict), got '{base_env.unwrapped.obs_mode}'")
    assert base_env.unwrapped.depth_mode == "gt", (
        "the ROI point-cloud wrapper reads the renderer's ground-truth depth only, not a depth_mode's")
    composed = scene_representation_of_datasets(base_env, scene_representation, dataset_path)
    roi_selection_stamp = ROI_SELECTIONS[roi_selection].dataset_stamp()
    for path in discover_dataset_paths(dataset_path):
        assert dataset_attrs(path).get("roi_selection") == roi_selection_stamp, (
            f"{path} was converted with the ROI selection {dataset_attrs(path).get('roi_selection')}, "
            f"the config's is {roi_selection_stamp} -- reconvert the dataset or revert the RoiSelection.")

    return ROIManiSkillDP3Wrapper(
        base_env,
        representation_space,
        agent_proprio_dim=agent_proprio_dim,
        video_cam_name=video_cam_name,
        scene_representation=composed,
        num_points=num_points,
        roi_selection=roi_selection,
        roi_selection_mode=roi_selection_mode,
        point_normals=point_normals,
        point_colors=point_colors,
        device=device,
    )


def spatial_memory_pcd(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    cam_name,
    scene_representation,
    num_points,
    dataset_path,
):
    """
    Spatial memory point-cloud perception head.

    Mapper params come from the composed scene_representation config
    (config/scene_representation/spatial_memory_pcd.yaml -- the same file the
    dataset converter loaded and stamped into the dataset). We ASSERT the composed
    config equals that stamp: the dataset was recorded with these values (e.g.
    voxel size), so evaluating with different ones would be a silently invalid
    comparison.

    NOTE: relative_ee_pose is not yet supported for point clouds — RelativeEEControlWrapper
    only transforms gs_* keys, not 'point_cloud'.
    """
    if representation_space == "relative_ee_pose":
        raise NotImplementedError(
            "relative_ee_pose is not yet implemented for the point-cloud representation: "
            "RelativeEEControlWrapper only transforms gs_* keys, not 'point_cloud'."
        )

    from diffusion_policy_3d.scene_representations.spatial_memory_pcd_scene_mapper import (
        SpatialMemoryPcdSceneMapper,
    )

    composed = scene_representation_of_datasets(base_env, scene_representation, dataset_path)

    scene_mapper = SpatialMemoryPcdSceneMapper(
        voxel_size=composed["voxel_size"],
        eliminate_background=composed["eliminate_background"],
        device=device,
    )

    env = SpatialMemoryPCDManiSkillDP3Wrapper(
        base_env,
        representation_space,
        agent_proprio_dim=agent_proprio_dim,
        cam_name=cam_name,
        scene_mapper=scene_mapper,
        # Not a mapper parameter: the mapper accumulates the full memory and the wrapper samples
        # it down per step to the num_points the PointCloudFPS point sampling draws from every
        # training batch.
        num_points=num_points,
    )
    return env

def wrist_cam_nvblox_reconstruction(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    n_obs_steps,
    n_action_steps,
    cam_name,
    scene_representation,
    zarr_path,
    use_mock_scene_mapper=False,
):
    """
    Wrist-camera nvblox spatial-memory perception head (mindmap baseline).

    Chosen mapper params come from the composed scene_representation config
    (config/scene_representation/nvblox.yaml -- the same file the dataset
    converter loaded), including num_vertices, the cloud size the policy
    consumes (the live mapper samples it directly from the mesh -- the same
    distribution as the dataset's stored-superset -> num_vertices two-stage
    sampling). Data-derived values (workspace_bounds, embedding_dim) come from
    the dataset at zarr_path. The converter stamped its effective params into
    the zarr, and we ASSERT the composed config equals that stamp: the dataset
    was recorded with these values (e.g. voxel size), so evaluating with
    different ones would be a silently invalid comparison.

    The nvblox scene mapper (TSDF + feature grid inside, featurized vertex cloud
    out) requires nvblox_torch + the RADIO extractor -- available in the
    mindmap_baseline container, not on the host. `use_mock_scene_mapper=True`
    substitutes a random-cloud mock so the env/runner plumbing can be tested
    anywhere (imports are lazy for the same reason).
    """
    import json

    from omegaconf import OmegaConf

    from diffusion_policy_3d.scene_representations.nvblox_scene_mapper import (
        read_dataset_perception_facts,
    )
    from diffusion_policy_3d.env.maniskill.observation_wrapper.nvblox.maniskill_wrist_cam_nvblox_wrapper import (
        MockNvbloxSceneMapper,
        WristCamNvbloxManiskillDP3Wrapper,
    )

    facts = read_dataset_perception_facts(zarr_path)

    # tripwire: composed config must equal what the dataset was converted with
    # (json round-trip normalizes container types on both sides)
    composed = json.loads(json.dumps(OmegaConf.to_container(scene_representation, resolve=True)))
    stored = json.loads(json.dumps(facts["scene_representation"]))
    assert composed == stored, (
        "scene_representation config does not match the one the dataset was "
        f"converted with.\n  composed (config/scene_representation/*.yaml): {composed}\n"
        f"  stored (zarr meta.attrs of {zarr_path}): {stored}\n"
        "The dataset was recorded with the stored values -- evaluating with "
        "different ones is invalid. Revert the yaml or reconvert the dataset."
    )

    if use_mock_scene_mapper:
        scene_mapper = MockNvbloxSceneMapper(
            workspace_bounds=facts["workspace_bounds"],
            # Stands in for the mesh, whose size the stored superset approximates.
            num_mesh_vertices=facts["num_stored_vertices"],
            embedding_dim=facts["embedding_dim"],
            device=device,
        )
    else:
        from diffusion_policy_3d.scene_representations.nvblox_scene_mapper import (
            NvbloxSceneMapper,
            NvbloxSceneMapperConfig,
        )

        mapper_config = NvbloxSceneMapperConfig(
            **composed["mapper_config"],
            aabb_min_m=list(facts["workspace_bounds"][0]),
            aabb_max_m=list(facts["workspace_bounds"][1]),
        )
        scene_mapper = NvbloxSceneMapper(
            mapper_config,
            feature_type=composed["feature_type"],
            device=device,
        )

    return WristCamNvbloxManiskillDP3Wrapper(
        env=base_env,
        representation_space=representation_space,
        agent_proprio_dim=agent_proprio_dim,
        cam_name=cam_name,
        scene_mapper=scene_mapper,
        # Not mapper parameters: the mapper returns the whole mesh and the wrapper samples
        # this many vertices out of it per step, exactly as the dataset does per access.
        num_vertices=composed["num_vertices"],
        vertex_sampling_method=composed["vertex_sampling_method"],
    )


def wrist_cam_dynagslam(
    *,
    # injected by ManiSkillRunner
    base_env,
    device,
    # defined in config, injected by hydra
    representation_space,
    agent_proprio_dim,
    cam_name,
    scene_representation,
    num_gaussians,
    min_opacity,
    use_gsplat_viewer,
):
    """
    Wrist-camera online DynaGSLAM perception head.

    DynaGSLAM reconstructs the Gaussian map live from the wrist camera's posed RGB-D frames
    (ground-truth pose and segmentation from the simulator stand in for its tracker and SAM),
    and the map is exposed in the gs_* layout of the gsplat baseline, so the same GSplatDP3
    policy consumes it. The SLAM parameters come from the composed scene_representation
    config (config/scene_representation/dynagslam.yaml). No DynaGSLAM dataset converter exists
    yet, hence no dataset stamp to assert against: policies are trained on the gsplat datasets
    and evaluated on DynaGSLAM observations.
    """
    assert representation_space in ("abs_joint_pos", "relative_ee_pose"), \
        f"representation_space must be 'abs_joint_pos' or 'relative_ee_pose', got '{representation_space}'"

    from omegaconf import OmegaConf

    from diffusion_policy_3d.scene_representations.dynagslam_scene_mapper import (
        DynaGSLAMSceneMapper,
    )
    from diffusion_policy_3d.env.maniskill.observation_wrapper.dynagslam.maniskill_dynagslam_wrapper import (
        DynaGSLAMManiSkillDP3Wrapper,
    )

    # DynaGSLAM reads its settings as attributes and the mapper forces use_gt_pose / mode on
    # them, so it gets its own mutable copy instead of hydra's struct-locked node.
    slam_args = OmegaConf.create(OmegaConf.to_container(scene_representation, resolve=True))
    scene_mapper = DynaGSLAMSceneMapper(
        slam_args=slam_args,
        optimization_params=slam_args,   # one config carries both, as in the original runner
        control_freq=base_env.unwrapped.control_freq,
        device=device,
    )

    return DynaGSLAMManiSkillDP3Wrapper(
        base_env,
        representation_space,
        agent_proprio_dim=agent_proprio_dim,
        cam_name=cam_name,
        scene_mapper=scene_mapper,
        num_gaussians=num_gaussians,
        min_opacity=min_opacity,
        use_gsplat_viewer=use_gsplat_viewer,
    )
