"""Dataset of every point-cloud scene representation, over the memmap dataset format.

Loads the memmap dataset(s) written by scripts/dataset/conversion/convert_to_single_step_pcd_memmap.py
(the current frame's cloud, single_step_pcd), convert_to_spatial_memory_pcd_memmap.py (the
cloud accumulated over the episode by the shared SpatialMemoryPcdSceneMapper, spatial_memory_pcd)
or convert_to_fused_pcd_memmap.py (the cloud fused from all cameras, fused_pcd_dense, _sparse and
_roi). All store per frame a farthest-point pool of the representation, padded to the pool size and
accompanied by num_valid_points, plus the proprio and action keys shared with the other
converters. Several converted datasets are pooled through MultiMemmapDataset, since conversion
runs as a job array producing one dataset per recording.

The dataset hands the padded pool over unchanged, together with num_valid_points. Reducing it
to the num_points the policy consumes is the job of the PointCloudFPS augmentation configured
in the scene representation, which runs batched on the GPU: farthest-point sampling of a single sample costs
milliseconds on the CPU, which the dataloader workers cannot hide, whereas one call for the
whole batch costs about as much on the GPU. Training draws a fresh subset every epoch,
validation a fixed one, which the augmentation controls through random_start_point.

With region_pools (fused_pcd_roi) the pool is stored per region, (T, R, P, 3) with
num_region_points (T, R) instead of num_valid_points, plus the phase of every step; the
RegionalFPS augmentation samples it. The phase reaches the augmentations as switch_offsets
(T, S): for every phase switch of the episode, the step it happens at minus the observation's
step. The phase is the number of offsets <= 0, and ShiftedPhaseSwitches moves the switches by
adding to them.

The point channels: the position, then with point_normals the unit surface normal, then with
point_colors the color (point_color, rgb in [0, 1]).

The policy's proprio and actions (representation_space), the cloud always in the robot base frame:
    abs_joint_pos  proprio (9)  joint positions, 7 arm + 2 fingers
                   action  (8)  7 arm joint-position targets + gripper command
    abs_ee_pose    proprio (11) tcp position, tcp rotation as rot6d, 2 finger joint positions
                   action  (10) commanded tcp position, its rotation as rot6d, gripper command
rot6d holds the first two columns of the rotation matrix (Zhou et al. 2019), from the stored
quaternions. relative_ee_pose is rejected by the pcd obs-wrapper builders (RelativeEEControlWrapper
only transforms gs_* keys).
"""

import copy
from typing import Dict

import numpy as np
import torch

from diffusion_policy_3d.common.transform_utils import mat_to_pose9d_np, pose7_to_mat_np
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.dataset.multi_memmap_dataset import FINGER_JOINT_LIMITS, MultiMemmapDataset
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

ROT6D_DIMS = list(range(3, 9))  # in the abs_ee_pose proprio and action
# switch offset of a switch the episode never reaches: no shift brings it to an observation
UNREACHED_SWITCH_OFFSET = 1_000_000


def pose7_to_pose9(pose7):
    """[x, y, z, qw, qx, qy, qz] -> [x, y, z, rot6d]. Shape: (..., 7) -> (..., 9)."""
    return mat_to_pose9d_np(pose7_to_mat_np(pose7))


def _switch_offsets(phases, episode_ends, num_switches):
    """(steps, num_switches): for every phase switch of the step's episode, the step it happens at
    (the first step of the next phase) minus the step. A step's phase is the number of its
    offsets <= 0."""
    offsets = np.full((len(phases), num_switches), UNREACHED_SWITCH_OFFSET, dtype=np.int64)
    for start, end in zip(np.concatenate([[0], episode_ends[:-1]]), episode_ends):
        switch_steps = np.flatnonzero(np.diff(phases[start:end])) + 1
        offsets[start:end, :len(switch_steps)] = switch_steps - np.arange(end - start)[:, None]
    assert np.array_equal((offsets <= 0).sum(-1), phases), "the stored phases do not start at 0 and rise by one per switch"
    return offsets


class PointCloudMemmapDataset(MultiMemmapDataset):
    def __init__(self,
            dataset_path,
            horizon=1,
            n_obs_steps=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            num_train_episodes=None,
            held_out_start_yaw_deg=None,
            held_out_dataset_path=None,
            point_normals=False,
            point_colors=False,
            region_pools=False,
            representation_space="abs_joint_pos",
            ):
        """point_normals: every point also carries its unit surface normal as three more
        channels, from the point_normal array of the fused_pcd datasets. point_colors: and its
        color, from the point_color array of the fused_pcd_roi datasets. region_pools: the
        datasets store a pool per region and the phase of every step (fused_pcd_roi).
        representation_space: abs_joint_pos | abs_ee_pose, the policy's proprio and actions."""
        assert representation_space in ("abs_joint_pos", "abs_ee_pose"), representation_space
        self.representation_space = representation_space
        self.point_normals = point_normals
        self.point_colors = point_colors
        self.region_pools = region_pools
        # the real rows of each stored pool
        self.pool_size_key = 'num_region_points' if region_pools else 'num_valid_points'
        # Opens one memmap-backed replay buffer and one sampler per dataset (point_cloud is
        # (T, N, 3) f32, read through the OS page cache), splits train/val globally over all
        # of them and provides the global->local index mapping (dataset/multi_memmap_dataset.py).
        super().__init__(
            dataset_path=dataset_path,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            pad_before=pad_before,
            pad_after=pad_after,
            seed=seed,
            num_train_episodes=num_train_episodes,
            held_out_start_yaw_deg=held_out_start_yaw_deg,
            held_out_dataset_path=held_out_dataset_path,
        )

        # Datasets converted with different scene-representation params must not be mixed, for
        # the reason the env-runner builder asserts the stamp against the composed config: the
        # recorded clouds would come from different scene representations.
        self.scene_representation = None
        for path, buf in zip(self.dataset_paths, self.replay_buffers):
            attrs = buf.root['meta']
            assert 'scene_representation' in attrs, (
                f"{path} lacks a scene_representation stamp -- reconvert it with the "
                "current converter.")
            if self.scene_representation is None:
                self.scene_representation = attrs['scene_representation']
            assert attrs['scene_representation'] == self.scene_representation, (
                f"{path} was converted with a different scene_representation than "
                f"{self.dataset_paths[0]} -- mixing them in one training run is invalid.\n"
                f"  {self.dataset_paths[0]}: {self.scene_representation}\n  {path}: "
                f"{attrs['scene_representation']}")

        # the samplers read switch_offsets like a stored array
        if region_pools:
            for buf in self.replay_buffers:
                num_switches = len(buf.root['meta']['roi_selection']['phases']) - 1
                buf.data['switch_offsets'] = _switch_offsets(np.asarray(buf['phase']), buf.episode_ends[:], num_switches)

    def _low_dim_keys(self):
        """The stored arrays the proprio and actions are made of."""
        if self.representation_space == 'abs_joint_pos':
            return ['joint_pos_proprio', 'joint_pos_action']
        return ['joint_pos_proprio', 'tcp_pose_proprio', 'tcp_pose_action']

    def _agent_proprio(self, stored):
        """The policy's proprio from the stored arrays (_low_dim_keys) of some steps."""
        if self.representation_space == 'abs_joint_pos':
            return stored['joint_pos_proprio']
        return np.concatenate([pose7_to_pose9(stored['tcp_pose_proprio']), stored['joint_pos_proprio'][..., -2:]], axis=-1)

    def _action(self, stored):
        """The policy's action from the stored arrays (_low_dim_keys) of some steps."""
        if self.representation_space == 'abs_joint_pos':
            return stored['joint_pos_action']
        return np.concatenate([pose7_to_pose9(stored['tcp_pose_action'][..., :7]), stored['tcp_pose_action'][..., 7:]], axis=-1)

    def _sampler_keys(self):
        return (['point_cloud', self.pool_size_key] + self._low_dim_keys()
                + (['point_normal'] if self.point_normals else []) + (['point_color'] if self.point_colors else [])
                + (['switch_offsets'] if self.region_pools else [])
                + self.actor_keys)

    def get_episode_init_data(self, global_episode_idx):
        """Init state + expert trajectory of one episode, used by the env runner to
        reproduce dataset initial conditions for rollouts. The expert trajectory holds per step
        the proprio as the obs wrapper records it (agent_proprio: the joint positions, or for
        abs_ee_pose the tcp pose as [x, y, z, qw, qx, qy, qz] and the two finger joint positions),
        the tcp pose, the gripper action and every moving actor's pose."""
        replay_buffer, start_idx, end_idx = self._episode_frame_range(global_episode_idx)

        # np.array copies, since indexing a memmap returns read-only views of the file
        init_state = {
            'actor_poses': {k: np.array(replay_buffer[k][start_idx]) for k in self.actor_keys},
            'agent_pos': np.array(replay_buffer['joint_pos_proprio'][start_idx]),
        }
        joint_positions = np.array(replay_buffer['joint_pos_proprio'][start_idx:end_idx])
        tcp_poses = np.array(replay_buffer['tcp_pose_proprio'][start_idx:end_idx])
        expert_trajectory = {
            'agent_proprio': joint_positions if self.representation_space == 'abs_joint_pos'
                             else np.concatenate([tcp_poses, joint_positions[:, -2:]], axis=-1),
            'tcp_pose': tcp_poses,
            'gripper_action': np.array(replay_buffer['joint_pos_action'][start_idx:end_idx, -1]),
            'actor_poses': {k: np.array(replay_buffer[k][start_idx:end_idx]) for k in self.actor_keys},
        }
        return init_state, expert_trajectory

    def get_normalizer(self, **kwargs):
        """Stats over TRAIN episodes only: aspect-ratio-preserving center/radius scaling
        for the point cloud, per-DOF min/max for action and proprio. Identity for the dims
        already in [-1, 1]: the gripper command and the rot6d entries (unit columns). The
        proprio's finger joint positions are scaled over their joint limits (FINGER_JOINT_LIMITS)."""
        # Expand each buffer's per-episode train flag to a per-frame one by repeating each flag
        # over the length of its episode. Actions and proprio are small, so the train frames of
        # all buffers are concatenated and the stats computed over them at once.
        per_buffer_frame_indices = []
        actions = []
        agent_proprios = []
        for replay_buffer, train_mask in zip(self.replay_buffers, self.per_buffer_train_masks):
            episode_ends = replay_buffer.episode_ends[:]
            frame_mask = np.repeat(train_mask, np.diff(episode_ends, prepend=0))
            per_buffer_frame_indices.append(np.flatnonzero(frame_mask))
            stored = {key: replay_buffer[key][frame_mask] for key in self._low_dim_keys()}
            actions.append(self._action(stored))
            agent_proprios.append(self._agent_proprio(stored))

        action = torch.from_numpy(np.concatenate(actions))
        agent_proprio = torch.from_numpy(np.concatenate(agent_proprios))

        normalizer = LinearNormalizer()

        # --- Positions (preserving 3D aspect ratio) ---
        # The cloud is scaled by ONE radius on all three axes, so the scene keeps its true
        # proportions and only the largest axis reaches the [-1, 1] boundary.
        pos_min, pos_max, pos_mean, pos_std, color_min, color_max = self._point_cloud_stats(per_buffer_frame_indices)
        channel_normalizers = [SingleFieldLinearNormalizer.create_center_radius(
            pos_min, pos_max,
            input_stats_dict={'min': pos_min, 'max': pos_max, 'mean': pos_mean, 'std': pos_std})]
        if self.point_normals:
            # the unit normals pass unchanged (scale 1, offset 0)
            channel_normalizers.append(SingleFieldLinearNormalizer.create_manual(
                scale=torch.ones(3), offset=torch.zeros(3),
                input_stats_dict={'min': -torch.ones(3), 'max': torch.ones(3), 'mean': torch.zeros(3), 'std': torch.ones(3)}))
        if self.point_colors:
            # each color channel from its training min and max to [-1, 1], as DP3 normalizes its clouds
            channel_normalizers.append(SingleFieldLinearNormalizer.create_per_dof_min_max(color_min, color_max, identity_dims=[]))
        normalizer['point_cloud'] = SingleFieldLinearNormalizer.create_manual(
            scale=torch.cat([channels.params_dict['scale'].detach() for channels in channel_normalizers]),
            offset=torch.cat([channels.params_dict['offset'].detach() for channels in channel_normalizers]),
            input_stats_dict={key: torch.cat([channels.params_dict['input_stats'][key].detach() for channels in channel_normalizers])
                              for key in ('min', 'max', 'mean', 'std')})

        # --- Actions and agent proprioception: per-DOF min/max (individual physical
        # ranges), the dims already in [-1, 1] -> identity ---
        rot6d_dims = ROT6D_DIMS if self.representation_space == 'abs_ee_pose' else []
        normalizer['action'] = SingleFieldLinearNormalizer.create_per_dof_min_max(
            action.min(dim=0)[0], action.max(dim=0)[0], identity_dims=rot6d_dims + [-1])
        proprio_min, proprio_max = agent_proprio.min(dim=0)[0], agent_proprio.max(dim=0)[0]
        proprio_min[-2:], proprio_max[-2:] = FINGER_JOINT_LIMITS
        normalizer['agent_proprio'] = SingleFieldLinearNormalizer.create_per_dof_min_max(
            proprio_min, proprio_max, identity_dims=rot6d_dims)

        normalizer.to(torch.float32)
        return normalizer

    def _point_cloud_stats(self, per_buffer_frame_indices):
        """Component-wise min, max, mean and standard deviation of the positions and, with
        point_colors, min and max of the colors over the valid points of the given frames,
        accumulated across all buffers. The frames are walked in blocks, because
        materializing every padded cloud of the dataset at once would copy several gigabytes,
        and the padding rows have to be excluded or they would drag the statistics towards the
        origin. Mean and standard deviation come from running sums accumulated in the same
        pass, in float64 because summing millions of coordinates in float32 loses precision."""
        pos_min = torch.full((3,), float('inf'))
        pos_max = torch.full((3,), float('-inf'))
        color_min = torch.full((3,), float('inf'))
        color_max = torch.full((3,), float('-inf'))
        coordinate_sum = torch.zeros(3, dtype=torch.float64)
        squared_coordinate_sum = torch.zeros(3, dtype=torch.float64)
        num_points = 0
        for replay_buffer, frame_indices in zip(self.replay_buffers, per_buffer_frame_indices):
            pool_sizes = replay_buffer[self.pool_size_key]
            for start in range(0, len(frame_indices), 512):
                block = frame_indices[start:start + 512]
                clouds = replay_buffer['point_cloud'][block]
                # (block, N) or, with region pools, (block, R, P)
                is_valid = np.arange(clouds.shape[-2]) < pool_sizes[block][..., None]
                points = torch.from_numpy(clouds[is_valid])
                pos_min = torch.minimum(pos_min, points.min(dim=0)[0])
                pos_max = torch.maximum(pos_max, points.max(dim=0)[0])
                coordinate_sum += points.to(torch.float64).sum(dim=0)
                squared_coordinate_sum += points.to(torch.float64).square().sum(dim=0)
                num_points += points.shape[0]
                if self.point_colors:
                    colors = torch.from_numpy(replay_buffer['point_color'][block][is_valid])
                    color_min = torch.minimum(color_min, colors.min(dim=0)[0])
                    color_max = torch.maximum(color_max, colors.max(dim=0)[0])

        pos_mean = coordinate_sum / num_points
        pos_variance = squared_coordinate_sum / num_points - pos_mean.square()
        return (pos_min, pos_max, pos_mean.to(torch.float32),
                pos_variance.clamp(min=0.0).sqrt().to(torch.float32), color_min, color_max)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        buf_idx, local_idx = self._global_sample_to_local(idx)
        sample = self.samplers[buf_idx].sample_sequence(local_idx)

        # .copy() where the sampler returned a slice VIEW of the read-only memmap:
        # torch.from_numpy on a non-writable array is undefined behavior on write. astype
        # already copies, so the casted keys need no extra one.
        data = {
            'obs': {
                # policy only consumes the first n_obs_steps of the horizon window.
                # The pool is passed on with its padding, since PointCloudFPS reduces it to
                # num_points on the GPU and needs num_valid_points as the per-cloud length.
                'point_cloud': torch.from_numpy(np.concatenate(
                    [sample['point_cloud'][:self.n_obs_steps]]
                    + ([sample['point_normal'][:self.n_obs_steps]] if self.point_normals else [])
                    + ([sample['point_color'][:self.n_obs_steps]] if self.point_colors else []), axis=-1)),
                self.pool_size_key: torch.from_numpy(sample[self.pool_size_key][:self.n_obs_steps].astype(np.int64)),
                **({'switch_offsets': torch.from_numpy(sample['switch_offsets'][:self.n_obs_steps].copy())} if self.region_pools else {}),
                'agent_proprio': torch.from_numpy(self._agent_proprio(sample)[:self.n_obs_steps].astype(np.float32)),
            },
            'action': torch.from_numpy(self._action(sample).astype(np.float32)),
            # only used for reproducing rollout init states, not for learning
            'actor_poses': {k: torch.from_numpy(sample[k].copy()) for k in self.actor_keys},
        }
        return data


if __name__ == "__main__":
    import time

    import hydra
    import tqdm
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    from diffusion_policy_3d.common.pytorch_util import dict_apply
    from diffusion_policy_3d.dataset.data_augmentations import GaussianCompose

    from diffusion_policy_3d.common.config_resolvers import register_config_resolvers

    register_config_resolvers()

    # Smoke test on any point-cloud experiment, e.g.
    #   python -m diffusion_policy_3d.dataset.pcd_memmap_dataset \
    #       --config-name experiment/stack_single_step_pcd
    @hydra.main(
        version_base=None,
        config_path="../config",
        config_name="experiment/stack_spatial_memory_pcd"
    )
    def main(cfg):
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.dataset)
        assert isinstance(dataset, BaseDataset), f"dataset must be BaseDataset, got {type(dataset)}"
        print(f"Dataset instantiated. Length: {len(dataset)}")

        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        print("DataLoader instantiated.")

        device = torch.device(cfg.training.device)
        # train.py requires both lists, so instantiate them the same way instead of tolerating
        # their absence -- a config that fails here would fail at the start of training too.
        train_data_augmentations = GaussianCompose(
            [hydra.utils.instantiate(t_cfg) for t_cfg in cfg.scene_representation.train_data_augmentations])
        val_data_augmentations = GaussianCompose(
            [hydra.utils.instantiate(t_cfg) for t_cfg in cfg.scene_representation.val_data_augmentations])

        # =========================================================
        # Test normalization, on an augmented batch, since that is what the policy receives
        # =========================================================
        print("\n--- Testing Normalizer ---")
        normalizer = dataset.get_normalizer()

        batch = next(iter(train_dataloader))
        num_valid_points = batch['obs']['num_valid_points']
        print(f"Got test batch, point_cloud {tuple(batch['obs']['point_cloud'].shape)} holding "
              f"{int(num_valid_points.min())}...{int(num_valid_points.max())} stored points. "
              "Augmenting and normalizing...")

        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
        batch = train_data_augmentations(batch)

        test_dict = {
            'point_cloud': batch['obs']['point_cloud'],
            'agent_proprio': batch['obs']['agent_proprio'],
            'action': batch['action'],
        }
        normalized_dict = normalizer.normalize(test_dict)

        for k, v in normalized_dict.items():
            print(f"  {k}: shape {tuple(v.shape)}, min={v.min().item():.3f}, max={v.max().item():.3f}")

        # Validation must present the same subset every epoch, training a different one. Both
        # augmentations consume the SAME raw batch, and a copy each time because they replace
        # point_cloud and pop num_valid_points in place.
        raw_batch = dict_apply(next(iter(train_dataloader)), lambda x: x.to(device))

        def sampled_cloud(augmentations):
            return augmentations(copy.deepcopy(raw_batch))['obs']['point_cloud']
        print(f"  train subsets vary across epochs: "
              f"{not torch.equal(sampled_cloud(train_data_augmentations), sampled_cloud(train_data_augmentations))}")
        print(f"  val subsets stay fixed:           "
              f"{torch.equal(sampled_cloud(val_data_augmentations), sampled_cloud(val_data_augmentations))}")
        # =========================================================

        num_epochs = 3
        print(f"Testing batch loading for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

            with tqdm.tqdm(train_dataloader, desc=f"Training epoch {epoch}",
                    leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                t_before_next_batch = time.time()
                for batch_idx, batch in enumerate(tepoch):
                    t1 = time.time()

                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    t1_1 = time.time()

                    batch = train_data_augmentations(batch)
                    t1_2 = time.time()

                    print(f" batch generation time {t1-t_before_next_batch:.3f}")
                    print(f" device transfer time: {t1_1-t1:.3f}")
                    print(f" augmentations time: {t1_2-t1_1:.3f}")

                    t_before_next_batch = time.time()

    main()
