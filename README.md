# GSplat Policy

Policy-learning half of the [gsplat_policy](../..) project: a fork of
[3D Diffusion Policy](https://3d-diffusion-policy.github.io) (DP3) rebuilt to compare **scene
representations** for manipulation. The representation is varied, everything else is held
constant: same ManiSkill task, same demonstrations, same action space, same training loop.

Upstream's docs are preserved in [DP3_README.md](DP3_README.md), [INSTALL.md](INSTALL.md) and
[ERROR_CATCH.md](ERROR_CATCH.md).

## Baselines

| representation | scene representation | experiments | scene mapper | converter |
|---|---|---|---|---|
| Gaussian splats, wrist camera | `gsworld` | `stack_gsworld` | none | `convert_wrist_cam_gsworld_to_gsplat_dp3_memmap.py` |
| Accumulated point cloud | `spatial_memory_pcd` | `stack_spatial_memory_pcd` | `SpatialMemoryPcdSceneMapper` | `convert_to_spatial_memory_pcd_memmap.py` |
| nvblox TSDF + RADIO features | `mindmap_dp3` (branch) | | `NvbloxSceneMapper` | `convert_wrist_cam_gsworld_to_nvblox_mindmap.py` |
| DynaGSLAM online Gaussians, wrist camera | `dynagslam` | `stack_dynagslam` | `DynaGSLAMSceneMapper` | none yet, see [DynaGSLAM](#dynagslam) |
| Single-frame point cloud, no memory | `single_step_pcd` | `stack_single_step_pcd` | none | `convert_to_single_step_pcd_memmap.py` |
| Point cloud fused from all cameras: hand, fingers and objects by segmentation (dense) or the whole scene in a crop box (sparse) | `fused_pcd_dense`, `fused_pcd_sparse` | `lift_fmb_fused_pcd`, `insert_fmb_fused_pcd` | none | `convert_to_fused_pcd_memmap.py --variant dense / sparse` |
| Fused point cloud of the task's regions of interest, all regions throughout (static) or the regions of the current phase (phased) | `fused_pcd_static_roi`, `fused_pcd_phased_roi` | `insert_fmb_fused_pcd`, `stack_blocks_fused_pcd` | none | `convert_to_fused_pcd_memmap.py --variant roi` (one dataset for both) |

Converters live in the outer repository under `scripts/dataset/conversion/`.

The nvblox row is work in progress on the `mindmap_baseline` branch, here and in the outer
repository. Master has only its lazily imported builder entry point, so it neither runs nor
breaks there.

### DynaGSLAM

- Needs `submodules/DynaGSLAM_official` on branch `dynagslam_integration`.
- Rollouts only, since there is no converter yet:
  `python -m diffusion_policy_3d.env_runner.maniskill_runner env_runner.eval_episodes=1`
- Open issues:
  - The wrapper picks Gaussians by index once per episode, but DynaGSLAM reorders them every step.
  - The observation is mostly the static table; GSWorld's holds only the robot and the objects.
  - The opacity filter has no effect: `init_opacity` 0.99 > `min_opacity` 0.98.
  - The rasterizer raises a CUDA error when no Gaussian is in view.

## Usage

Everything runs in the pixi environment `dp3` of the main repository, except nvblox (`nvblox`) and
DynaGSLAM (`dynagslam`).

Train from this directory, with arguments experiment, run label, seed, GPU id and any Hydra
overrides:

```bash
bash scripts/train_policy.sh lift_fmb_fused_pcd hexagon_large 42 0 task.piece=hexagon_large_h100
```

## Configs

`3D-Diffusion-Policy/diffusion_policy_3d/config/`:

| file / folder | holds |
|---|---|
| `experiment/` | one file per experiment: one task, one scene representation, one policy, its training augmentations, its train/validation split and name; it inherits `base.yaml`, a variant of an experiment inherits that experiment |
| `task/` | the ManiSkill env: name, env id, piece, max_steps, its callbacks, and its dataset subfolder |
| `scene_representation/` | what the policy sees and how: parameters stamped into the dataset, depth source, cameras, observation-wrapper builder, dataset class, point sampling (`train_point_sampling`, `val_point_sampling`), its callbacks |
| `augmentation/` | random variations of the training samples; an experiment adds one to `train_augmentations` with `- /augmentation@train_augmentations.<name>: <name>` |
| `policy/` | the network, its frame (`representation_space`), horizon, observation and action steps |
| `base.yaml` | settings every experiment shares (evaluation, training, logging), and the `dataset`, `shape_meta` and `env_runner` assembled from the selected files |
| `dp3_legacy/` | upstream's MetaWorld, Adroit, DexArt and RealDex configs, archived |

Every value is defined in exactly one file. `${merge:a,b}` in `base.yaml` joins two dictionaries
and fails if both define the same key. Datasets live in
`datasets/<task>/<scene representation>[/<piece>]`, a directory of datasets, one per recording.
A fact about a task that only one scene representation reads (its regions of interest, GSWorld's
scanned scene) lives with that representation, keyed by the task's env id. `fused_pcd.yaml`,
`fused_pcd_roi.yaml`, `point_cloud.yaml` and `policy/diffusion_unet.yaml` are parents, never
selected directly.

## Code

`3D-Diffusion-Policy/diffusion_policy_3d/`:

| module | holds |
|---|---|
| `scene_representations/perception_utils.py` | camera geometry shared by every representation: depth in meters, camera poses, backprojection, fusion of all cameras, voxel reduction |
| `scene_representations/fused_pcd.py` | `fused_pcd()`: one frame to the dense or sparse cloud |
| `scene_representations/roi_selection/` | one `RoiSelection` per task: its regions, phases and region clouds (static and phased ROI) |
| `scene_representations/point_sampling.py` | farthest point sampling of a cloud, of every region of a cloud, of the stored pools; `PointCloudFPS` and `RegionalFPS` sample a training batch |
| `scene_representations/*_scene_mapper.py` | stateful mappers: spatial-memory point cloud, DynaGSLAM |
| `dataset/*_memmap_dataset.py` | datasets reading the converted memmaps |
| `dataset/data_augmentations.py` | training augmentations (`PlanarRigidTransform`, `FlippedRegions`, `ShiftedPhaseSwitches`), their schedules, and `compose_batch_transforms` |
| `env/maniskill/observation_wrapper/` | rollout wrappers, one per representation |
| `env_runner/` | `ManiSkillRunner`, the wrapper builders per representation, callbacks |

A training batch goes from the dataset to the GPU, through the experiment's
`train_augmentations` in their order, then through the scene representation's
`train_point_sampling`; validation uses `val_point_sampling` alone (`compose_batch_transforms`).
The same frame-to-cloud function and point sampling serve the converter, training and the
rollout wrapper.

Rollouts run inside training via `ManiSkillRunner`, so a training run also exercises the
environment and the wrapper chain.

- Every rollout runs in the env its start state was recorded in. The converter stamps the
  recording's env id, `gymnasium.make` arguments and simulation and control rate into the
  dataset. The runner sets only `obs_mode`, `depth_mode`, `control_mode` and `max_episode_steps`
  itself, and asserts that the env runs at the stamped rate.
- `env_runner.num_workers` processes roll out the episodes in parallel, each with its own envs,
  callbacks and policy copy. A callback therefore keeps state only within an episode:
  `at_episode_end` returns its record of the episode, `at_run_end` receives the records of all
  episodes.
- The policy reads only the last `n_obs_steps` observations of an action chunk, so the fused
  point-cloud wrapper renders the cameras only for those steps, and keeps the images on the GPU.

Dataset classes and most wrappers have a `__main__` smoke test reporting shapes, normalizer
statistics and throughput:

```bash
python -m diffusion_policy_3d.dataset.pcd_memmap_dataset
```

## Adding a baseline

A baseline is one representation used twice, offline to build the dataset and online during
rollout:

```
offline   h5 recording  ->  converter  ->  memmap  ->  dataset class  ->  policy
online    live env      ->  observation wrapper  ------------------->  policy
```

Both paths drive the same **scene mapper**, a stateful reconstruction component with `reset`,
`integrate_frame` and `get_scene_representation` (`scene_representations/base_scene_mapper.py`).
One implementation serving both is what keeps training data and rollout observations identical.

A new baseline needs:

1. A mapper in `scene_representations/`, shared camera geometry in its `perception_utils.py` and
   point sampling in its `point_sampling.py`.
2. A `config/scene_representation/<name>.yaml`, whose `params` are the single source of truth for
   mapper parameters.
3. A converter in the outer repository that builds the mapper from that yaml and stamps the
   effective values into the dataset.
4. An observation wrapper in `env/maniskill/observation_wrapper/<name>/` and an entry point in
   `env_runner/maniskill_env_obs_wrapper_builder.py`.
5. Its builder, dataset class and point sampling in that same yaml, and an experiment in
   `config/experiment/`.

Conventions:

- Callers build mappers, so wrappers receive one rather than constructing it.
- The builder asserts the composed `params` equal the dataset's stamp, so editing them after
  converting fails loudly instead of evaluating on a representation the policy never saw.
- Mappers return the full representation. Downsampling to the policy's fixed size is a separate
  call: the scene representation's point sampling on the GPU when training, deterministic per
  step at rollout.
- Training augmentations belong to the experiment and run before the point sampling. One that
  needs a certain representation or action space asserts it.
- Wrappers change env state, callbacks in `env_runner/maniskill_callbacks.py` only observe it.
- Shared helpers are module-level functions, not staticmethods, so each has one owner.

## Relation to upstream DP3

Replaces the per-representation env runners with one `ManiSkillRunner` plus injected observation
wrappers, adds the scene-mapper abstraction, and adds ManiSkill/GSWorld memmap datasets with GPU
data augmentations. Upstream's Adroit, DexArt and MetaWorld code remains untouched; their configs
are archived in `config/dp3_legacy/` and do not run with the current `train.py`.

Built on 3D Diffusion Policy by Yanjie Ze et al., MIT licensed, see [LICENSE](LICENSE).
