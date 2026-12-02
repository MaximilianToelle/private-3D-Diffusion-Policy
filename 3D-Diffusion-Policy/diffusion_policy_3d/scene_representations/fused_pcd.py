"""
The fused point-cloud representations fused_pcd_dense and fused_pcd_sparse
(config/scene_representation/fused_pcd_{dense,sparse}.yaml): one frame of all cameras to the
cloud the converter stores pools of and the observation wrapper samples. The region-of-interest
representations select their regions in roi_selection/.
"""

from diffusion_policy_3d.scene_representations.perception_utils import fuse_cameras, voxel_downsample_nearest_to_center


def fused_pcd(depths_m, normals_gl, segmentations, intrinsics, cam2worlds_cv, is_body, scene_representation):
    """One frame of the fused_pcd_dense / fused_pcd_sparse representation
    (config/scene_representation/fused_pcd.yaml), for the converter and the observation wrapper:
    the cameras fused (fuse_cameras), the points selected and one point kept per voxel. Without a
    crop_box the selected points are those whose segmentation label is_body (bool lookup by
    label) marks, one per voxel and segmented body. The converter stores a farthest_point_pool of
    the result, the wrapper samples it directly. Returns points (N, 3) and unit normals (N, 3)."""
    cloud, labels = fuse_cameras(depths_m, segmentations, intrinsics, cam2worlds_cv, normals_gl=normals_gl)
    points, normals = cloud[:, :3], cloud[:, 3:]
    crop_box = scene_representation["crop_box"]
    if crop_box is None:
        selected = is_body[labels]
        voxel_labels = labels[selected]
    else:
        box = points.new_tensor(crop_box)
        selected = ((points >= box[0]) & (points <= box[1])).all(dim=-1)
        voxel_labels = None  # no segmentation in the crop-box variant
    points, normals = points[selected], normals[selected]
    kept = voxel_downsample_nearest_to_center(points, scene_representation["voxel_size"], voxel_labels)
    return points[kept], normals[kept]
