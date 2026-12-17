"""ROI selection of the FMB insertion (InsertFmbObjectFr3Env-v1, InsertHeldFmbObjectFr3Env-v1)."""
import numpy as np
import sapien
import torch
import trimesh

from diffusion_policy_3d.scene_representations.roi_selection.base import RoiSelection
from gsplat_envs.mani_skill.utils.building.actors.fmb_object import FmbBoard, FmbObject


class InsertFmbObjectRoiSelection(RoiSelection):
    """The hole region is the board and the table inside a vertical cylinder around the hole's
    axis (hole_radius), from below the table top to the board's top face: the board around the
    hole, its walls and the table at its bottom."""
    SEGMENTED_REGIONS = {
        "fingers": ("fr3_leftfinger", "fr3_rightfinger"),
        "piece": ("piece",),
        "hole": ("board", "table-workspace"),
    }
    ACTIVE_REGIONS_PER_PHASE = {
        "grasp": ("fingers", "piece"),
        "insert": ("piece", "hole"),
        "release": ("fingers", "piece"),
    }
    HOLE_MARGIN = 0.01  # m, of the hole region beyond the piece's circumradius
    # world z of the hole region: from 1 cm below the table top to the board's top face (+1 mm)
    HOLE_REGION_HEIGHT = (-0.01, FmbBoard.HEIGHT + 0.001)

    def __init__(self, env_kwargs, segmentation_id_to_name, device):
        super().__init__(env_kwargs, segmentation_id_to_name, device)
        piece = FmbObject.from_name(env_kwargs["piece"])
        self.hole_in_board = FmbBoard(piece.size).hole_pose(piece)
        # the piece's circumradius about its vertical axis plus HOLE_MARGIN
        vertices = trimesh.load(piece.visual_file, force="mesh").vertices
        self.hole_radius = float(np.linalg.norm(vertices[:, :2], axis=1).max()) + self.HOLE_MARGIN

    def assign_regions(self, points, regions, actor_poses):
        hole = list(self.SEGMENTED_REGIONS).index("hole")
        return torch.where((regions == hole) & ~self.in_hole_region(points, actor_poses["board"]), -1, regions)

    def in_hole_region(self, points, board):
        low, high = self.HOLE_REGION_HEIGHT
        return (self.distance_to_hole(points, board) <= self.hole_radius) & (points[:, 2] >= low) & (points[:, 2] <= high)

    def distance_to_hole(self, points, board):
        """Horizontal distance (P,) of the points to the hole's axis."""
        hole_center_xy = points.new_tensor((sapien.Pose(p=board[:3], q=board[3:7]) * self.hole_in_board).p[:2])
        return (points[:, :2] - hole_center_xy).norm(dim=-1)

    @classmethod
    def dataset_stamp(cls):
        return dict(super().dataset_stamp(), hole_margin=cls.HOLE_MARGIN, hole_region_height=list(cls.HOLE_REGION_HEIGHT))


class InsertFmbObjectSquareHoleRoiSelection(InsertFmbObjectRoiSelection):
    """The hole region is a square of half side hole_radius around the hole, its sides parallel to
    the board's edges, so that its outline carries the board's yaw (from the ground-truth pose)."""

    def distance_to_hole(self, points, board):
        """The larger one of the two distances (P,) to the hole's axis along the board's edges."""
        board_pose = sapien.Pose(p=board[:3], q=board[3:7])
        hole_center_xy = points.new_tensor((board_pose * self.hole_in_board).p[:2])
        board_edges_xy = points.new_tensor(board_pose.to_transformation_matrix()[:2, :2])
        return ((points[:, :2] - hole_center_xy) @ board_edges_xy).abs().amax(dim=-1)

    @classmethod
    def dataset_stamp(cls):
        return dict(super().dataset_stamp(), hole_region_outline="square")


class InsertFmbObjectCoarseBoardRoiSelection(InsertFmbObjectRoiSelection):
    """The cylindrical hole region, and the rest of the board as a fourth region of 128 points, whose
    outline carries the board's yaw."""
    SEGMENTED_REGIONS = {
        "fingers": ("fr3_leftfinger", "fr3_rightfinger"),
        "piece": ("piece",),
        "hole": ("table-workspace",),   # and the board's points around the hole (assign_regions)
        "board": ("board",),
    }
    ACTIVE_REGIONS_PER_PHASE = {
        "grasp": ("fingers", "piece"),
        "insert": ("piece", "hole", "board"),
        "release": ("fingers", "piece"),
    }
    FIXED_POINTS = {"board": 128}

    def assign_regions(self, points, regions, actor_poses):
        hole, board = (list(self.SEGMENTED_REGIONS).index(region) for region in ("hole", "board"))
        around_hole = self.distance_to_hole(points, actor_poses["board"]) <= self.hole_radius
        regions = torch.where((regions == board) & around_hole, hole, regions)
        return super().assign_regions(points, regions, actor_poses)
