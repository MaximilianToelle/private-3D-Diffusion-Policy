from diffusion_policy_3d.scene_representations.roi_selection.base import ROI_SELECTION_MODES, RoiSelection
from diffusion_policy_3d.scene_representations.roi_selection.insert_fmb_object import (
    InsertFmbObjectCoarseBoardRoiSelection, InsertFmbObjectRoiSelection, InsertFmbObjectSquareHoleRoiSelection)
from diffusion_policy_3d.scene_representations.roi_selection.stack_blocks import StackBlocksRoiSelection

# the config's scene_representation.roi_selection -> RoiSelection: the env id for the task's own, a
# name for a variant of it
ROI_SELECTIONS = {
    "InsertFmbObjectFr3Env-v1": InsertFmbObjectRoiSelection,
    "InsertHeldFmbObjectFr3Env-v1": InsertFmbObjectRoiSelection,
    "StackBlocksFr3Env-v1": StackBlocksRoiSelection,
    "insert_fmb_square_hole": InsertFmbObjectSquareHoleRoiSelection,
    "insert_fmb_coarse_board": InsertFmbObjectCoarseBoardRoiSelection,
}
