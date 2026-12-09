from diffusion_policy_3d.scene_representations.roi_selection.base import ROI_SELECTION_MODES, RoiSelection
from diffusion_policy_3d.scene_representations.roi_selection.insert_fmb_object import InsertFmbObjectRoiSelection
from diffusion_policy_3d.scene_representations.roi_selection.stack_blocks import StackBlocksRoiSelection

# env id -> the task's RoiSelection
ROI_SELECTIONS = {
    "InsertFmbObjectFr3Env-v1": InsertFmbObjectRoiSelection,
    "InsertHeldFmbObjectFr3Env-v1": InsertFmbObjectRoiSelection,
    "StackBlocksFr3Env-v1": StackBlocksRoiSelection,
}
