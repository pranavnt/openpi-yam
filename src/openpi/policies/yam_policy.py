import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

# The bimanual YAM robot has 14-DoF state and action vectors (per arm: 6 joints + 1 gripper).
YAM_ACTION_DIM = 14


def make_yam_example() -> dict:
    """Creates a random input example for the bimanual YAM policy."""
    return {
        "observation/state": np.random.rand(YAM_ACTION_DIM),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/left_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/right_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class YamInputs(transforms.DataTransformFn):
    """
    Converts bimanual YAM dataset inputs into the format expected by the model. Used for both
    training and inference.

    The dataset has three real camera views (top / left / right) which we map to the model's
    third-person + two wrist slots. State and actions are 14-dim and get zero-padded to the model
    action dimension by the downstream model transforms.
    """

    # Determines which model will be used. Do not change this for your own dataset.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # LeRobot stores images as float32 (C,H,W); convert to uint8 (H,W,C). Skipped at inference time
        # when images already arrive as uint8 (H,W,C).
        base_image = _parse_image(data["observation/image"])
        left_wrist_image = _parse_image(data["observation/left_image"])
        right_wrist_image = _parse_image(data["observation/right_image"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
            },
            # All three camera views are real, so none are masked.
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (aka language instruction) to the model.
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class YamOutputs(transforms.DataTransformFn):
    """Converts model outputs back into the bimanual YAM dataset format. Used for inference only."""

    def __call__(self, data: dict) -> dict:
        # Return only the first 14 actions -- the rest is padding added to match the model action dim.
        return {"actions": np.asarray(data["actions"][:, :YAM_ACTION_DIM])}
