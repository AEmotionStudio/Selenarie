"""Our own ComfyUI node: keeps the camera that the splat models work out for the photo.

Idol and TripoSplat draw the shape and a camera together. ComfyUI's decoder uses only the
shape, but the camera tells which side of the splat the photo shows, and from how far.
"""

import json
from pathlib import Path

import folder_paths


class SaveSplatCamera:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "filename": ("STRING", {"default": "camera.json"})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "selenarie"

    def save(self, samples, filename):
        both = samples["samples"]
        if not getattr(both, "is_nested", False):
            raise ValueError("these samples hold no camera")
        camera = both.unbind()[1][0, 0].float().cpu().tolist()
        (Path(folder_paths.get_output_directory()) / Path(filename).name).write_text(json.dumps({"camera": camera}))
        return {}


NODE_CLASS_MAPPINGS = {"SaveSplatCamera": SaveSplatCamera}
NODE_DISPLAY_NAME_MAPPINGS = {"SaveSplatCamera": "Save splat camera"}
