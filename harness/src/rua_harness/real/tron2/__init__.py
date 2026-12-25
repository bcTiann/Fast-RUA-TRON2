"""Calibrated TRON2 observation and Fast-RUA integration."""

GRASP_OFFSETS_MM = (30, 42)
DEFAULT_GRASP_OFFSET_MM = 42

CHAPTER_PROMPT = "tron2"
PROMPT_FOLDERS = {
    CHAPTER_PROMPT: "tron2",
    "v1": "tron2_v1",
    "v2": "tron2_v2",
    "v2-a": "tron2_v2_a",
}
DEFAULT_PROMPT = "v1"


def grasp_offset(prompt, offset=None):
    """The reviewed six chapters describe only the 30 mm grasp point."""
    if prompt == CHAPTER_PROMPT:
        if offset is not None and offset != 30:
            raise ValueError("--prompt tron2 requires --grasp-offset-mm 30")
        return 30
    return DEFAULT_GRASP_OFFSET_MM if offset is None else offset
