from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ClipperConfig:
    video_path: str = ""
    bgm_path: str = ""
    output_dir: str = "output"
    model_type: str = "tracknet"
    tracknet_model_path: str = "tracknetv3.pt"
    device: str = "cuda"
    frame_skip: int = 1
    serve_before_sec: float = 1.0
    land_after_sec: float = 1.0
    bgm_volume: float = 0.3
    original_volume: float = 1.0
    min_rally_duration: float = 5.0
    max_rally_duration: float = 90.0
    court_roi: tuple | None = None
    output_fps: int = 30
    output_width: int = 1920
    output_height: int = 1080
    velocity_serve_threshold: float = 2.0
    velocity_land_threshold: float = 2.0
    velocity_low_window: float = 0.3
    occlusion_gap_min: int = 3
    occlusion_gap_max: int = 8
    occlusion_proximity: float = 0.08
    velocity_window_frames: int = 5
    land_confirm_frames: int = 8
    interpolation_max_gap: int = 3
    tracknet_input_size: int = 288
    tracknet_heatmap_threshold: float = 0.5
    tracknet_frame_buffer: int = 9
    tracknet_in_channels: int = 27
    tracknet_out_channels: int = 8
