import subprocess
from pathlib import Path
from config import ClipperConfig
from analyzer import Rally


class VideoClipper:
    def __init__(self, config: ClipperConfig):
        self.config = config
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    def clip_rally(self, rally: Rally, index: int) -> str:
        output_path = str(
            Path(self.config.output_dir) / f"rally_{index:04d}.mp4"
        )
        start = rally.serve_time
        duration = rally.land_time - rally.serve_time

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", self.config.video_path,
            "-t", str(duration),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-vf", f"scale={self.config.output_width}:{self.config.output_height},fps={self.config.output_fps}",
            output_path,
        ]
        subprocess.run(cmd, capture_output=True)
        return output_path

    def mix_bgm(self, video_path: str, bgm_path: str, output_path: str):
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", bgm_path,
            "-filter_complex",
            (
                f"[1:a]volume={self.config.bgm_volume}[bgm];"
                f"[0:a]volume={self.config.original_volume}[orig];"
                f"[bgm][orig]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            ),
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_path,
        ]
        subprocess.run(cmd, capture_output=True)

    def concat_all(self, clip_paths: list[str], output_name: str = "highlights.mp4"):
        concat_file = Path(self.config.output_dir) / "concat_list.txt"
        with open(concat_file, "w") as f:
            for p in clip_paths:
                f.write(f"file '{Path(p).resolve().as_posix()}'\n")

        output_path = str(Path(self.config.output_dir) / output_name)
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "192k",
            output_path,
        ]
        subprocess.run(cmd, capture_output=True)
        concat_file.unlink(missing_ok=True)
        return output_path
