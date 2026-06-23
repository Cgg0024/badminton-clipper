import sys
from pathlib import Path
from config import ClipperConfig
from analyzer import BadmintonAnalyzer
from clipper import VideoClipper


def main():
    config = ClipperConfig(
        video_path="input.mp4",
        bgm_path="bgm.mp3",
        output_dir="output",
    )

    if len(sys.argv) >= 2:
        config.video_path = sys.argv[1]
    if len(sys.argv) >= 3:
        config.bgm_path = sys.argv[2]
    if len(sys.argv) >= 4:
        config.output_dir = sys.argv[3]

    if not Path(config.video_path).exists():
        print(f"错误: 视频文件不存在 -> {config.video_path}")
        sys.exit(1)

    print("=" * 50)
    print("  智能羽毛球视频剪辑工具")
    print("=" * 50)
    print(f"  视频: {config.video_path}")
    print(f"  BGM:  {config.bgm_path}")
    print(f"  输出: {config.output_dir}")
    print("=" * 50)

    print("\n[1/3] 正在分析视频，检测发球和落地...")
    analyzer = BadmintonAnalyzer(config)
    rallies = analyzer.analyze()
    print(f"  检测到 {len(rallies)} 个精彩回合")

    if not rallies:
        print("  未检测到任何回合，退出。")
        return

    clipper = VideoClipper(config)

    print("\n[2/3] 正在裁剪回合并混入 BGM...")
    mixed_clips = []
    for i, rally in enumerate(rallies):
        raw_path = clipper.clip_rally(rally, i + 1)
        mixed_path = str(
            Path(config.output_dir) / f"rally_{i + 1:04d}_bgm.mp4"
        )
        if Path(config.bgm_path).exists():
            clipper.mix_bgm(raw_path, config.bgm_path, mixed_path)
            mixed_clips.append(mixed_path)
        else:
            print(f"  提示: BGM 文件不存在，跳过混音 -> {config.bgm_path}")
            mixed_clips.append(raw_path)
        print(f"  回合 {i + 1}: {rally.serve_time:.1f}s -> {rally.land_time:.1f}s")

    print("\n[3/3] 正在合成最终成片...")
    if len(mixed_clips) > 1:
        final_path = clipper.concat_all(mixed_clips)
        print(f"  成片: {final_path}")
    elif len(mixed_clips) == 1:
        print(f"  成片: {mixed_clips[0]}")
    else:
        print("  无片段可合成")

    print("\n" + "=" * 50)
    print("  处理完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
