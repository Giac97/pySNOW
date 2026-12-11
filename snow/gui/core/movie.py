"""Movies from rendered frames: overlay text with frame attributes, and assembly of PNG frames into MP4/WebM
(ffmpeg) or GIF (Pillow, or ffmpeg)."""

import glob
import os
import re
import shutil
import string
import subprocess

FORMATS = {"MP4 (H.264)": ".mp4", "MP4 (H.265/HEVC, smaller)": ".mp4", "WebM (VP9)": ".webm",
           "MOV (ProRes 4444, for editing)": ".mov", "MKV (FFV1, lossless)": ".mkv", "Animated GIF": ".gif",
           "PNG frames (folder)": ""}
# formats keeping a transparent background
ALPHA_FORMATS = ("WebM (VP9)", "MOV (ProRes 4444, for editing)", "MKV (FFV1, lossless)", "PNG frames (folder)")
# formats with a quality setting (constant rate factor of x264: 0 lossless, 18 visually lossless, 23 default)
QUALITY_FORMATS = ("MP4 (H.264)", "MP4 (H.265/HEVC, smaller)", "WebM (VP9)")
QUALITY_PRESETS = {"Web (small file)": 28, "Presentation (PowerPoint, Keynote)": 21, "High quality": 17,
                   "Near lossless": 10}
SPEEDS = ["fast", "medium", "slow"]


class _Formatter(string.Formatter):
    """str.format with attribute names containing spaces/brackets, e.g. {Time (ps):.2f}; unknown names give '–'."""

    def parse(self, text):
        # split on fields by hand: names may contain '(' ')' '%' ' ' which str.format handles, but also ':' only
        # as the format separator (the last ':' inside the braces)
        out = []
        pos = 0
        for m in re.finditer(r"\{([^{}]*)\}", text):
            literal = text[pos:m.start()].replace("{{", "{").replace("}}", "}")
            body = m.group(1)
            name, spec = (body.rsplit(":", 1) + [""])[:2] if ":" in body else (body, "")
            out.append((literal, name, spec, None))
            pos = m.end()
        if pos < len(text):
            out.append((text[pos:], None, None, None))
        return out

    def get_field(self, name, args, kwargs):
        return kwargs.get(name.strip(), _MISSING), name

    def format_field(self, value, spec):
        if value is _MISSING:
            return "–"
        try:
            return format(value, spec)
        except (ValueError, TypeError):
            return str(value)


class _Missing:
    pass


_MISSING = _Missing()


def format_overlay(template: str, attributes: dict, frame_index: int = 0, time_label: str = "") -> str:
    """Text of the overlay for one frame: {Name} or {Name:.2f} are replaced by the attributes of the frame
    (plus {Frame}); unknown names are shown as '–'."""
    values = dict(attributes)
    values.setdefault("Frame", frame_index)
    return _Formatter().vformat(template, (), values)


def find_ffmpeg():
    """Path of an ffmpeg executable (PATH, or the one bundled with imageio-ffmpeg), or None."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ffmpeg_command(ffmpeg, pattern, output, fps, crf=18, alpha=False, encoder=None, speed="slow",
                   gif_colors=256):
    """Command encoding the numbered PNG files `pattern` (e.g. frame_%05d.png) into `output`.

    encoder: a key of FORMATS (default: from the extension); crf: quality as the constant rate factor of x264
    (lower is better; mapped to the scales of x265 and VP9); alpha: keep the transparency (WebM, ProRes 4444,
    FFV1); speed: fast / medium / slow encoding (slower: smaller files at the same quality)."""
    ext = os.path.splitext(output)[1].lower()
    if encoder is None:
        encoder = {".webm": "WebM (VP9)", ".gif": "Animated GIF", ".mov": "MOV (ProRes 4444, for editing)",
                   ".mkv": "MKV (FFV1, lossless)"}.get(ext, "MP4 (H.264)")
    base = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", pattern]
    even = ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]      # 4:2:0 chroma needs even sizes
    x264_speed = {"fast": "fast", "medium": "medium", "slow": "slow"}.get(speed, "slow")
    if encoder == "Animated GIF":
        return base + ["-vf", f"split[a][b];[a]palettegen=stats_mode=diff:max_colors={int(gif_colors)}[p];"
                              "[b][p]paletteuse=dither=bayer:bayer_scale=4", output]
    if encoder == "WebM (VP9)":
        cpu = {"fast": "4", "medium": "2", "slow": "1"}.get(speed, "1")
        return base + even + ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(min(63, int(crf) + 13)),
                              "-row-mt", "1", "-cpu-used", cpu, "-pix_fmt", "yuva420p" if alpha else "yuv420p",
                              output]
    if encoder == "MP4 (H.265/HEVC, smaller)":
        return base + even + ["-c:v", "libx265", "-crf", str(min(51, int(crf) + 5)), "-preset", x264_speed,
                              "-tag:v", "hvc1", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                              "-x265-params", "log-level=error", output]
    if encoder == "MOV (ProRes 4444, for editing)":
        return base + ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le" if alpha else
                       "yuv444p10le", "-vendor", "apl0", output]
    if encoder == "MKV (FFV1, lossless)":
        return base + ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgra" if alpha else "bgr0", output]
    return base + even + ["-c:v", "libx264", "-crf", str(int(crf)), "-preset", x264_speed, "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", output]


def assemble(frames_dir, output, fps, prefix="frame_", alpha=False, encoder=None, crf=18, speed="slow",
             gif_colors=256):
    """Encode the PNG files `prefix#####.png` of `frames_dir` into `output` (encoder and options: see
    ffmpeg_command)."""
    files = sorted(glob.glob(os.path.join(frames_dir, f"{prefix}*.png")))
    if not files:
        raise ValueError("No frames were rendered")
    ext = os.path.splitext(output)[1].lower()
    ffmpeg = find_ffmpeg()
    if ext == ".gif" and ffmpeg is None:
        from PIL import Image
        images = [Image.open(f).convert("RGB") for f in files]
        images = [im.convert("P", palette=Image.ADAPTIVE, colors=min(255, int(gif_colors))) for im in images]
        images[0].save(output, save_all=True, append_images=images[1:], duration=int(round(1000 / fps)), loop=0,
                       optimize=True)
        return output
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found: install it (e.g. conda install ffmpeg, or pip install "
                           "imageio-ffmpeg), or export a GIF or PNG frames")
    pattern = os.path.join(frames_dir, f"{prefix}%05d.png")
    result = subprocess.run(ffmpeg_command(ffmpeg, pattern, output, fps, crf, alpha, encoder, speed,
                                           gif_colors), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(result.stderr or result.stdout).strip()[-500:]}")
    return output


def frame_numbers(start, stop, step):
    """Frame indices from start to stop (included) every step."""
    step = max(1, int(step))
    return list(range(int(start), int(stop) + 1, step))
