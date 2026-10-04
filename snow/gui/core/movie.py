"""Movies from rendered frames: overlay text with frame attributes, and assembly of PNG frames into MP4/WebM
(ffmpeg) or GIF (Pillow, or ffmpeg)."""

import glob
import os
import re
import shutil
import string
import subprocess

FORMATS = {"MP4 (H.264)": ".mp4", "WebM (VP9)": ".webm", "Animated GIF": ".gif", "PNG frames (folder)": ""}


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


def ffmpeg_command(ffmpeg, pattern, output, fps, crf=18):
    """Command encoding the numbered PNG files `pattern` (e.g. frame_%05d.png) into `output`."""
    ext = os.path.splitext(output)[1].lower()
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", pattern,
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]      # H.264/VP9 with yuv420p need even sizes
    if ext == ".webm":
        cmd += ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf + 13), "-pix_fmt", "yuv420p"]
    elif ext == ".gif":
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", pattern, "-vf",
               "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"]
    else:
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags",
                "+faststart"]
    return cmd + [output]


def assemble(frames_dir, output, fps, prefix="frame_"):
    """Encode the PNG files `prefix#####.png` of `frames_dir` into `output` (.mp4, .webm or .gif)."""
    files = sorted(glob.glob(os.path.join(frames_dir, f"{prefix}*.png")))
    if not files:
        raise ValueError("No frames were rendered")
    ext = os.path.splitext(output)[1].lower()
    ffmpeg = find_ffmpeg()
    if ext == ".gif" and ffmpeg is None:
        from PIL import Image
        images = [Image.open(f).convert("RGB") for f in files]
        images = [im.convert("P", palette=Image.ADAPTIVE, colors=255) for im in images]
        images[0].save(output, save_all=True, append_images=images[1:], duration=int(round(1000 / fps)), loop=0,
                       optimize=True)
        return output
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found: install it (e.g. conda install ffmpeg, or pip install "
                           "imageio-ffmpeg), or export a GIF or PNG frames")
    pattern = os.path.join(frames_dir, f"{prefix}%05d.png")
    result = subprocess.run(ffmpeg_command(ffmpeg, pattern, output, fps), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(result.stderr or result.stdout).strip()[-500:]}")
    return output


def frame_numbers(start, stop, step):
    """Frame indices from start to stop (included) every step."""
    step = max(1, int(step))
    return list(range(int(start), int(stop) + 1, step))
