"""Post-processing of movie images and render bundles for clusters.

`finalize_image` turns the raw renders of one movie image (per eye, per motion-blur sample) into the final frame:
average, decorations of ray-traced images (annotations, legend, scale bar), atom trails, stereo composition, plot
inset, progress bar, title card, text overlay, fade. It only uses plain data (the configuration of the movie and a
record per image), so the same code serves the live export (snow.gui.app.movie_dialog) and the assembly of a render
bundle: scene files (POV-Ray / Tachyon) written by pySNOW, rendered on a cluster (SLURM array job or any machine),
and finished locally with `assemble_bundle`, without the session that wrote them.
"""

import json
import os
import shlex

import numpy as np

from snow.gui.core import movie, movie_fx

BUNDLE_FILE = "bundle.json"
THREADS_SENTINEL = "987654"           # replaced by ${THREADS} in the render commands


def to_json(value):
    """Plain JSON data (numpy arrays and scalars converted)."""
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def camera_dict(camera):
    return {"position": to_json(camera.position), "focal_point": to_json(camera.focal_point),
            "view_up": to_json(camera.view_up), "view_angle": float(camera.view_angle),
            "parallel": bool(camera.parallel), "parallel_scale": float(camera.parallel_scale)}


def camera_from(d):
    from snow.gui.core.povray import PovCamera
    return PovCamera(np.asarray(d["position"], float), np.asarray(d["focal_point"], float),
                     np.asarray(d["view_up"], float), d["view_angle"], d["parallel"], d["parallel_scale"])


def _annotations(items):
    if not items:
        return None
    return {"texts": [tuple(t) for t in items.get("texts", [])],
            "labels": [(np.asarray(p, float), text, size, color) for p, text, size, color in items.get("labels", [])],
            "arrows": items.get("arrows", [])}


def finalize_image(cfg, rec, images, cameras, png, work):
    """Write the final frame `png` of one image.

    cfg: movie configuration (see snow.gui.app.movie_dialog.MovieDialog.post_config); rec: the record of the image
    (k, time, text, cursor, trail, legend, annotations); images: {eye: [RGBA arrays of the samples]};
    cameras: {eye: (camera dict, image height)}; work: folder for temporary files.
    """
    from snow.gui.app.movie_dialog import draw_overlay
    k = rec["k"]
    fg = cfg["fg"]
    eyes = cfg["eyes"]
    composed = {}
    for eye in eyes:
        img = movie_fx.average(images[eye])
        camera, height = camera_from(cameras[eye][0]), cameras[eye][1]
        if cfg["tracer"]:
            tmp = os.path.join(work, f"eye_{k}_{eye}.png")
            movie_fx.save_image(tmp, img)
            _decorate(cfg, rec, tmp, camera, height)
            img = movie_fx.load_image(tmp)
        if rec.get("trail"):
            trail = cfg["trail"]
            img = movie_fx.draw_trails(img, [np.asarray(p, float) for p in rec["trail"]], camera, trail["color"],
                                       trail["width"], trail["fade"])
        composed[eye] = img
    img = composed["mono"] if len(eyes) == 1 else movie_fx.compose_stereo(cfg["stereo"], composed["left"],
                                                                         composed["right"], k)
    inset = cfg.get("inset")
    if inset is not None and rec.get("cursor") is not None:
        img = movie_fx.plot_inset(img, inset["x"], inset["y"], rec["cursor"], inset["label"], inset["position"],
                                  inset["size"], fg, x_label=inset["x_label"], window=inset["window"])
    if cfg.get("progress"):
        img = movie_fx.progress_bar(img, k / max(cfg["n_images"] - 1, 1), fg, position=cfg["progress"])
    title = cfg.get("title")
    if title and rec["time"] < title["time"]:
        t = title["time"]
        opacity = 1.0 if rec["time"] < 2 * t / 3 else max(0.0, (t - rec["time"]) / (t / 3))
        img = movie_fx.title_card(img, title["title"], title["subtitle"], opacity, fg)
    alpha = cfg["alpha"]
    movie_fx.save_image(png, img, alpha=True)
    if rec.get("text"):
        draw_overlay(png, rec["text"], cfg["text_position"], cfg["text_size"], fg)
    fade = cfg.get("fade")
    amount = movie_fx.fade_amount(rec["time"], cfg["duration"], fade["in"], fade["out"]) if fade else 0.0
    if amount > 0 or not alpha:
        img = movie_fx.load_image(png)
        img = movie_fx.fade(img, amount, cfg["fade_color"])
        movie_fx.save_image(png, img, alpha=alpha)


def _decorate(cfg, rec, png, camera, height):
    """Annotations, legend and scale bar of a ray-traced image."""
    fg = cfg["fg"]
    items = _annotations(rec.get("annotations"))
    if items:
        from snow.gui.core.annotations import draw_on_image
        draw_on_image(png, items, camera, fg)
    legend = rec.get("legend")
    if cfg.get("legend") and legend is not None:
        from snow.gui.core.elements import element_colors
        from snow.gui.core.povray import add_legend
        species = legend.get("species")
        try:
            add_legend(png, legend.get("color_legend"), species, element_colors(species) if species else None, fg)
        except Exception:
            pass                # the frame is still valid without the legend
    if cfg.get("scale_bar") is not None:
        from snow.gui.core.povray import add_scale_bar
        from snow.gui.core.scalebar import ScaleBarStyle
        add_scale_bar(png, camera, height, fg, style=ScaleBarStyle(**cfg["scale_bar"]))


# ============================================================================================
# Bundles
# ============================================================================================

SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --array=0-{last_task}
#SBATCH --cpus-per-task={cpus}
#SBATCH --time={time_limit}
#SBATCH --output=logs/render_%A_%a.out
{extra}
# Render the scenes of a pySNOW movie: task i renders the lines i*{chunk}+1 .. (i+1)*{chunk} of commands.txt.
# Scenes already rendered (PNG present) are skipped, so the job can simply be submitted again after a failure.
# The renderer ({program}) must be in PATH on the compute nodes (e.g. after a module load).
cd "$SLURM_SUBMIT_DIR"
export THREADS=$SLURM_CPUS_PER_TASK
first=$(( SLURM_ARRAY_TASK_ID * {chunk} + 1 ))
last=$(( first + {chunk} - 1 ))
sed -n "${{first}},${{last}}p" commands.txt | while read -r png cmd; do
    [ -s "$png" ] && continue
    eval "$cmd"
done
"""

LOCAL_TEMPLATE = """#!/bin/bash
# Render the scenes of a pySNOW movie on this machine, {parallel} at a time (scenes already rendered are skipped).
cd "$(dirname "$0")"
export THREADS=${{THREADS:-{threads}}}
grep -v '^#' commands.txt | xargs -P {parallel} -L 1 bash -c '[ -s "$0" ] || eval "$@"'
"""


def write_bundle_scripts(folder, commands, program, chunk=20, cpus=8, time_limit="02:00:00", extra="",
                         job_name="snow_movie", parallel=2):
    """commands.txt (one 'output.png command' line per scene), submit.slurm and render_local.sh."""
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    with open(os.path.join(folder, "commands.txt"), "w") as f:
        for png, argv in commands:          # THREADS_SENTINEL in an argument: the threads of the task
            words = [f'"{a.replace(THREADS_SENTINEL, "${THREADS}")}"' if THREADS_SENTINEL in a else shlex.quote(a)
                     for a in argv]
            f.write(f"{png} " + " ".join(words) + "\n")
    n_tasks = max(1, -(-len(commands) // max(1, chunk)))
    extra_lines = "\n".join(f"#SBATCH {line.strip().removeprefix('#SBATCH').strip()}"
                            for line in extra.splitlines() if line.strip())
    with open(os.path.join(folder, "submit.slurm"), "w") as f:
        f.write(SLURM_TEMPLATE.format(job_name=job_name, last_task=n_tasks - 1, cpus=cpus, time_limit=time_limit,
                                      extra=extra_lines, chunk=chunk, program=program))
    with open(os.path.join(folder, "render_local.sh"), "w") as f:
        f.write(LOCAL_TEMPLATE.format(parallel=parallel, threads=max(1, (os.cpu_count() or 2) // parallel)))
    for name in ("submit.slurm", "render_local.sh"):
        os.chmod(os.path.join(folder, name), 0o755)
    with open(os.path.join(folder, "README.txt"), "w") as f:
        f.write(f"""pySNOW movie render bundle ({len(commands)} scenes, {program})

1. Copy this folder to the cluster and submit:   sbatch submit.slurm
   ({n_tasks} array tasks of {chunk} scenes, {cpus} CPUs each; edit the #SBATCH lines if needed)
   or render on any machine:                    ./render_local.sh
2. Copy the folder back (the renders are in renders/).
3. In pySNOW: Export movie → Output → "Assemble a rendered bundle…" and choose this folder: the images are
   finished (overlays, 3D, trails, …) and encoded.
""")
    return n_tasks


def missing_renders(folder):
    with open(os.path.join(folder, BUNDLE_FILE)) as f:
        bundle = json.load(f)
    missing = [raw for image in bundle["images"] for _, _, raw in image["raws"]
               if not os.path.isfile(os.path.join(folder, raw)) or os.path.getsize(os.path.join(folder, raw)) == 0]
    return bundle, missing


def assemble_steps(folder, output=None):
    """Generator finishing the frames of a rendered bundle and encoding them: yields (done, total, label); returns
    the movie path (or the frames folder)."""
    import tempfile
    bundle, missing = missing_renders(folder)
    if missing:
        raise ValueError(f"{len(missing)} scene(s) not rendered yet, e.g. {missing[0]}")
    cfg = bundle["config"]
    frames_dir = os.path.join(folder, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="snow_bundle_")
    total = len(bundle["images"])
    try:
        for n, image in enumerate(bundle["images"]):
            yield n, total, f"Finishing image {n + 1}/{total}…"
            images = {eye: [None] * cfg["samples"] for eye in cfg["eyes"]}
            for eye, s, raw in image["raws"]:
                images[eye][s] = movie_fx.load_image(os.path.join(folder, raw))
            finalize_image(cfg, image["record"], images, image["cameras"],
                           os.path.join(frames_dir, f"frame_{image['record']['k']:05d}.png"), work)
        encode = bundle["encode"]
        if not encode["ext"]:
            return frames_dir
        output = output or os.path.join(folder, os.path.basename(bundle["output"]))
        yield total, total, "Encoding…"
        options = {k: v for k, v in encode.items() if k != "ext"}
        return movie.assemble(frames_dir, output, bundle["fps"], **options)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


__all__ = ["finalize_image", "write_bundle_scripts", "assemble_steps", "missing_renders", "to_json",
           "camera_dict", "camera_from", "BUNDLE_FILE", "THREADS_SENTINEL"]
