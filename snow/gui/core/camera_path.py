"""Camera motion for movies: orbits around the rotation center and paths through keyframes.

A camera state is a dict with position, focal_point, view_up (3-vectors), view_angle and parallel_scale (the
format of MainWindow._camera_state). Between two keyframes the focal point, the distance and the parallel scale are
interpolated (Catmull-Rom for the focal point, eased in time), the viewing direction and the up vector are rotated
along great circles (slerp), so the camera turns around the structure instead of cutting through it.
"""

import json
from dataclasses import dataclass, field

import numpy as np


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def slerp(a, b, t):
    """Spherical interpolation of unit vectors (falls back to linear for nearly (anti)parallel vectors)."""
    a, b = _unit(a), _unit(b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        return _unit(a + t * (b - a))
    if dot < -0.9995:                           # opposite: rotate through any perpendicular direction
        perp = _unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return _unit(a * np.cos(np.pi * t) + perp * np.sin(np.pi * t))
    omega = np.arccos(dot)
    return (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)


def ease(t, kind="smooth"):
    t = float(np.clip(t, 0.0, 1.0))
    if kind == "linear":
        return t
    return t * t * (3 - 2 * t)                 # smoothstep: starts and stops gently


def rotate(v, axis, angle):
    """Rodrigues rotation of v around a unit axis by angle (radians)."""
    k = _unit(axis)
    v = np.asarray(v, float)
    return v * np.cos(angle) + np.cross(k, v) * np.sin(angle) + k * np.dot(k, v) * (1 - np.cos(angle))


def _state(position, focal, up, angle, scale):
    return {"position": [float(x) for x in position], "focal_point": [float(x) for x in focal],
            "view_up": [float(x) for x in _unit(up)], "view_angle": float(angle), "parallel_scale": float(scale)}


def orbit(state, n_frames, degrees=360.0, axis="view up", elevation=0.0):
    """Camera states turning around the focal point: `axis` 'view up' (turntable on screen), 'x', 'y', 'z' or a
    vector; `elevation` (degrees) tilts the orbit up and down once along the way (wobble)."""
    focal = np.asarray(state["focal_point"], float)
    offset = np.asarray(state["position"], float) - focal
    up = _unit(state["view_up"])
    ax = {"view up": up, "x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}.get(
        axis, axis) if isinstance(axis, str) else np.asarray(axis, float)
    ax = _unit(ax)
    out = []
    n = max(1, int(n_frames))
    for k in range(n):
        angle = np.radians(degrees) * k / n          # the last frame does not repeat the first: seamless loops
        off = rotate(offset, ax, angle)
        u = rotate(up, ax, angle)
        if elevation:
            side = _unit(np.cross(off, u))
            tilt = np.radians(elevation) * np.sin(2 * np.pi * k / n)
            off, u = rotate(off, side, tilt), rotate(u, side, tilt)
        out.append(_state(focal + off, focal, u, state.get("view_angle", 30.0), state.get("parallel_scale", 1.0)))
    return out


@dataclass
class Keyframe:
    camera: dict
    duration: float = 2.0          # seconds to reach the next keyframe
    hold: float = 0.0              # seconds spent still at this keyframe
    frame: int = -1                # trajectory frame shown here (-1: not set)
    name: str = ""


@dataclass
class CameraPath:
    keyframes: list = field(default_factory=list)
    easing: str = "smooth"

    def total_time(self):
        if not self.keyframes:
            return 0.0
        return sum(k.hold for k in self.keyframes) + sum(k.duration for k in self.keyframes[:-1])

    def _segment(self, t):
        """(index of the keyframe, local fraction 0-1 towards the next, holding?) at time t."""
        for i, k in enumerate(self.keyframes):
            if t <= k.hold or i == len(self.keyframes) - 1:
                return i, 0.0, True
            t -= k.hold
            if t <= k.duration:
                return i, t / k.duration if k.duration > 0 else 1.0, False
            t -= k.duration
        return len(self.keyframes) - 1, 0.0, True

    def camera_at(self, t):
        if not self.keyframes:
            raise ValueError("The camera path has no keyframes")
        i, f, holding = self._segment(t)
        if holding or i + 1 >= len(self.keyframes):
            return dict(self.keyframes[i].camera)
        f = ease(f, self.easing)
        cams = [k.camera for k in self.keyframes]
        a, b = cams[i], cams[i + 1]
        p0 = np.asarray(cams[max(i - 1, 0)]["focal_point"], float)
        p1, p2 = np.asarray(a["focal_point"], float), np.asarray(b["focal_point"], float)
        p3 = np.asarray(cams[min(i + 2, len(cams) - 1)]["focal_point"], float)
        focal = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2
                       + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)        # Catmull-Rom
        oa = np.asarray(a["position"], float) - p1
        ob = np.asarray(b["position"], float) - p2
        da, db = np.linalg.norm(oa), np.linalg.norm(ob)
        distance = da * (db / da) ** f if da > 0 and db > 0 else da + f * (db - da)
        direction = slerp(oa, ob, f)
        up = slerp(a["view_up"], b["view_up"], f)
        up = _unit(up - np.dot(up, direction) * direction)       # keep it perpendicular to the view
        angle = a.get("view_angle", 30) + f * (b.get("view_angle", 30) - a.get("view_angle", 30))
        scale = a.get("parallel_scale", 1) * (b.get("parallel_scale", 1) / a.get("parallel_scale", 1)) ** f \
            if a.get("parallel_scale", 1) > 0 and b.get("parallel_scale", 1) > 0 else a.get("parallel_scale", 1)
        return _state(focal + distance * direction, focal, up, angle, scale)

    def frame_at(self, t):
        """Trajectory frame at time t from the frames of the keyframes (interpolated, -1 if none set)."""
        times, frames, acc = [], [], 0.0
        for k in self.keyframes:
            if k.frame >= 0:
                times += [acc, acc + k.hold]
                frames += [k.frame, k.frame]
            acc += k.hold + k.duration
        if not frames:
            return -1
        return int(round(np.interp(t, times, frames)))

    def sample(self, fps):
        """[(camera state, trajectory frame or -1)] for every movie frame."""
        n = max(1, int(round(self.total_time() * fps)) + 1)
        return [(self.camera_at(k / fps), self.frame_at(k / fps)) for k in range(n)]

    def to_dict(self):
        return {"easing": self.easing, "keyframes": [vars(k) for k in self.keyframes]}

    @classmethod
    def from_dict(cls, d):
        return cls([Keyframe(**k) for k in d.get("keyframes", [])], d.get("easing", "smooth"))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


def trajectory_frames(frames, n_images):
    """Trajectory frame of every image when `frames` are stretched (or compressed) over n_images."""
    if not frames:
        return [-1] * n_images
    return [frames[min(len(frames) - 1, int(k * len(frames) / max(n_images, 1)))] for k in range(n_images)]
