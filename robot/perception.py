"""Where things are, from cameras only: SAM 3 outlines plus depth give one point cloud per object.

Uses fixed, calibrated depth cameras and the wrist camera, as a real cell would have. Nothing here reads the
simulator's object poses. Python 3.8.
"""
import base64
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from robosuite.utils import transform_utils as T

SAM3 = os.environ.get("SAM3_URL", "http://127.0.0.1:8020")
CAMERAS = ("agentview", "frontview", "sideview", "birdview")
SIZE = 1024


def aim_cameras(sim, target):
    """Place the three cameras that the policy does not use: one above the table and one on each side."""
    for name, offset in (("birdview", (0.0, 0.0, 1.05)), ("sideview", (0.3, 0.7, 0.5)), ("frontview", (0.3, -0.7, 0.5))):
        i, offset = sim.model.camera_name2id(name), np.array(offset)
        aim = target + ([-0.22, 0.0, 0.0] if name == "birdview" else 0.0)  # nearer to the robot, to see all it can reach
        back = offset / np.linalg.norm(offset)  # a camera looks along its own -z
        right = np.cross([-1.0, 0.0, 0.0] if name == "birdview" else [0.0, 0.0, 1.0], back)
        right = right / np.linalg.norm(right)
        q = T.mat2quat(np.stack([right, np.cross(back, right), back], 1))
        sim.model.cam_pos[i], sim.model.cam_quat[i], sim.model.cam_fovy[i] = aim + offset, q[[3, 0, 1, 2]], 50
    sim.forward()


def capture(sim, cameras=CAMERAS):
    """Colour picture and, per pixel, the 3D point seen there, for each camera."""
    out = {}
    for name in cameras:
        if name not in sim.model.camera_names:
            continue
        rgb, depth = sim.render(camera_name=name, width=SIZE, height=SIZE, depth=True)
        rgb, depth = rgb[::-1], depth[::-1]
        # The camera's calibration: clipping planes, focal length and pose.
        near, far = (v * sim.model.stat.extent for v in (sim.model.vis.map.znear, sim.model.vis.map.zfar))
        metres = near / (1 - depth * (1 - near / far))
        i = sim.model.camera_name2id(name)
        focal = 0.5 * SIZE / np.tan(np.radians(sim.model.cam_fovy[i]) / 2)
        v, u = np.mgrid[0:SIZE, 0:SIZE] + 0.5 - SIZE / 2
        rays = np.stack([u / focal, -v / focal, -np.ones_like(u)], -1)  # the camera looks along its own -z
        points = (rays * metres[..., None]) @ sim.data.cam_xmat[i].reshape(3, 3).T + sim.data.cam_xpos[i]
        out[name] = (np.ascontiguousarray(rgb), points)
    return out


def outlines(rgb, prompts):
    """SAM 3: for each prompt, a list of (score, mask)."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", compress_level=1)
    body = json.dumps({"image": base64.b64encode(buf.getvalue()).decode(), "prompts": list(prompts)}).encode()
    request = urllib.request.Request(SAM3, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        found = json.load(response)
    read = lambda m: np.array(Image.open(io.BytesIO(base64.b64decode(m))).convert("L")) > 0
    return {p: [(m["score"], read(m["mask"])) for m in found[p]] for p in prompts}


def thin(points, cell=0.004):
    k = np.round(points / cell).astype(np.int64) + 5000
    return points[np.unique(k[:, 0] * 10 ** 8 + k[:, 1] * 10 ** 4 + k[:, 2], return_index=True)[1]]


def _largest(points, cell=0.012):
    """The biggest connected clump: drops pixels at the outline that see past the object."""
    cells = np.round(points / cell).astype(int)
    keys, back = np.unique(cells, axis=0, return_inverse=True)
    index, seen, best = {tuple(k): i for i, k in enumerate(keys)}, np.full(len(keys), -1), (0, 0)
    counts = np.bincount(back.ravel())
    near = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for start in range(len(keys)):
        if seen[start] >= 0:
            continue
        seen[start], stack, size = start, [start], 0
        while stack:
            i = stack.pop()
            size += counts[i]
            for d in near:
                j = index.get(tuple(keys[i] + d))
                if j is not None and seen[j] < 0:
                    seen[j] = start
                    stack.append(j)
        best = max(best, (size, start))
    return points[seen[back.ravel()] == best[1]]


def _without_mirror_image(cloud):
    """A shiny surface shows things upside down, and the outline often takes that in, or the surface itself. Such points
    have the depth of the surface: a low flat patch that sticks out beyond the upper part of the thing."""
    height, low = np.ptp(cloud[:, 2]), cloud[:, 2].min()
    upper = cloud[cloud[:, 2] > low + 0.4 * height]
    if height < 0.03 or np.prod(np.ptp(upper, axis=0)) > 0.003:  # flat, or furniture
        return cloud
    out = np.any((cloud[:, :2] < upper[:, :2].min(0) - 0.01) | (cloud[:, :2] > upper[:, :2].max(0) + 0.01), axis=1)
    out &= cloud[:, 2] < low + 0.35 * height
    if out.sum() < 10:
        return cloud
    patch = cloud[out & (np.abs(cloud[:, 2] - np.median(cloud[out, 2])) < 0.004)]
    if len(np.unique((patch[:, :2] / 0.01).round().astype(int), axis=0)) < 15:  # cm2; a handle is smaller
        return cloud
    inside = ~out & (cloud[:, 2] > np.median(patch[:, 2]) - 0.004)  # what stands on that surface cannot be below it
    return _largest(cloud[inside])


def _shrink(mask, n=2):
    for _ in range(n):
        mask = mask & np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    return mask


def grow(mask, n=4):
    mask = mask.copy()
    for _ in range(n):
        old = mask.copy()
        mask[1:] |= old[:-1]
        mask[:-1] |= old[1:]
        mask[:, 1:] |= old[:, :-1]
        mask[:, :-1] |= old[:, 1:]
    return mask


def _centre(p):
    return (p.min(0) + p.max(0)) / 2


def shared(a, b, cell=0.015):
    """Share of the smaller cloud that lies in or next to the other one."""
    if len(a) > len(b):
        a, b = b, a
    if len(a) == 0:
        return 0.0
    grown = {tuple(k + d) for k in np.unique(np.round(b / cell).astype(int), axis=0)
             for d in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))}
    return float(np.mean([tuple(k) in grown for k in np.round(a / cell).astype(int)]))


def find(views, prompts, low, high, plain=(), least=0.35):
    """All things matching the prompts: [{labels: {prompt: score}, points, seen: {camera: mask}}], merged over cameras.
    Only inside the box from low to high: the rest of the room does not matter."""
    things = []
    with ThreadPoolExecutor(4) as pool:  # packing the pictures takes longer than finding things in them
        outlined = dict(zip(views, pool.map(lambda v: outlines(v[0], prompts), views.values())))
    for camera, (rgb, points) in views.items():
        here = []
        for prompt, found in outlined[camera].items():
            for score, mask in found:
                if score < least or mask.sum() < 150:
                    continue
                for t in here:  # the same outline under another name
                    other = t["seen"][camera]
                    both = (mask & other).sum()
                    if both > 0.7 * (mask | other).sum() or (both > 0.9 * mask.sum() and prompt in t["labels"]):
                        t["labels"][prompt] = max(score, t["labels"].get(prompt, 0))
                        break
                else:
                    cloud = thin(points[_shrink(mask)])
                    inside = np.all((cloud > low) & (cloud < high), axis=1)
                    if inside.sum() < 20 or inside.mean() < 0.6:
                        continue
                    cloud = _largest(cloud[inside])
                    cloud = _without_mirror_image(cloud) if len(cloud) > 20 else cloud
                    if len(cloud) > 20:
                        here.append(dict(labels={prompt: score}, points=cloud, seen={camera: mask}))
        # A plain thing that lies wholly inside a bigger outline is a part of it, such as the lining of a basket.
        part = lambda t, o: (t["seen"][camera] & o["seen"][camera]).sum() > 0.9 * t["seen"][camera].sum() and \
            o["seen"][camera].sum() > 1.6 * t["seen"][camera].sum()
        here = [t for t in here if set(t["labels"]) - set(plain) or not any(part(t, o) for o in here if o is not t)]
        # An outline around several things at once says nothing new.
        around = lambda a, b: (a["seen"][camera] & b["seen"][camera]).sum() > 0.8 * b["seen"][camera].sum()
        here = [t for t in here if sum(around(t, o) for o in here if o is not t and set(o["labels"]) & set(t["labels"])) < 2]
        for t in here:
            def alike(o):
                same = set(o["labels"]) & set(t["labels"])
                apart = np.linalg.norm(_centre(o["points"]) - _centre(t["points"]))
                sizes = np.linalg.norm(np.ptp(o["points"], axis=0) - np.ptp(t["points"], axis=0))
                return shared(o["points"], t["points"]) + (0.4 if same and apart < 0.025 and sizes < 0.035 else 0)

            match = max((o for o in things if camera not in o["seen"]), key=alike, default=None)
            if match is not None and alike(match) > 0.35:
                match["points"] = thin(np.concatenate([match["points"], t["points"]]))
                match["seen"].update(t["seen"])
                for k, v in t["labels"].items():
                    match["labels"][k] = max(v, match["labels"].get(k, 0))
            else:
                things.append(t)
    return things
