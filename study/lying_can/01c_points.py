"""01c - From outlines to things in space: the depth picture turns every outlined pixel into a 3D point.

For one camera: a pixel plus its depth is a point in front of that camera; the camera's known position and
orientation move it into the room's coordinates (x away from the robot, y to its left, z up). The pixels inside one
outline give a cloud of points on the surface of that thing, as far as this camera sees it. Clouds from different
cameras that lie in the same place are the same thing and are joined, so the result has more sides of it.

In the repo this is perception.capture (pixels to points) and the second half of perception.find (clean, join).
Left out here, to keep it short: the check for mirror images on shiny surfaces.

    ./study/lying_can/run.sh 01c        (reads look_*.npz, outlines_*.npz, setup.json; writes things_*.npz, 01c_look_*.jpg, 01c_depth_look_*.jpg)
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "lying_can")
CAMERAS = ("agentview", "frontview", "sideview", "birdview")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def pixels_to_points(depth, focal, position, rotation):
    """The 3D point seen at every pixel, in the room's coordinates: array (height, width, 3)."""
    size = depth.shape[0]
    v, u = np.mgrid[0:size, 0:size] + 0.5 - size / 2  # pixel offsets from the middle of the picture: down, right
    # The viewing ray of each pixel in the camera's own frame. A MuJoCo camera looks along its -z, with y up.
    rays = np.stack([u / focal, -v / focal, -np.ones_like(u)], -1)
    in_camera = rays * depth[..., None]  # go `depth` metres along the viewing direction
    return in_camera @ rotation.T + position  # turn into the room's frame, then shift by where the camera hangs


def shrink(mask, by=2):
    """Take `by` pixels off the rim: pixels on the outline often see past the thing, onto the table behind it."""
    for _ in range(by):
        mask = mask & np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    return mask


def thin(points, cell=0.004):
    """One point per 4 mm cell: a near camera would otherwise count for more than a far one."""
    keys = np.round(points / cell).astype(np.int64)
    return points[np.unique(keys, axis=0, return_index=True)[1]]


def largest_clump(points, cell=0.012):
    """The biggest connected group of points: drops stray points that still saw the background."""
    cells = np.round(points / cell).astype(int)
    keys, back = np.unique(cells, axis=0, return_inverse=True)
    back = back.ravel()
    index, group = {tuple(k): i for i, k in enumerate(keys)}, np.full(len(keys), -1)
    counts, best = np.bincount(back), (0, 0)
    steps = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for start in range(len(keys)):
        if group[start] >= 0:
            continue
        group[start], todo, size = start, [start], 0
        while todo:  # flood fill over neighbouring cells
            i = todo.pop()
            size += counts[i]
            for d in steps:
                j = index.get(tuple(keys[i] + d))
                if j is not None and group[j] < 0:
                    group[j] = start
                    todo.append(j)
        best = max(best, (size, start))
    return points[group[back] == best[1]]


def shared(a, b, cell=0.015):
    """Share of the smaller cloud that lies in or right next to the other one: 1 = same place, 0 = apart."""
    if len(a) > len(b):
        a, b = b, a
    near = {tuple(k + d) for k in np.unique(np.round(b / cell).astype(int), axis=0)
            for d in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))}
    return float(np.mean([tuple(k) in near for k in np.round(a / cell).astype(int)]))


def middle(points):
    return (points.min(0) + points.max(0)) / 2


def things_in(look, outlines, box):
    """Every outlined thing of one look as a cloud of points, joined over the cameras."""
    low, high, things = np.array(box["low"]), np.array(box["high"]), []
    for camera in CAMERAS:
        points = pixels_to_points(look[camera + "_depth"], float(look[camera + "_focal"]),
                                  look[camera + "_position"], look[camera + "_rotation"])
        for score, mask in zip(outlines[camera + "_scores"], outlines[camera + "_masks"]):
            cloud = thin(points[shrink(mask)])
            inside = np.all((cloud > low) & (cloud < high), axis=1)  # on the table, within the robot's reach
            if inside.sum() < 20 or inside.mean() < 0.6:
                print("   %-9s outline with score %.2f dropped: not on the table within reach" % (camera, score))
                continue
            cloud = largest_clump(cloud[inside])
            colour = look[camera + "_rgb"][mask].mean(0)
            # The same thing as one already found by another camera? Then the clouds overlap.
            match = max((t for t in things if camera not in t["cameras"]), key=lambda t: shared(t["points"], cloud), default=None)
            overlap = shared(match["points"], cloud) if match else 0.0
            print("   %-9s outline with score %.2f: %4d points, middle %s, size %s cm%s" % (
                camera, score, len(cloud), middle(cloud).round(3).tolist(), (np.ptp(cloud, axis=0) * 100).round(1).tolist(),
                ", joins a thing seen by %s (%.0f%% overlap)" % ("+".join(match["cameras"]), 100 * overlap) if overlap > 0.35 else ""))
            if overlap > 0.35:
                match["points"] = thin(np.concatenate([match["points"], cloud]))
                match["cameras"].append(camera)
                match["colours"].append(colour)
            else:
                things.append(dict(points=cloud, cameras=[camera], colours=[colour]))
    return things


def draw(things, title):
    """Three views of the clouds, zoomed in on them: from above (x, y), and from two sides (x, z and y, z)."""
    every = np.concatenate([t["points"] for t in things])
    low, high = every.min(0) - [0.06, 0.06, 0.02], every.max(0) + [0.06, 0.06, 0.05]
    scale, pad, font = 1500, 36, ImageFont.truetype(FONT, 18)  # pixels per metre
    panels = [("from above: x to the right, y up", 0, 1), ("from the side: x to the right, z up", 0, 2),
              ("from the front: y to the right, z up", 1, 2)]
    sizes = [(int((high[a] - low[a]) * scale), int((high[b] - low[b]) * scale)) for _, a, b in panels]
    im = Image.new("RGB", (sum(w for w, _ in sizes) + 4 * pad, max(h for _, h in sizes) + 3 * pad), (24, 26, 32))
    pen, left = ImageDraw.Draw(im), pad
    pen.text((pad, 8), title, fill=(255, 255, 255), font=font)
    for (label, a, b), (w, h) in zip(panels, sizes):
        top = 2 * pad
        pen.rectangle([left, top, left + w, top + h], outline=(90, 90, 100))
        pen.text((left, pad + 10), label, fill=(170, 170, 180), font=font)
        for i, t in enumerate(things):
            colour = tuple(int(v) for v in np.clip(np.mean(t["colours"], axis=0) * 1.3 + 40, 0, 255))
            for p in t["points"]:
                x, y = left + (p[a] - low[a]) * scale, top + h - (p[b] - low[b]) * scale
                pen.rectangle([x, y, x + 1, y + 1], fill=colour)
            x = left + (t["points"][:, a].min() - low[a]) * scale
            y = top + h - (t["points"][:, b].max() - low[b]) * scale
            pen.text((x, y - 24), "thing %d" % (i + 1), fill=(255, 255, 255), font=font)
        left += w + pad
    return im


def main():
    box = json.load(open(os.path.join(DATA, "setup.json")))["box"]
    for name in ("a", "b"):
        look = np.load(os.path.join(DATA, "look_%s.npz" % name))
        outlines = np.load(os.path.join(DATA, "outlines_%s.npz" % name))
        print("look %s" % name.upper())
        things = things_in(look, outlines, box)
        saved = {}
        for i, t in enumerate(things):
            size = np.ptp(t["points"], axis=0) * 100
            print("   -> thing %d: seen by %s, %d points, middle %s, %.1f x %.1f cm wide, %.1f cm high" % (
                i + 1, "+".join(t["cameras"]), len(t["points"]), middle(t["points"]).round(3).tolist(), size[0], size[1], size[2]))
            saved["thing%d_points" % i] = t["points"]
            saved["thing%d_colour" % i] = np.mean(t["colours"], axis=0) / 255
        np.savez_compressed(os.path.join(DATA, "things_%s.npz" % name), **saved)
        draw(things, "look %s: the outlined cans as points in the room" % name.upper()).save(
            os.path.join(DATA, "01c_look_%s.jpg" % name), quality=90)
        # What the depth pictures look like, one per camera: near is bright, 2 m and farther is black.
        sheet = Image.new("L", (512 * len(CAMERAS), 512))
        for i, camera in enumerate(CAMERAS):
            d = look[camera + "_depth"]
            grey = np.clip(255 * (1 - (d - 0.3) / (2.0 - 0.3)), 0, 255).astype(np.uint8)
            sheet.paste(Image.fromarray(grey).resize((512, 512)), (512 * i, 0))
        sheet.save(os.path.join(DATA, "01c_depth_look_%s.jpg" % name), quality=88)
    print("saved things_a.npz, things_b.npz, 01c_look_*.jpg, 01c_depth_look_*.jpg in", os.path.normpath(DATA))


if __name__ == "__main__":
    main()
