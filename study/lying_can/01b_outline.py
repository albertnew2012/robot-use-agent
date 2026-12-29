"""01b - Find the cans in the colour pictures: SAM 3 draws an outline (a mask) around everything that fits a word.

SAM 3 is given one picture and one word. It answers with a list of masks, one per thing it found, each with a score
from 0 to 1. A mask is a picture of the same size that is True on the pixels of that thing. Asked for "can" alone it
also outlines cartons and boxes, with lower scores. So it is asked several words, and an outline that comes back
under two words keeps the word with the better score: the milk carton is then a carton, not a can.
Nothing here is 3D yet, and nothing says which can is which: that comes in 01c and 01d.

In the repo this is robot/sam3_server.py (the model) and perception.outlines / the first half of perception.find
(which masks to keep, and under which word).

    ./study/lying_can/run.sh 01b        (reads data/lying_can/look_*.npz, writes outlines_*.npz and 01b_*.jpg)
"""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.expanduser(os.environ.get("SAM3", "~/Desktop/sam3")))
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "lying_can")
CAMERAS = ("agentview", "frontview", "sideview", "birdview")
WORDS = ("can", "carton", "box", "bottle", "basket")  # what stands on this table, in plain words
WANTED = "can"
LEAST_SCORE = 0.35  # below this an outline is not trusted (perception.find)
LEAST_PIXELS = 150  # smaller than this is a speck
SAME = 0.7  # two masks that share this much of their joint area are one thing under two words
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLOURS = [(255, 60, 60), (60, 220, 60), (70, 160, 255), (255, 210, 0), (255, 90, 255), (0, 230, 230)]


@torch.inference_mode()
def outlines(processor, rgb, words):
    """Everything in the picture that SAM 3 takes for one of the words: a list of (word, score, mask)."""
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(Image.fromarray(rgb))  # the picture goes through the image encoder once
        for word in words:
            processor.reset_all_prompts(state)
            found = processor.set_text_prompt(state=state, prompt=word)  # the word picks out the matching things
            masks = found["masks"].squeeze(1).cpu().numpy().astype(bool)  # (how many, height, width)
            scores = found["scores"].float().cpu().numpy()
            out += [(word, float(s), m) for s, m in zip(scores, masks) if s >= LEAST_SCORE and m.sum() >= LEAST_PIXELS]
    return out


def one_word_each(found):
    """Outlines that cover the same pixels are one thing: it keeps the word with the best score."""
    things = []
    for word, score, mask in sorted(found, key=lambda f: -f[1]):  # best first
        for t in things:
            both = (mask & t["mask"]).sum()
            if both > SAME * (mask | t["mask"]).sum():
                t["also"].append("%s %.2f" % (word, score))
                break
        else:
            things.append(dict(word=word, score=score, mask=mask, also=[]))
    return things


def draw(rgb, things, title):
    """The picture with each wanted thing tinted in colour, the others in grey, and word and score next to each."""
    out, n = rgb.astype(float), 0
    for t in things:
        t["colour"] = COLOURS[n % len(COLOURS)] if t["word"] == WANTED else (150, 150, 150)
        n += t["word"] == WANTED
        out[t["mask"]] = 0.45 * out[t["mask"]] + 0.55 * np.array(t["colour"])
    im = Image.fromarray(out.astype(np.uint8))
    pen, font = ImageDraw.Draw(im), ImageFont.truetype(FONT, 24)
    for t in things:
        rows, columns = np.nonzero(t["mask"])
        pen.text((columns.max() + 6, rows.min()), "%s %.2f" % (t["word"], t["score"]), fill=t["colour"], font=font,
                 stroke_width=3, stroke_fill=(0, 0, 0))
    pen.text((14, 10), title, fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    return im.resize((512, 512))


def main():
    processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.3)
    for look in ("a", "b"):
        pictures, kept, sheet = np.load(os.path.join(DATA, "look_%s.npz" % look)), {}, []
        for camera in CAMERAS:
            rgb = pictures[camera + "_rgb"]
            found = outlines(processor, rgb, WORDS)
            things = one_word_each(found)
            cans = [t for t in things if t["word"] == WANTED]
            print("look %s, %-9s: %2d outlines over %d words -> %d things: %s" % (
                look.upper(), camera, len(found), len(WORDS), len(things),
                ", ".join("%s %.2f%s" % (t["word"], t["score"], " (also " + ", ".join(t["also"]) + ")" if t["also"] else "")
                          for t in things)))
            kept[camera + "_scores"] = np.array([t["score"] for t in cans])
            kept[camera + "_masks"] = np.array([t["mask"] for t in cans]).reshape(len(cans), *rgb.shape[:2])
            sheet.append(draw(rgb, things, "look %s, %s" % (look.upper(), camera)))
        np.savez_compressed(os.path.join(DATA, "outlines_%s.npz" % look), **kept)
        both = Image.new("RGB", (512 * len(sheet), 512))
        for i, im in enumerate(sheet):
            both.paste(im, (512 * i, 0))
        both.save(os.path.join(DATA, "01b_look_%s.jpg" % look), quality=88)
    print("saved outlines_a.npz, outlines_b.npz (the cans only), 01b_look_a.jpg, 01b_look_b.jpg in", os.path.normpath(DATA))


if __name__ == "__main__":
    main()
