"""Draw a human-outcomes comparison from aggregate quality.csv using Pillow."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size, bold):
    options = [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
        "arialbd.ttf" if bold else "arial.ttf",
    ]
    for name in options:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("Install Arial or DejaVu Sans to render this chart")


def draw(folder):
    with (folder / "quality.csv").open(newline="") as stream:
        scores = {r["policy"]: r for r in csv.DictReader(stream) if r["group"] == "all"}
    arms = [("first", "First sentence"), ("quality", "Quality-aware revision"),
            ("ranked", "Confidence ranking")]
    n = int(scores["first"]["n"])
    count = int(scores["first"]["released"])
    if any((int(scores[k]["released"]), int(scores[k]["n"])) != (count, n) for k, _ in arms):
        raise ValueError("The figure requires matched coverage")
    ink, mute, teal, blue, rust = "#102d42", "#465f70", "#006f62", "#335aa5", "#ae4127"
    image = Image.new("RGB", (1740, 930), "white")
    canvas = ImageDraw.Draw(image)

    def text(x, y, label, size=30, color=ink, bold=False, width=1600):
        face = font(size, bold)
        if canvas.textlength(label, font=face) > width:
            raise ValueError(f"Label too wide for the figure: {label}")
        canvas.text((x, y), label, font=face, fill=color, anchor="lm")

    text(68, 64, "HUMAN EVALUATION    /    MATCHED COVERAGE", 23, teal, True)
    text(65, 138, "Which answers passed human review?", 61, ink, True)
    text(68, 209, f"Each method returned {count} answers for {n} inputs. The bars count answers on the same scale.", 32, mute)
    panels = [
        (500, "Passed all checks", "Primary outcome", "joint", teal),
        (905, "Also explained", "Subset of passes", "joint_useful", blue),
        (1310, "Unsupported", "Lower is better", "unsupported", rust),
    ]
    for x, title, note, field, color in panels:
        text(x, 324, title, 35, color, True, 360)
        text(x, 370, note, 27, mute, width=365)
    for j, (key, label) in enumerate(arms):
        y = 464 + 98*j
        text(68, y, label, 33, ink, True, 413)
        for x, _, _, field, color in panels:
            value = int(scores[key][field])
            canvas.rectangle((x, y-15, x+267, y+15), fill="#e6ecef")
            if value:
                canvas.rectangle((x, y-15, x+round(267*value/count), y+15), fill=color)
            text(x+286, y, str(value), 35, color, True, 78)
    canvas.line((68, 745, 1672, 745), fill="#c3d0d6", width=2)
    text(68, 800, "Passing answers were supported by the evidence, complete and coherent. The second column also", 29, mute)
    text(68, 846, "requires useful detail. An answer can be supported and still fail completeness or coherence.", 29, mute)
    with (folder / "comparison.png").open("xb") as stream:
        image.save(stream, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
