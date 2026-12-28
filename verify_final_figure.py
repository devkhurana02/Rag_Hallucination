"""Plot the adjudicated comparison and paired fallback results from aggregate CSVs."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw
from quality_final_figure import font


def read(path):
    with path.open(newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["group"] == "all"]


def draw(directory):
    scores = {r["policy"]: r for r in read(directory / "outcomes.csv")}
    fallback = {r["metric"]: r for r in read(directory / "transitions.csv")
                if r["action"] == "fallback"}
    methods = [("first", "First sentence"), ("verified", "Claim verification"),
               ("quality", "Quality-aware revision"), ("ranked", "Confidence ranking")]
    denominators = {(int(scores[k]["inputs"]), int(scores[k]["returned"])) for k, _ in methods}
    if len(denominators) != 1:
        raise ValueError("Different coverage across methods")
    n, returned = next(iter(denominators))
    image = Image.new("RGB", (1780, 1220), "white")
    canvas = ImageDraw.Draw(image)
    ink, grey, teal, blue, red = "#112d41", "#455f70", "#006d60", "#3054a4", "#a13b20"

    def label(x, y, text, size=30, color=ink, bold=False, width=1640):
        face = font(size,bold)
        if canvas.textlength(text,font=face)>width:
            raise ValueError(text)
        canvas.text((x,y),text,font=face,fill=color,anchor="lm")

    label(66,58,"HUMAN EVALUATION     /     MATCHED COVERAGE",23,teal,True)
    label(64,126,"Which answers passed human review?",56,ink,True)
    label(66,194,f"Each method returned {returned} answers for {n} inputs. A pass requires support, completeness and coherence.",30,grey)
    panels = [(538, "Passes", "All three criteria", "joint", teal),
              (933, "Also useful", "Passes with useful detail", "joint_useful", blue),
              (1330, "Unsupported", "Lower is better", "unsupported", red)]
    for x, title, note, _, color in panels:
        label(x,292,title,36,color,True,358)
        label(x,339,note,26,grey,width=372)
    for j,(method, name) in enumerate(methods):
        y=424+92*j
        if method=="verified":
            canvas.rounded_rectangle((44,y-40,1736,y+40),radius=12,fill="#eef7f5")
        label(66,y,name,34,ink,True,452)
        for x,_,_,field,color in panels:
            value=int(scores[method][field])
            canvas.rectangle((x,y-14,x+270,y+14),fill="#e5ecf0")
            if value:
                canvas.rectangle((x,y-14,x+round(270*value/returned),y+14),fill=color)
            label(x+290,y,str(value),34,color,True,76)
    canvas.line((66,789,1712,789),fill="#cbd7db",width=2)
    size = int(fallback["joint"]["paired"])
    label(66,855,f"What changed when the system removed an explanation?",40,ink,True)
    label(66,916,f"On {size} paired drafts, compare the two-sentence answer with the opening sentence alone.",30,grey)
    for x,field,title in [(66,"joint","Passes"),(895,"joint_useful","Passes with useful detail")]:
        r = {k:int(v) for k,v in fallback[field].items() if k not in ("group","action","metric")}
        before = r["both"]+r["extension_only"]
        after = r["both"]+r["opening_only"]
        label(x,1002,title,30,teal if field=="joint" else blue,True,width=750)
        label(x,1066,f"{before} before   /   {after} after",45,ink,True,width=750)
        label(x,1138,f'{r["opening_only"]} gained, {r["extension_only"]} lost, {r["both"]+r["neither"]} unchanged',29,grey,width=750)
    with (directory/"comparison.png").open("xb") as stream:
        image.save(stream,format="PNG")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    draw(parser.parse_args().directory)
