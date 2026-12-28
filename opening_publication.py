"""Render the adjudicated results and standalone vector figures from aggregate tables."""
import csv
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

D=Path("reports/opening/human-cab54f6d9254/final")
R=Path("reports")
W,H=612,792
X=43
WIDTH=W-2*X
INK="#142F42"
BODY="#293F50"
MUTED="#466073"
LINE="#CEDCE1"
TEAL="#006C68"
LIGHT="#A6D8D2"
PALE="#EBF6F4"
GREY="#C7D1DA"
RUST="#B24424"
WHITE="#FFFFFF"
BG="#F3F7FA"
FONTS=Path("/System/Library/Fonts/Supplemental")
for code,name in [("Regular","Arial"),("Heavy","Arial Bold"),("Title","Georgia Bold")]:
    pdfmetrics.registerFont(TTFont(code,str(FONTS/(name+".ttf"))))

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def load(path):
    return json.loads(path.read_text())

arms=["adaptive","verified","quality","first","ranked"]
names=["Adaptive opening verification","Extra-sentence verification","Quality-aware revision",
       "First-sentence extraction","Confidence ranking"]
short=["Adaptive","Extra sentence","Quality-aware","First sentence","Ranking"]
results={(r["group"],r["policy"]):r for r in rows(D/"outcomes.csv")}
pairs={(r["reference"],r["metric"]):r for r in rows(D/"paired.csv")
       if r["group"]=="all" and r["policy"]=="adaptive"}
def new(path,w=W,h=H,title="Opening verification and selective abstention"):
    global c, height
    height=h
    c=Canvas(str(path),pagesize=(w,h),pageCompression=1,invariant=1)
    c.setTitle(title)
    c.setAuthor("Rag_Hall research project")
def text(x,y,t,size=10,color=INK,face="Regular",align="left",maxw=None):
    t=str(t)
    if maxw and pdfmetrics.stringWidth(t,face,size)>maxw:
        raise ValueError(("Text width",t,maxw,pdfmetrics.stringWidth(t,face,size)))
    c.setFont(face,size)
    c.setFillColor(HexColor(color))
    {"left":c.drawString,"right":c.drawRightString,"middle":c.drawCentredString}[align](x,height-y,t)
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,height-y-h,w,h,stroke=0,fill=1)
def line(x,y,xx,yy,color=LINE,stroke=.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(stroke)
    c.line(x,height-y,xx,height-yy)
def para(y,t,end,x=X,w=WIDTH,size=10.6,leading=14.8):
    lines=simpleSplit(t,"Regular",size,w)
    if y+(len(lines)-1)*leading>end:
        raise ValueError(("Too tall",t[:35],len(lines),y+(len(lines)-1)*leading,end))
    for i,s in enumerate(lines):
        text(x,y+i*leading,s,size,BODY)
def heading(y,t):
    text(X,y,t,13,INK,"Heavy")
def page(n,section,title):
    box(0,0,W,5,TEAL)
    text(X,37,"RAG HALL    /    HUMAN EVALUATION",8.7,TEAL,"Heavy")
    text(W-X,37,section.upper(),8.7,MUTED,"Heavy","right")
    line(X,49,W-X,49)
    text(X,86,title,22.3,INK,"Title",maxw=WIDTH)
    line(X,750,W-X,750)
    text(X,769,"OPENING VERIFICATION     /     ADJUDICATED RESULTS",8,MUTED,"Heavy")
    text(W-X,769,f"{n}   /   5",8.5,TEAL,"Heavy","right")
def table(y,headers,data,widths,rh=23,focus=(),size=9.5):
    assert sum(widths)==WIDTH
    for i,row in enumerate([headers,*data]):
        top=y+i*rh
        fill=INK if i==0 else PALE if i in focus else BG if i%2==0 else WHITE
        box(X,top,WIDTH,rh,fill)
        x=X
        for j,(s,w) in enumerate(zip(row,widths,strict=True)):
            text(x+7 if j==0 else x+w-7,top+rh/2+3.1,s,
                 min(9,size) if not i else size,WHITE if not i else TEAL if i in focus else BODY,
                 "Heavy" if not i or i in focus else "Regular","left" if not j else "right",w-11)
            x+=w
    line(X,y+(len(data)+1)*rh,W-X,y+(len(data)+1)*rh)
def callout(y,h,title,t):
    box(X,y,WIDTH,h,PALE)
    box(X,y,3,h,TEAL)
    text(X+14,y+20,title,10.4,TEAL,"Heavy")
    para(y+38,t,y+h-9,X+14,WIDTH-27,10.1,13.9)
def pct(n): return f"{float(n):.1%}"
def pp(n): return f"{float(n)*100:+.1f}".replace("-","−")
def legend(x,y,items):
    for t,col,delta in items:
        box(x,y-7,9,8,col)
        text(x+14,y,t,8.5,BODY)
        x+=delta

def bars(x,y):
    # Counts are mutually exclusive. The explanation segment is included in passes.
    legend(x,y+12,[("Pass with useful detail",TEAL,119),("Other pass",LIGHT,78),
                   ("Supported, fails another check",GREY,153),("Unsupported",RUST,0)])
    for j,(m,name) in enumerate(zip(arms,names)):
        a=results["all",m]
        start=y+28+j*28
        n,p,b,e=[int(a[k]) for k in ["returned","joint","unsupported","joint_useful"]]
        text(x,start+12,name,9.2,INK,"Heavy" if not j else "Regular",maxw=142)
        dx=x+148
        for v,col in zip([e,p-e,n-p-b,b],[TEAL,LIGHT,GREY,RUST]):
            if v:
                span=v*378/n
                box(dx,start,span,17,col)
                text(dx+span/2,start+11.9,v,8.7,WHITE if col in (RUST,TEAL) else INK,"Heavy","middle")
                dx+=span
    text(x,y+179,"Each row represents 37 returns. Both green segments count toward the primary outcome.",9,MUTED)

def forest(x,y):
    text(x,y+11,"Comparator",9,INK,"Heavy")
    text(x+273,y+11,"Difference in percentage points",9,INK,"Heavy","middle")
    text(x+WIDTH,y+11,"Estimate and 95% CI",9,INK,"Heavy","right")
    def mapx(v): return x+147+(v+8)*12.2
    for tick in (-8,-4,0,4,8,12):
        loc=mapx(tick)
        line(loc,y+23,loc,y+130,INK if tick==0 else LINE, .85 if tick==0 else .5)
        text(loc,y+145,str(tick).replace("-","−"),8.6,MUTED,"Regular","middle")
    for i,m in enumerate(arms[1:]):
        p=pairs[m,"joint_per_input"]
        t=y+36+i*27
        text(x,t+3,names[i+1],9.1,INK,"Heavy" if i==0 else "Regular",maxw=141)
        lo,v,hi=[mapx(float(p[k])*100) for k in ("lo","estimate","hi")]
        color=TEAL if i==0 else MUTED
        line(lo,t,hi,t,color,1.45)
        for s in [lo,hi]: line(s,t-3.5,s,t+3.5,color,1)
        box(v-3,t-3,6,6,color)
        text(x+WIDTH,t+3,f"{pp(p['estimate'])}   [{pp(p['lo'])}, {pp(p['hi'])}]",9.6,color,
             "Heavy" if i==0 else "Regular","right",maxw=126)
    text(x,y+164,"Adaptive minus comparator. Positive values favor adaptive verification. The first row is primary.",9,MUTED)

def page_one():
    page(1,"01    Matched coverage","One more pass, fewer explanations")
    para(112,"Adaptive verification produced 31 passing answers. The previous verifier produced 30. "
         "The difference was too small to establish a reliable gain. All 31 adaptive passes were rated as bare answers.",148)
    heading(172,"What reviewers found in 37 returns per strategy")
    bars(X,186)
    heading(398,"Five strategies under the same release quota")
    data=[]
    for name,m in zip(short,arms):
        a=results["all",m]
        data.append([name,a["joint"],pct(a["joint_per_input"]),a["joint_useful"],
                     a["unsupported"],pct(a["unsupported_share"])])
    table(413,["Method","Passes","Per input","With detail","Unsupported","Error share"],
          data,[132,62,74,84,94,80],23,(1,))
    para(574,"A pass requires a supported, complete and coherent answer. “With detail” counts passes that also "
         "gave a useful explanation. Passes per input use all 200 drafts. Error share uses only the 37 answers "
         "returned by each strategy. A single unsupported claim fails the entire answer.",626)
    callout(646,83,"How the comparison was matched",
        "Each policy returned 13 Qwen3 and 24 Mistral answers from 100 questions asked of both models. "
        "This fixes coverage at 18.5%. The policies can select different drafts and return different text.")
    c.showPage()

def page_two():
    page(2,"02    Paired comparisons","No clear gain on the primary outcome")
    para(111,"The primary endpoint was the number of passing answers per 200 inputs. Adaptive verification "
         "increased this rate from 15.0% to 15.5% relative to extra-sentence verification.",147)
    heading(165,"Paired differences in pass rate per input")
    forest(X,181)
    heading(377,"The policies selected different drafts")
    table(392,["Paired selection","Inputs","Adaptive passes","Previous passes"],
          [["Same answer",10,9,9],["Both returned different text",6,5,5],
           ["Only adaptive returned an answer",21,17,0],["Only the previous verifier returned one",21,0,16],
           ["Both abstained",142,0,0]],[226,60,119,121],22)
    para(548,"On the 16 inputs answered by both policies, each produced 14 passes. The entire one-pass difference "
         "came from which other inputs each policy answered. Adaptive verification produced passing answers "
         "for 24 distinct questions, compared with 25 for the previous verifier.",605)
    callout(621,108,"Two secondary outcomes point in different directions",
         "Adaptive verification reduced the unsupported share by 2.7 percentage points compared with the previous "
         "verifier. The 95% interval ran from −18.4 to +12.6 points. Passing explanations fell from eight to zero, "
         "a change of −4.0 points per input (95% interval −6.5 to −1.5). These comparisons are exploratory.")
    c.showPage()

def page_three():
    page(3,"03    Coverage and abstention","What the opening check filtered out")
    para(111,"Without a shared quota, the previous verifier returned 152 answers. The opening check rejected 103. "
         "The confidence rule removed another 12, leaving just 37 returns.",150)
    heading(166,"Each policy at its original coverage")
    names2=["Adaptive verification","Extra-sentence verification","Quality-aware revision",
            "First-sentence extraction","Confidence ranking"]
    data=[]
    for name,m in zip(names2,arms):
        a=results["all",m+"_natural"]
        data.append([name,a["returned"],pct(a["coverage"]),a["joint"],a["joint_useful"],
                     f"{a['unsupported']} ({pct(a['unsupported_share'])})"])
    table(181,["Policy","Returns","Coverage","Passes","With detail","Unsupported"],
          data,[174,54,69,52,76,101],22,(1,),9.2)
    para(335,"Ranking uses the quality-aware return count. The other methods use their own rules. Relative to the "
         "previous verifier, adaptive verification produced 29 fewer unsupported answers and 77 fewer passes. "
         "Of the 29 fewer errors, 28 came from abstaining and one from shortening an answer.",390)
    heading(414,"Human review of the 103 rejections")
    table(428,["Opening check that failed","Rejected","Supported openings","Prior passes"],
          [["Local HHEM only",34,23,22],["Local HHEM plus other checks",59,47,39],
           ["Other checks only",10,9,8],["Total",103,79,69]],[211,75,144,96],22,(4,))
    para(562,"Reviewers judged 79 rejected opening sentences supported. They also found that 69 of the 103 corresponding "
         "answers from the previous verifier passed all three criteria. The two columns refer to different texts "
         "whenever the earlier answer included extra sentences.",610)
    callout(632,97,"A local evidence check can reject supported content",
         "HHEM checked each claim against a one- or two-sentence passage selected by word overlap. "
         "It was the only failed check in 34 cases. Of those, 23 openings were supported. This exploratory result "
         "motivates checking whether the selected passage omitted relevant context.")
    c.showPage()

def page_four():
    page(4,"04    Sensitivity and subgroups","A fixed cutoff was competitive")
    para(111,"The same sentence and claim checks were followed by either a uniform confidence threshold or "
         "an adaptive threshold that increased from 72% to 84% with weaker support signals.",149)
    heading(164,"Holding claim verification fixed")
    data=[]
    for name,m in [("No confidence cutoff","claims_only"),("Fixed at 72%","fixed"),
                   ("Adaptive 72% or 84%","adaptive"),("Fixed at 84%","strict")]:
        a=results["all",m]
        data.append([name,a["returned"],a["joint"],a["joint_useful"],a["unsupported"],pct(a["unsupported_share"])])
    table(177,["Rule","Returned","Passes","With detail","Unsupported","Error share"],data,
          [146,68,60,80,92,80],22,(3,))
    para(309,"Fixed 72% returned the same 37 texts plus four more. Three extra answers passed and all four were "
         "supported. Fixed 84% returned 32 answers. The five additional adaptive returns included three passes "
         "and two errors. These small differences provide limited evidence for a deployment decision.",365)
    heading(389,"Matched passes by generator")
    table(404,["Strategy","Qwen3 passes / 13","Mistral passes / 24","Both / 37"],
          [[name,results["qwen",m]["joint"],results["mistral",m]["joint"],results["all",m]["joint"]]
           for name,m in zip(names,arms)],[198,122,129,77],21,(1,))
    para(553,"Adaptive verification returned 13 Qwen3 answers and 24 Mistral answers. One and four, respectively, "
         "were unsupported. It produced 18 passes among 19 how-or-why returns and 13 among 18 what returns. "
         "Matching was by generator, so coverage within each question family can differ across strategies.",612)
    callout(633,96,"Detailed answers remained difficult",
        "The prompt requested 70–100 words. Adaptive verification returned 35 openings alone, with a median of "
        "16 words across all 37 answers. Both longer returns were unsupported. The only adaptive answer rated "
        "as giving useful detail was one of those two.")
    c.showPage()

def page_five():
    page(5,"05    Methods and limits","Evidence behind the comparison")
    heading(120,"Sample and evaluation")
    para(142,"The study used 100 previously unused SQuAD v1.1 training articles, one question per article. "
         "Qwen3-1.7B and Mistral-7B-Instruct-v0.3 received identical evidence and detailed instructions. "
         "The sample included 51 how-or-why and 49 what questions. The earlier study used different questions, "
         "so all strategy comparisons here use the same fresh cohort.",208)
    para(221,"Before review, the study fixed the selection rules, fallbacks, calibration model and thresholds. "
         "Qwen3 split sentences into claims. HHEM and LettuceDetect checked support. The frozen confidence "
         "estimate uses generator, length and detector score. Human judgments evaluate the final returned text.",282)
    heading(302,"Two independent reviews and adjudication")
    table(316,["Dimension","Agreed / 453","Agreement","Cohen’s κ","Disputed"],
          [[r["dimension"],r["matches"],pct(r["agreement"]),f"{float(r['cohen_kappa']):.3f}",r["to_resolve"]]
           for r in rows(D.parent/"agreement_intervals.csv")],[164,98,98,87,79],21)
    para(443,"Reviewers saw 453 unique question, passage and response combinations, including withheld openings. "
         "Their 1,677 agreements remained unchanged. Adjudication resolved 135 ratings across 128 answers. "
         "The adaptive and previous verifiers had 31 versus 33 passes under reviewer A and 30 versus 29 under "
         "reviewer B. Neither reviewer found a passing adaptive explanation.",512)
    heading(535,"Uncertainty and interpretation")
    para(557,"The 95% percentile intervals use 5,000 paired bootstrap draws by article, with both generators sampled "
         "together and frozen decisions held fixed. Secondary comparisons have no multiplicity correction. "
         "The observed zero for useful adaptive passes does not establish a population rate of zero.",611)
    para(628,"The study tests grounding against supplied evidence. Actual retrieval errors, general factual accuracy "
         "and performance on a new deployment remain open questions. A 13.5% observed unsupported share "
         "has a wide 95% interval of 3.1% to 26.3%. It cannot certify a 15% safety target.",685)
    text(X,721,"Source   •   Rag_Hall opening study   /   Agreement, frozen decisions and adjudicated outcomes",8.7,MUTED)
    c.showPage()

def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    # The narrative is specific to this frozen, adjudicated cohort.
    assert [int(results["all",m]["joint"]) for m in arms]==[31,30,30,30,22]
    assert [int(results["all",m]["joint_useful"]) for m in arms]==[0,8,11,6,6]
    assert [int(results["all",m]["unsupported"]) for m in arms]==[5,6,6,5,14]
    new(dest/"opening-evaluation.pdf")
    for f in (page_one,page_two,page_three,page_four,page_five):
        f()
    c.save()
    for filename,title,draw,h in [
        ("matched-outcomes","Human ratings at matched coverage",bars,215),
        ("paired-effects","Difference in supported, complete and coherent answers per input",forest,199)]:
        new(dest/(filename+".pdf"),WIDTH+24,h,title)
        text(12,17,title,11.3,INK,"Heavy")
        draw(12,26)
        c.showPage()
        c.save()


if __name__=="__main__":
    main(Path(sys.argv[1]))
