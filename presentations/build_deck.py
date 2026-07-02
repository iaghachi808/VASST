#!/usr/bin/env python3
"""Build CHAMPS DWP-incident highlight deck (16:9) from the source table."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.oxml.ns import qn
import copy

# --------------------------------------------- brand palette (sampled from CHAMPS assets)
NAVY   = RGBColor(0x01, 0x32, 0x98)   # CHAMPS royal-blue (header/footer band)
NAVY_D = RGBColor(0x02, 0x1E, 0x5E)   # deeper navy for dark backgrounds
BLUE   = RGBColor(0x01, 0x32, 0x98)   # primary
BLUE_M = RGBColor(0x4B, 0x74, 0xC4)   # lighter blue
BLUE_L = RGBColor(0xE7, 0xED, 0xF9)
ORANGE = RGBColor(0xE5, 0x8A, 0x2E)   # brand orange accent
PEACH  = RGBColor(0xF6, 0xBE, 0x83)   # CHAMPS peach band
GOLD   = RGBColor(0xC9, 0x9A, 0x3B)   # emblem gold
INK    = RGBColor(0x1B, 0x24, 0x30)
GRAY   = RGBColor(0x5B, 0x66, 0x75)
LGRAY  = RGBColor(0xF3, 0xF5, 0xF9)
LINE   = RGBColor(0xD8, 0xDE, 0xE8)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)

LOGO = "/home/user/VASST/presentations/assets/champs_logo.png"

FONT = "Calibri"
FONT_H = "Calibri"

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]

# ----------------------------------------------------------------------------- helpers
def slide():
    return prs.slides.add_slide(BLANK)

def rect(s, x, y, w, h, fill=None, line=None, line_w=None, shape=MSO_SHAPE.RECTANGLE,
         shadow=False):
    sp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(line_w or 1)
    sp.shadow.inherit = False
    if shadow:
        el = sp._element.spPr
        # subtle outer shadow
        from pptx.oxml.ns import nsmap
    return sp

def txt(s, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        space_after=2, line_spacing=1.0, wrap=True):
    """runs: list of paragraphs; each paragraph is list of (text,size,color,bold,italic,font)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.space_before = Pt(0)
        p.line_spacing = line_spacing
        for (t, sz, col, bold, ital, fnt) in para:
            r = p.add_run(); r.text = t
            r.font.size = Pt(sz); r.font.color.rgb = col
            r.font.bold = bold; r.font.italic = ital
            r.font.name = fnt
    return tb

def R(t, sz, col, bold=False, ital=False, fnt=FONT):
    return (t, sz, col, bold, ital, fnt)

def logo(s, right=12.98, y=0.16, h=0.72, dark=False):
    """CHAMPS emblem + wordmark lock-up, anchored to a right edge."""
    w_emb = h * 1.086                       # emblem aspect ratio
    x_pic = right - w_emb
    pic = s.shapes.add_picture(LOGO, Inches(x_pic), Inches(y), height=Inches(h))
    tw = 1.5
    tb = s.shapes.add_textbox(Inches(x_pic - 0.12 - tw), Inches(y+0.09), Inches(tw), Inches(0.6))
    tf = tb.text_frame; tf.word_wrap = False
    tf.margin_left=0; tf.margin_right=0; tf.margin_top=0; tf.margin_bottom=0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = "CHAMPS"; r.font.size = Pt(17); r.font.bold = True
    r.font.name = FONT_H; r.font.color.rgb = (WHITE if dark else NAVY)
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.RIGHT; p2.space_before = Pt(0)
    r = p2.add_run(); r.text = "CONSULTS"
    r.font.size = Pt(8.5); r.font.bold = True; r.font.name = FONT_H
    r.font.color.rgb = (PEACH if dark else GOLD)
    return pic

def header(s, kicker, title, page=None):
    rect(s, 0, 0, 13.333, 1.28, fill=WHITE)
    rect(s, 0, 0, 0.16, 1.28, fill=ORANGE)          # accent bar
    txt(s, 0.55, 0.20, 9.5, 0.3, [[R(kicker, 12, ORANGE, True)]])
    txt(s, 0.55, 0.48, 9.85, 0.7, [[R(title, 24, NAVY, True, fnt=FONT_H)]])
    rect(s, 0.55, 1.16, 12.23, 0.02, fill=LINE)
    logo(s)
    if page is not None:
        txt(s, 12.4, 7.02, 0.75, 0.3, [[R(str(page), 10, GRAY, False)]], align=PP_ALIGN.RIGHT)
    txt(s, 0.55, 7.02, 8, 0.3,
        [[R("CHAMPS Consults  ·  DWP Incidents Yet to be Resolved with the Police",
            9, GRAY)]])

def set_series_fill(chart, idx, color):
    chart.series[idx].format.fill.solid()
    chart.series[idx].format.fill.fore_color.rgb = color

def style_chart_text(chart, size=11):
    chart.font.size = Pt(size)
    chart.font.name = FONT
    chart.font.color.rgb = INK

def kpi(s, x, y, w, h, big, label, accent):
    rect(s, x, y, w, h, fill=WHITE, line=LINE, line_w=1)
    rect(s, x, y, w, 0.11, fill=accent)
    txt(s, x+0.18, y+0.30, w-0.36, 0.8, [[R(big, 34, NAVY, True, fnt=FONT_H)]],
        align=PP_ALIGN.LEFT)
    txt(s, x+0.18, y+h-0.72, w-0.36, 0.62, [[R(label, 11.5, GRAY, False)]],
        align=PP_ALIGN.LEFT, line_spacing=0.95)

# ============================================================================= SLIDE 1  TITLE
s = slide()
rect(s, 0, 0, 13.333, 7.5, fill=NAVY_D)
# decorative bands
rect(s, 0, 5.9, 13.333, 0.13, fill=PEACH)
rect(s, 0, 6.03, 13.333, 0.08, fill=GOLD)
rect(s, 0, 6.11, 13.333, 0.05, fill=BLUE_M)
# emblem + wordmark lock-up
s.shapes.add_picture(LOGO, Inches(0.85), Inches(0.7), height=Inches(1.55))
tb = s.shapes.add_textbox(Inches(2.65), Inches(0.98), Inches(9), Inches(1.2))
tf = tb.text_frame; tf.word_wrap=False; p=tf.paragraphs[0]
r=p.add_run(); r.text="CHAMPS"; r.font.size=Pt(46); r.font.bold=True; r.font.name=FONT_H; r.font.color.rgb=WHITE
p2=tf.add_paragraph(); r=p2.add_run(); r.text="C O N S U L T S"
r.font.size=Pt(16); r.font.bold=True; r.font.name=FONT_H; r.font.color.rgb=PEACH
p3=tf.add_paragraph(); r=p3.add_run(); r.text="Solutions Sans Frontier"
r.font.size=Pt(11); r.font.italic=True; r.font.name=FONT_H; r.font.color.rgb=GOLD
rect(s, 0.95, 2.75, 1.4, 0.09, fill=ORANGE)
txt(s, 0.9, 3.0, 11.6, 0.4, [[R("SECURITY & LOSS-PREVENTION REVIEW", 14, GOLD, True)]])
txt(s, 0.9, 3.55, 12.0, 1.7,
    [[R("Highlight on DWP Incidents", 41, WHITE, True, fnt=FONT_H)],
     [R("Yet to be Resolved with the Police", 41, WHITE, True, fnt=FONT_H)]],
    line_spacing=1.03)
txt(s, 0.9, 6.35, 11.7, 0.9,
    [[R("Status review & analysis of 12 outstanding cases across FMN and Nigerian Breweries contracts",
        15, RGBColor(0xC9,0xD6,0xE8), False)]])
txt(s, 0.9, 6.9, 11.7, 0.4,
    [[R("Prepared by Champs Consults", 12, WHITE, True),
      R("     |     ", 12, GRAY),
      R("July 2026", 12, RGBColor(0xC9,0xD6,0xE8))]])

# ============================================================================= SLIDE 2  EXEC SUMMARY
s = slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s, "AT A GLANCE", "Executive Summary", 2)
kd = [("12","Suspects across all\noutstanding cases", ORANGE),
      ("9","Distinct incidents\ninvolved", BLUE),
      ("3","Client contracts\naffected (FMN, NB)", GOLD),
      ("5","States where\nincidents occurred", BLUE_M)]
x0=0.55; w=3.0; gap=0.09
for i,(b,l,c) in enumerate(kd):
    kpi(s, x0+i*(w+gap), 1.55, w, 1.45, b, l, c)
# financial row
kpi(s, 0.55, 3.18, 3.0, 1.45, "N2.87m", "Committed / at-risk value\nlogged across cases", ORANGE)
kpi(s, 3.64, 3.18, 3.0, 1.45, "N4.0m", "Already recovered on the\nUshafa (NB Ama) case", BLUE)
# narrative panel
px=6.73; pw=6.05
rect(s, px, 3.18, pw, 1.45, fill=NAVY)
txt(s, px+0.25, 3.34, pw-0.5, 1.2,
    [[R("Only a minority of these cases stalled on factors within Champs' control. ",13,WHITE,True),
      R("The majority are held up by delayed internal approvals, incidents never reported to us, "
        "false suspect details, or police / third-party prerequisites.",13,RGBColor(0xD7,0xE2,0xF2))]],
    line_spacing=1.05, anchor=MSO_ANCHOR.MIDDLE)
# bottom takeaway strip
rect(s, 0.55, 4.85, 12.23, 1.95, fill=WHITE, line=LINE, line_w=1)
rect(s, 0.55, 4.85, 0.13, 1.95, fill=GOLD)
txt(s, 0.85, 5.02, 11.9, 0.4, [[R("Why cases remain open — headline breakdown", 15, NAVY, True, fnt=FONT_H)]])
bl = [("4 cases","never reported to Champs — we cannot act on incidents we are not told about", ORANGE),
      ("2 cases","awaiting an internal funding / operation approval that came through only in mid-June", GOLD),
      ("4 cases","held up by the police / DP World prerequisites (SCIB Panti petition, suspect on bail)", BLUE),
      ("2 cases","stalled by false addresses & guarantors supplied by the suspects", BLUE_M)]
yy=5.5
for tag,desc,c in bl:
    rect(s, 0.9, yy+0.03, 0.16, 0.16, fill=c, shape=MSO_SHAPE.OVAL)
    txt(s, 1.2, yy-0.06, 11.4, 0.34,
        [[R(tag+"  ", 12.5, NAVY, True), R("— "+desc, 12.5, GRAY)]])
    yy+=0.33

# ============================================================================= SLIDE 3  CASE TABLE
s = slide(); rect(s,0,0,13.333,7.5,fill=WHITE)
header(s, "THE DATA", "Case Status Overview — 12 Outstanding Suspects", 3)
rows = [
 ("1","Sunday Oyelade","Product theft","FMN","Kano","Awaiting DP World petition (SCIB Panti)","N150,000"),
 ("2","Gbemisola Afolabi","Product theft","FMN","Nyanya, Abuja","Awaiting DP World petition (SCIB Panti)","—"),
 ("3","David Tersa Mathew (DO)","Staged accident & theft","NB Ama","Ushafa, Abuja","Arrested; N4.0m recovered, on bail — ongoing","N1,000,000"),
 ("4","Sunday Akosu (TM)","Staged accident & theft","NB Ama","Ushafa, Abuja","Arrested; N4.0m recovered, on bail — ongoing","—"),
 ("5","Jude Imaye (DO)","Product & tyres theft","NB Aba","Agbor–Benin road","Approval delayed; police committed mid-June","N1,350,000"),
 ("6","Solomon Edet (TM)","Product & tyres theft","NB Aba","Agbor–Benin road","Approval delayed; police committed mid-June","—"),
 ("7","Eze Anthony Uzochukwu (DO)","Product theft","NB Ama","Not stated","Manhunt request never made to Champs","—"),
 ("8","Owobu Godspower (TM)","Product theft","NB Ama","Not stated","Manhunt request never made to Champs","—"),
 ("9","Moses Azege","Product theft","NB Aba","Not stated","Manhunt request never made to Champs","—"),
 ("10","Etoti Joel Kanu","Product theft","NB Aba","Aba yard","Stalled — false address & guarantors; cost > loss","N200,000"),
 ("11","Daniel Ogbonna","Product theft","NB Ama","Not stated","Manhunt request never made to Champs","—"),
 ("12","Rilwan Abdulkarim","Product theft","NB Ama","Otukpo, Benue","Stalled — false address in Ibadan","N170,000"),
]
heads = ["#","Name","Offence","Contract","Location","Reason still open","Committed"]
colx = [0.55, 0.95, 3.15, 5.05, 6.15, 8.05, 11.85]
colw = [0.40, 2.20, 1.90, 1.10, 1.90, 3.80, 0.93]
top=1.5; hh=0.40; rh=0.415
# header row
rect(s, 0.55, top, 12.23, hh, fill=NAVY)
for i,h in enumerate(heads):
    al = PP_ALIGN.LEFT if i in (1,2,4,5) else PP_ALIGN.CENTER
    txt(s, colx[i], top+0.07, colw[i], 0.3, [[R(h, 10.5, WHITE, True)]], align=al)
y=top+hh
for ri,row in enumerate(rows):
    fill = WHITE if ri%2 else LGRAY
    rect(s, 0.55, y, 12.23, rh, fill=fill)
    for i,val in enumerate(row):
        al = PP_ALIGN.LEFT if i in (1,2,4,5) else PP_ALIGN.CENTER
        col = INK
        bold = i in (0,)
        sz = 9.3
        txt(s, colx[i], y+0.055, colw[i], rh, [[R(val, sz, col, bold)]],
            align=al, anchor=MSO_ANCHOR.MIDDLE, line_spacing=0.9)
    y+=rh
rect(s, 0.55, top, 12.23, y-top, fill=None, line=LINE, line_w=1)

# ============================================================================= SLIDE 4  ROOT CAUSE
s = slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s, "ROOT-CAUSE ANALYSIS", "Why the Cases Remain Unresolved", 4)
# bar chart: categories
cats = ["Not reported\nto Champs","Frustrated by police /\nDP World prerequisite",
        "Approval / funding\ndelayed","Stalled by false\nsuspect details"]
vals = [4,4,2,2]
cd = CategoryChartData(); cd.categories = cats
cd.add_series("Suspects", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.55),
                        Inches(7.1), Inches(4.55), cd)
ch = gf.chart; ch.has_legend=False; ch.has_title=False
style_chart_text(ch, 11)
plot = ch.plots[0]; plot.gap_width=60; plot.has_data_labels=True
plot.data_labels.number_format='0'; plot.data_labels.number_format_is_linked=False
plot.data_labels.font.size=Pt(14); plot.data_labels.font.bold=True; plot.data_labels.font.color.rgb=NAVY
plot.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
# per-point colours
from pptx.oxml.ns import qn as _qn
ser = ch.series[0]
ptcols=[ORANGE,BLUE,GOLD,BLUE_M]
for idx,c in enumerate(ptcols):
    pt = ser.points[idx]
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb=c
va = ch.value_axis; va.minimum_scale=0; va.maximum_scale=5; va.has_major_gridlines=True
va.major_gridlines.format.line.color.rgb=LINE
va.tick_labels.font.size=Pt(10); va.format.line.fill.background()
ca = ch.category_axis; ca.tick_labels.font.size=Pt(10.5); ca.format.line.color.rgb=LINE
# side panel: within/outside champs control
px=8.05; pw=4.73
rect(s, px, 1.55, pw, 4.55, fill=WHITE, line=LINE, line_w=1)
rect(s, px, 1.55, pw, 0.62, fill=NAVY)
txt(s, px+0.2, 1.66, pw-0.4, 0.42, [[R("Is it within Champs' control?", 14, WHITE, True, fnt=FONT_H)]],
    anchor=MSO_ANCHOR.MIDDLE)
# donut
cd2=CategoryChartData(); cd2.categories=["Outside Champs' control","Within Champs' scope"]
cd2.add_series("s",[10,2])
gf2=s.shapes.add_chart(XL_CHART_TYPE.DOUGHNUT, Inches(px+0.15), Inches(2.35),
                       Inches(2.35), Inches(2.35), cd2)
d=gf2.chart; d.has_legend=False; d.has_title=False
d.series[0].points[0].format.fill.solid(); d.series[0].points[0].format.fill.fore_color.rgb=BLUE
d.series[0].points[1].format.fill.solid(); d.series[0].points[1].format.fill.fore_color.rgb=ORANGE
d.plots[0].has_data_labels=False
txt(s, px+0.15, 3.15, 2.35, 0.8, [[R("10 / 12",26,NAVY,True,fnt=FONT_H)],
    [R("outside our control",10.5,GRAY)]], align=PP_ALIGN.CENTER, line_spacing=0.95)
txt(s, px+2.6, 2.55, 2.0, 2.2,
    [[R("■  ",13,BLUE), R("10 cases",12.5,NAVY,True)],
     [R("await approvals, reporting, police / DP World action, or hinge on false suspect data.",11,GRAY)],
     [R(" ",6,GRAY)],
     [R("■  ",13,ORANGE), R("2 cases",12.5,NAVY,True)],
     [R("stalled where manhunt economics or false leads limited what we could pursue.",11,GRAY)]],
    line_spacing=1.02)
rect(s, px+0.2, 5.15, pw-0.4, 0.8, fill=BLUE_L)
txt(s, px+0.35, 5.24, pw-0.7, 0.65,
    [[R("Take-away:  ",11.5,ORANGE,True), R("resolution largely depends on timely reporting, "
      "faster internal approvals and sustained police follow-through.",11.5,NAVY)]],
    anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)

# ---- reusable category detail slide -------------------------------------------------
def case_card(s, x, y, w, h, name, meta, note, accent):
    rect(s, x, y, w, h, fill=WHITE, line=LINE, line_w=1)
    rect(s, x, y, 0.13, h, fill=accent)
    txt(s, x+0.3, y+0.14, w-0.5, 0.34, [[R(name, 13.5, NAVY, True, fnt=FONT_H)]])
    txt(s, x+0.3, y+0.5, w-0.5, 0.3, [[R(meta, 10.5, ORANGE, True)]])
    txt(s, x+0.3, y+0.83, w-0.5, h-0.9, [[R(note, 11, GRAY)]], line_spacing=1.03)

def big_number_panel(s, x, y, w, h, num, label, accent):
    rect(s, x, y, w, h, fill=accent)
    txt(s, x+0.25, y+0.28, w-0.5, 1.0, [[R(num, 54, WHITE, True, fnt=FONT_H)]])
    txt(s, x+0.28, y+h-1.05, w-0.55, 0.95, [[R(label, 14, WHITE, True)]], line_spacing=1.0)

# ============================================================================= SLIDE 5  APPROVALS DELAYED
s=slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s,"CATEGORY 1 OF 4","Cases Where Approvals Were Delayed",5)
big_number_panel(s,0.55,1.55,3.05,4.55,"2","suspects  ·  1 incident\nNB Aba  ·  Agbor–Benin road",GOLD)
txt(s,0.55,6.35,3.05,0.9,[[R("N1,350,000 committed value on this operation",11.5,NAVY,True)]],line_spacing=1.0)
case_card(s,3.85,1.55,8.93,1.85,"Jude Imaye (DO)  &  Solomon Edet (TM)",
          "Product & tyres theft  ·  Incident 19 Apr 2026  ·  Reported 20 Apr 2026",
          "Funding approval for the recovery operation only came through around 17 June. "
          "Champs has since committed the police to commence action. The delay was in securing "
          "the internal approval — not in Champs' readiness to act.", GOLD)
rect(s,3.85,3.65,8.93,2.45,fill=WHITE,line=LINE,line_w=1)
rect(s,3.85,3.65,8.93,0.55,fill=NAVY)
txt(s,4.1,3.75,8.4,0.4,[[R("What this tells us",13.5,WHITE,True,fnt=FONT_H)]],anchor=MSO_ANCHOR.MIDDLE)
pts=[("Time-to-approval is the bottleneck.","Roughly two months elapsed between the report and funding sign-off before the field operation could begin."),
     ("Champs response was immediate on approval.","Once cleared, the police were committed to commence action without further delay."),
     ("Recommendation.","A fast-track approval window for active-theft cases would materially shorten resolution time.")]
yy=4.35
for t,d in pts:
    rect(s,4.15,yy+0.05,0.15,0.15,fill=GOLD,shape=MSO_SHAPE.OVAL)
    txt(s,4.45,yy-0.04,8.15,0.55,[[R(t+"  ",11.5,NAVY,True),R(d,11.5,GRAY)]],line_spacing=1.0)
    yy+=0.57

# ============================================================================= SLIDE 6  NOT REPORTED
s=slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s,"CATEGORY 2 OF 4","Cases Not Reported to Champs",6)
big_number_panel(s,0.55,1.55,3.05,4.55,"4","suspects — the single\nlargest group of open cases",ORANGE)
txt(s,0.55,6.35,3.05,0.9,[[R("33% of all outstanding cases were never escalated to Champs",11.5,NAVY,True)]],line_spacing=1.0)
cases=[("Eze Anthony Uzochukwu (DO)","NB Ama · Product theft · 22 Nov 2025"),
       ("Owobu Godspower (TM)","NB Ama · Product theft · 22 Nov 2025"),
       ("Moses Azege","NB Aba · Product theft · 26 Aug 2025"),
       ("Daniel Ogbonna","NB Ama · Product theft · 04 Oct 2025")]
gx=3.85; gw=4.35; gh=1.28; gap=0.23
for i,(n,m) in enumerate(cases):
    cx=gx+(i%2)*(gw+gap); cy=1.55+(i//2)*(gh+gap)
    rect(s,cx,cy,gw,gh,fill=WHITE,line=LINE,line_w=1)
    rect(s,cx,cy,0.13,gh,fill=ORANGE)
    txt(s,cx+0.3,cy+0.2,gw-0.5,0.4,[[R(n,13,NAVY,True,fnt=FONT_H)]])
    txt(s,cx+0.3,cy+0.62,gw-0.5,0.3,[[R(m,10.5,ORANGE,True)]])
    txt(s,cx+0.3,cy+0.9,gw-0.5,0.3,[[R("Manhunt request never made to Champs",10.5,GRAY)]])
rect(s,3.85,4.62,8.93,1.48,fill=NAVY)
txt(s,4.15,4.78,8.3,1.2,
    [[R("The core point:  ",13,GOLD,True),
      R("Champs cannot initiate a manhunt or recovery on incidents it is never notified of. "
        "These four suspects remain at large purely because the cases were not escalated to us. "
        "Closing the reporting gap would immediately expand the number of actionable cases.",13,WHITE)]],
    anchor=MSO_ANCHOR.MIDDLE,line_spacing=1.06)

# ============================================================================= SLIDE 7  FRUSTRATED BY POLICE
s=slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s,"CATEGORY 3 OF 4","Cases Frustrated by Police / Third-Party Prerequisites",7)
big_number_panel(s,0.55,1.55,3.05,4.55,"4","suspects held up by\nexternal requirements",BLUE)
txt(s,0.55,6.35,3.05,0.9,[[R("N1,150,000 committed · N4.0m already recovered",11.5,NAVY,True)]],line_spacing=1.0)
case_card(s,3.85,1.55,8.93,2.15,"Sunday Oyelade  &  Gbemisola Afolabi",
          "FMN · Product theft · Kano and Nyanya-Abuja · Sept 2025",
          "Both cases are stalled awaiting a petition from DP World, as required by SCIB Panti "
          "before the police will proceed. The hold-up is a third-party / police documentation "
          "prerequisite outside Champs' control.", BLUE)
case_card(s,3.85,3.9,8.93,2.2,"David Tersa Mathew (DO)  &  Sunday Akosu (TM)",
          "NB Ama · Suspected staged accident & theft · Ushafa-Abuja · Jun 2025",
          "The DO was arrested and N4,000,000 recovered, then granted bail to raise the balance. "
          "Champs is still engaging the police to conclude the matter — progress is real but "
          "paced by the judicial / police process.", BLUE_M)

# ============================================================================= SLIDE 8  FALSE DETAILS
s=slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s,"CATEGORY 4 OF 4","Cases Stalled by False Suspect Details",8)
big_number_panel(s,0.55,1.55,3.05,4.55,"2","manhunts defeated by\nfalse leads",BLUE_M)
txt(s,0.55,6.35,3.05,0.9,[[R("Recovery attempted in both — blocked by fabricated information",11.5,NAVY,True)]],line_spacing=1.0)
case_card(s,3.85,1.55,8.93,2.15,"Etoti Joel Kanu",
          "NB Aba · Product theft · Aba yard · Aug 2025 · N200,000 committed",
          "The manhunt was initiated but could not be completed: the address and guarantors "
          "provided were false, and the projected manhunt cost far exceeded the N774,486 stolen. "
          "A commercial-sense decision, not an operational failure.", BLUE_M)
case_card(s,3.85,3.9,8.93,2.2,"Rilwan Abdulkarim",
          "NB Ama · Product theft · Otukpo, Benue · Apr 2025 · N170,000 committed",
          "The manhunt was initiated but stalled because the Ibadan address supplied by the "
          "suspect turned out to be false. Verifying suspect and guarantor details up front "
          "would prevent this class of dead-end.", BLUE_M)

# ============================================================================= SLIDE 9  LOCATION / STATE
s=slide(); rect(s,0,0,13.333,7.5,fill=WHITE)
header(s,"GEOGRAPHY","Cases by Location & State",9)
# bar chart states — all 12 suspects mapped to their incident location (descending)
states=["Location not stated","FCT (Abuja)","Delta (Agbor)","Kano","Abia (Aba)","Benue (Otukpo)"]
svals=[4,3,2,1,1,1]   # not stated = the 4 never-reported suspects
cd=CategoryChartData(); cd.categories=states; cd.add_series("Suspects",svals)
gf=s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED,Inches(0.55),Inches(1.55),Inches(7.2),Inches(4.9),cd)
ch=gf.chart; ch.has_legend=False; ch.has_title=False; style_chart_text(ch,11)
pl=ch.plots[0]; pl.gap_width=55; pl.has_data_labels=True
pl.data_labels.number_format='0'; pl.data_labels.number_format_is_linked=False
pl.data_labels.font.size=Pt(12); pl.data_labels.font.bold=True; pl.data_labels.font.color.rgb=NAVY
ser=ch.series[0]
scols=[GRAY,BLUE,BLUE,BLUE,BLUE,BLUE]
for i,c in enumerate(scols):
    ser.points[i].format.fill.solid(); ser.points[i].format.fill.fore_color.rgb=c
va=ch.value_axis; va.minimum_scale=0; va.maximum_scale=5; va.has_major_gridlines=True
va.major_gridlines.format.line.color.rgb=LINE; va.tick_labels.font.size=Pt(10)
ca=ch.category_axis; ca.tick_labels.font.size=Pt(11); ca.format.line.color.rgb=LINE
# side notes
px=8.05; pw=4.73
rect(s,px,1.55,pw,4.9,fill=LGRAY,line=LINE,line_w=1)
txt(s,px+0.25,1.75,pw-0.5,0.4,[[R("Geographic spread",15,NAVY,True,fnt=FONT_H)]])
notes=[("Incidents are widely dispersed","across five states — Kano, FCT, Delta, Abia and Benue — spanning northern and southern operations."),
       ("Abuja (FCT) is the hotspot","with three suspects across two incidents (Nyanya and Ushafa) — the largest stated location."),
       ("Four suspects have no location","— the same cases never reported to Champs, so the location was never captured."),
       ("Implication","Dispersion raises coordination and travel cost, reinforcing the need for early, well-documented reporting.")]
yy=2.35
for t,d in notes:
    rect(s,px+0.28,yy+0.05,0.14,0.14,fill=ORANGE,shape=MSO_SHAPE.OVAL)
    txt(s,px+0.55,yy-0.05,pw-0.8,0.9,[[R(t+"  ",11.5,NAVY,True)],[R(d,11,GRAY)]],line_spacing=1.0)
    yy+=1.0

# ============================================================================= SLIDE 10  CONTRACT + OFFENCE
s=slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s,"PORTFOLIO VIEW","Cases by Contract and Offence Type",10)
# donut by contract
rect(s,0.55,1.55,6.1,4.9,fill=WHITE,line=LINE,line_w=1)
txt(s,0.8,1.72,5.6,0.4,[[R("By client contract",14.5,NAVY,True,fnt=FONT_H)]])
cd=CategoryChartData(); cd.categories=["NB Ama","NB Aba","FMN"]; cd.add_series("s",[6,4,2])
gf=s.shapes.add_chart(XL_CHART_TYPE.DOUGHNUT,Inches(0.7),Inches(2.2),Inches(3.3),Inches(3.9),cd)
d=gf.chart; d.has_legend=False; d.has_title=False; style_chart_text(d,11)
ccols=[BLUE,ORANGE,GOLD]
for i,c in enumerate(ccols):
    d.series[0].points[i].format.fill.solid(); d.series[0].points[i].format.fill.fore_color.rgb=c
d.plots[0].has_data_labels=True; d.plots[0].data_labels.number_format='0'; d.plots[0].data_labels.number_format_is_linked=False
d.plots[0].data_labels.font.size=Pt(13); d.plots[0].data_labels.font.bold=True; d.plots[0].data_labels.font.color.rgb=WHITE
leg=[("NB Ama","6 suspects (50%)",BLUE),("NB Aba","4 suspects (33%)",ORANGE),("FMN","2 suspects (17%)",GOLD)]
yy=2.7
for n,v,c in leg:
    rect(s,4.2,yy+0.02,0.24,0.24,fill=c)
    txt(s,4.55,yy-0.03,2.0,0.6,[[R(n,12.5,NAVY,True)],[R(v,11,GRAY)]],line_spacing=0.95)
    yy+=0.95
# offence bar
rect(s,6.78,1.55,6.0,4.9,fill=WHITE,line=LINE,line_w=1)
txt(s,7.03,1.72,5.5,0.4,[[R("By offence type",14.5,NAVY,True,fnt=FONT_H)]])
cd=CategoryChartData(); cd.categories=["Product theft","Product & tyres theft","Staged accident & theft"]
cd.add_series("s",[8,2,2])
gf=s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED,Inches(6.95),Inches(2.3),Inches(5.65),Inches(3.9),cd)
ch=gf.chart; ch.has_legend=False; ch.has_title=False; style_chart_text(ch,11)
pl=ch.plots[0]; pl.gap_width=60; pl.has_data_labels=True
pl.data_labels.number_format='0'; pl.data_labels.number_format_is_linked=False
pl.data_labels.font.size=Pt(12); pl.data_labels.font.bold=True; pl.data_labels.font.color.rgb=NAVY
ser=ch.series[0]
for i,c in enumerate([ORANGE,GOLD,BLUE]):
    ser.points[i].format.fill.solid(); ser.points[i].format.fill.fore_color.rgb=c
va=ch.value_axis; va.minimum_scale=0; va.maximum_scale=9; va.has_major_gridlines=True
va.major_gridlines.format.line.color.rgb=LINE; va.tick_labels.font.size=Pt(10)
ca=ch.category_axis; ca.tick_labels.font.size=Pt(10.5); ca.format.line.color.rgb=LINE

# ============================================================================= SLIDE 11  FINANCIAL
s=slide(); rect(s,0,0,13.333,7.5,fill=WHITE)
header(s,"FINANCIAL EXPOSURE","Value Committed vs. Value Recovered",11)
cd=CategoryChartData()
cd.categories=["Imaye/Edet\n(NB Aba)","Mathew/Akosu\n(NB Ama)","Etoti\n(NB Aba)","Rilwan\n(NB Ama)","Oyelade\n(FMN)"]
cd.add_series("Committed (N'000)",[1350,1000,200,170,150])
gf=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(0.55),Inches(1.55),Inches(7.7),Inches(4.9),cd)
ch=gf.chart; ch.has_legend=False; ch.has_title=False; style_chart_text(ch,11)
pl=ch.plots[0]; pl.gap_width=55; pl.has_data_labels=True
pl.data_labels.number_format='#,##0'; pl.data_labels.number_format_is_linked=False
pl.data_labels.font.size=Pt(11); pl.data_labels.font.bold=True; pl.data_labels.font.color.rgb=NAVY
pl.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
set_series_fill(ch,0,BLUE)
va=ch.value_axis; va.minimum_scale=0; va.maximum_scale=1500; va.has_major_gridlines=True
va.major_gridlines.format.line.color.rgb=LINE; va.tick_labels.font.size=Pt(10)
ca=ch.category_axis; ca.tick_labels.font.size=Pt(10); ca.format.line.color.rgb=LINE
txt(s,0.55,6.5,7.7,0.35,[[R("Values in N'000. Only cases with a logged committed amount are shown.",9.5,GRAY,ital=True)]])
# side KPIs
px=8.6; pw=4.18
kpi(s,px,1.55,pw,1.5,"N2.87m","Total value committed / at-risk across logged cases",ORANGE)
kpi(s,px,3.2,pw,1.5,"N4.0m","Cash already recovered on the Ushafa (NB Ama) case",BLUE)
rect(s,px,4.85,pw,1.6,fill=NAVY)
txt(s,px+0.25,5.02,pw-0.5,1.3,
    [[R("Recovery already exceeds committed spend",12.5,GOLD,True)],
     [R("The N4.0m recovered on a single case is larger than the entire N2.87m committed "
        "across all cases — evidence that pursuing these matters pays back.",11.5,WHITE)]],
    line_spacing=1.05)

# ============================================================================= SLIDE 12  AGING
s=slide(); rect(s,0,0,13.333,7.5,fill=LGRAY)
header(s,"HOW LONG CASES HAVE BEEN OPEN","Case Aging — Months Since Incident",12)
# months outstanding as of Jul 2026 (approx)
cd=CategoryChartData()
cd.categories=["Rilwan\nApr'25","Mathew/Akosu\nJun'25","Etoti\nAug'25","Azege\nAug'25",
               "Oyelade\nSep'25","Afolabi\nSep'25","Ogbonna\nOct'25","Eze/Owobu\nNov'25","Imaye/Edet\nApr'26"]
cd.add_series("Months open",[14,12,11,10,10,9,9,8,2])
gf=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(0.55),Inches(1.55),Inches(8.2),Inches(4.55),cd)
ch=gf.chart; ch.has_legend=False; ch.has_title=False; style_chart_text(ch,10.5)
pl=ch.plots[0]; pl.gap_width=45; pl.has_data_labels=True
pl.data_labels.number_format='0'; pl.data_labels.number_format_is_linked=False
pl.data_labels.font.size=Pt(11); pl.data_labels.font.bold=True; pl.data_labels.font.color.rgb=NAVY
pl.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
ser=ch.series[0]
agecols=[ORANGE,BLUE_M,BLUE_M,ORANGE,BLUE,BLUE,ORANGE,ORANGE,GOLD]
for i,c in enumerate(agecols):
    ser.points[i].format.fill.solid(); ser.points[i].format.fill.fore_color.rgb=c
va=ch.value_axis; va.minimum_scale=0; va.maximum_scale=16; va.has_major_gridlines=True
va.major_gridlines.format.line.color.rgb=LINE; va.tick_labels.font.size=Pt(10)
ca=ch.category_axis; ca.tick_labels.font.size=Pt(9); ca.format.line.color.rgb=LINE
px=8.95; pw=3.83
rect(s,px,1.55,pw,4.55,fill=WHITE,line=LINE,line_w=1)
rect(s,px,1.55,pw,0.6,fill=NAVY)
txt(s,px+0.22,1.65,pw-0.4,0.4,[[R("Aging tells the story",13.5,WHITE,True,fnt=FONT_H)]],anchor=MSO_ANCHOR.MIDDLE)
txt(s,px+0.24,2.35,pw-0.45,3.6,
    [[R("Most cases have been open 8–14 months.",12,NAVY,True)],
     [R("The oldest are dominated by cases that were either ",11,GRAY),R("not reported to Champs",11,ORANGE,True),
      R(" or ",11,GRAY),R("stalled by false suspect data",11,GRAY,True),R(".",11,GRAY)],
     [R(" ",6,GRAY)],
     [R("The newest case (Imaye/Edet, Apr'26) is the one where an ",11,GRAY),
      R("approval delay",11,GOLD,True),R(" is the live issue.",11,GRAY)],
     [R(" ",6,GRAY)],
     [R("Age is driven by reporting and approval lag — not by inaction on Champs' part.",11.5,NAVY,True)]],
    line_spacing=1.05)

# ============================================================================= SLIDE 13  RECOMMENDATIONS
s=slide(); rect(s,0,0,13.333,7.5,fill=NAVY)
rect(s,0,0,0.18,7.5,fill=ORANGE)
logo(s, dark=True)
txt(s,0.55,0.55,11,0.4,[[R("THE WAY FORWARD",13,GOLD,True)]])
txt(s,0.55,0.95,11.8,0.8,[[R("Recommendations to Close These Cases",30,WHITE,True,fnt=FONT_H)]])
recs=[("1","Fast-track funding approvals","Introduce a short approval window for active-theft cases so operations begin within days, not months — directly addresses the Imaye/Edet delay.",GOLD),
      ("2","Close the reporting gap","Mandate that every incident is escalated to Champs at the point of occurrence. Four suspects are open only because cases were never reported.",ORANGE),
      ("3","Verify suspect & guarantor data up front","Capture and validate addresses and guarantors at reporting to prevent false-lead dead-ends (Etoti, Rilwan).",BLUE_M),
      ("4","Sustain police & DP World follow-through","Secure the DP World petition for SCIB Panti and conclude the on-bail Ushafa recovery through active engagement.",BLUE)]
gx=0.55; gw=6.05; gh=2.35; gapx=0.23; gapy=0.22
for i,(num,t,d,c) in enumerate(recs):
    cx=gx+(i%2)*(gw+gapx); cy=2.0+(i//2)*(gh+gapy)
    rect(s,cx,cy,gw,gh,fill=RGBColor(0x16,0x38,0x5C),line=None)
    rect(s,cx,cy,0.11,gh,fill=c)
    txt(s,cx+0.35,cy+0.22,1.0,0.9,[[R(num,40,c,True,fnt=FONT_H)]])
    txt(s,cx+1.25,cy+0.28,gw-1.5,0.5,[[R(t,16,WHITE,True,fnt=FONT_H)]])
    txt(s,cx+1.25,cy+0.82,gw-1.5,1.4,[[R(d,12,RGBColor(0xCF,0xDC,0xEE))]],line_spacing=1.08)
rect(s,0,7.15,13.333,0.1,fill=GOLD)

prs.save("/home/user/VASST/presentations/CHAMPS_DWP_Incidents_Highlight.pptx")
print("Saved. Slides:", len(prs.slides._sldIdLst))
