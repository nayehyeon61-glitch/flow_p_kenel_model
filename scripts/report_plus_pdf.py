"""fpk + (1.5 deg, 32-year) results as a PDF report.

Reads the scores copied into docs/results/fpk_plus/ and writes
docs/results/fpk_plus/fpk_plus_report.pdf (figures in docs/results/fpk_plus/fig_*.png).

    PYTHONPATH=<reportlab dir> .venv/bin/python scripts/report_plus_pdf.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

D = sys.argv[1] if len(sys.argv) > 1 else "docs/results/fpk_plus"
OUT = os.path.join(D, "fpk_plus_report.pdf")
LEADS = list(range(1, 11))
SHOW = [1, 3, 5, 7, 10]

# ---------------------------------------------------------------- fonts
RL_FONT = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
MPL_FONT = "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"
pdfmetrics.registerFont(TTFont("KR", RL_FONT))
if os.path.exists(MPL_FONT):
    font_manager.fontManager.addfont(MPL_FONT)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- data
def load(name):
    with open(os.path.join(D, name)) as f:
        return json.load(f)


P = load("score_plus.json")["scores"]
N = load("score_plus_ng.json")["scores"]
K = load("score_mixk_plus.json")["scores"]
M = load("score_mixkp_plus.json")["scores"]
meta = load("score_mixkp_plus.json")["meta"]
C711 = load("cond711.json")
PAIR_NG = load("pair_mixkp_vs_ng.json")
PAIR_G = load("pair_mixkp_vs_phys.json")

ARMS = {
    "pers": ("지속성 (persistence)", P["persistence"], "#9e9e9e", ":"),
    "clim": ("기후값 (climatology)", P["climatology"], "#616161", "--"),
    "coreG": ("core, G(x) 있음 (결정론)", P["core"], "#d62728", "-"),
    "core": ("core, G(x) 없음 (결정론)", N["core"], "#ff7f0e", "-"),
    "kGc": ("kernel G(x) + 조건", M["devk_band_sph_p"], "#e377c2", "-."),
    "kN": ("kernel G(x) 없음", K["devk_band_sph_ng"], "#8c564b", "-."),
    "kNc": ("kernel G(x) 없음 + 조건", M["devk_band_sph_ng_p"], "#2ca02c", "-"),
    "plus": ("+ 모델 (혼합 kernel + 조건)", M["mixkp_plus"], "#1f77b4", "-"),
}
VARS = ["z500", "z850", "t850", "t2m", "msl", "u850", "v850", "u250", "v250", "q700"]
UNIT = {"z500": "m²/s²", "z850": "m²/s²", "t850": "K", "t2m": "K", "msl": "Pa",
        "u850": "m/s", "v850": "m/s", "u250": "m/s", "v250": "m/s", "q700": "g/kg"}
SCALE = {"q700": 1000.0}
DESC = {"z500": "500 hPa 지오퍼텐셜", "z850": "850 hPa 지오퍼텐셜", "t850": "850 hPa 기온",
        "t2m": "2 m 기온", "msl": "해면기압", "u850": "850 hPa 동서풍", "v850": "850 hPa 남북풍",
        "u250": "250 hPa 동서풍", "v250": "250 hPa 남북풍", "q700": "700 hPa 비습"}


def rmse(arm, v):
    return [x * SCALE.get(v, 1.0) for x in ARMS[arm][1]["rmse_phys"][v]]


def acc(arm, v):
    return ARMS[arm][1]["acc_vars"][v]


def at(seq, lead):
    return seq[lead - 1]


def horizon(seq, thr=0.6):
    """first lead (days, linear interpolation) at which ACC falls below thr"""
    for i in range(1, len(seq)):
        if seq[i] < thr <= seq[i - 1]:
            return LEADS[i - 1] + (seq[i - 1] - thr) / (seq[i - 1] - seq[i])
    return float("nan") if seq[0] < thr else float(LEADS[-1])


def gain(a, b):  # % improvement of b over a (positive = b better)
    return 100.0 * (a - b) / a


# ---------------------------------------------------------------- figures
figs = {}


def savefig(fig, name):
    p = os.path.join(D, f"fig_{name}.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    figs[name] = p


# fig 1: z500, t850, t2m RMSE and ACC vs lead
fig, ax = plt.subplots(2, 3, figsize=(13, 7.2))
for j, v in enumerate(["z500", "t850", "t2m"]):
    for a in ["pers", "clim", "coreG", "core", "kNc", "plus"]:
        lab, s, c, ls = ARMS[a]
        ax[0, j].plot(LEADS, rmse(a, v), ls, color=c, lw=2.2 if a == "plus" else 1.4, label=lab)
        if a != "clim":
            ax[1, j].plot(LEADS, acc(a, v), ls, color=c, lw=2.2 if a == "plus" else 1.4, label=lab)
    ax[0, j].set_title(f"{v} RMSE ({UNIT[v]})")
    ax[1, j].set_title(f"{v} ACC")
    ax[1, j].axhline(0.6, color="k", lw=0.6, alpha=0.5)
    for r in range(2):
        ax[r, j].set_xlabel("선행 (일)")
        ax[r, j].set_xticks(LEADS)
        ax[r, j].grid(alpha=0.3)
    ax[0, j].set_ylim(0, None)
    ax[1, j].set_ylim(0, 1)
ax[0, 0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "lead")

# fig 2: % RMSE gain of the + model over the deterministic core (no G(x)), all variables, by lead
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
cm = plt.get_cmap("tab10")
for i, v in enumerate(VARS):
    g = [gain(x, y) for x, y in zip(rmse("core", v), rmse("plus", v))]
    ax[0].plot(LEADS, g, "-o", ms=3, color=cm(i), label=v)
    sk = [gain(x, y) for x, y in zip(rmse("clim", v), rmse("plus", v))]
    ax[1].plot(LEADS, sk, "-o", ms=3, color=cm(i), label=v)
ax[0].set_title("+ 모델의 RMSE 이득 % (기준: core, G(x) 없음)")
ax[1].set_title("기후값 대비 RMSE skill % (1 − RMSE/RMSE_clim)")
for a_ in ax:
    a_.axhline(0, color="k", lw=0.7)
    a_.set_xlabel("선행 (일)")
    a_.set_xticks(LEADS)
    a_.grid(alpha=0.3)
ax[0].legend(fontsize=8, ncol=2)
fig.tight_layout()
savefig(fig, "gain")

# fig 3: what the invariant-measure condition buys, by lead (kernel no G(x) -> + condition)
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, v in enumerate(VARS):
    g = [gain(x, y) for x, y in zip(rmse("kN", v), rmse("kNc", v))]
    ax.plot(LEADS, g, "-o", ms=3, color=cm(i), label=v)
ax.set_title("불변측도 조건의 RMSE 이득 % (kernel G(x) 없음 → + 조건)")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("선행 (일)")
ax.set_xticks(LEADS)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
savefig(fig, "cond")

# fig 4: ACC of the + model, all variables
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, v in enumerate(VARS):
    ax.plot(LEADS, acc("plus", v), "-o", ms=3, color=cm(i), label=v)
ax.axhline(0.6, color="k", lw=0.7, alpha=0.6)
ax.set_title("+ 모델 ACC (변수별)")
ax.set_xlabel("선행 (일)")
ax.set_xticks(LEADS)
ax.set_ylim(0, 1)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
savefig(fig, "acc")

# ---------------------------------------------------------------- styles
ss = {
    "title": ParagraphStyle("t", fontName="KR", fontSize=19, leading=25, alignment=TA_CENTER, spaceAfter=4),
    "sub": ParagraphStyle("s", fontName="KR", fontSize=10, leading=14, alignment=TA_CENTER,
                          textColor=colors.HexColor("#555555"), spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName="KR", fontSize=14, leading=19, spaceBefore=10, spaceAfter=6,
                         textColor=colors.HexColor("#1f3b73")),
    "h2": ParagraphStyle("h2", fontName="KR", fontSize=11.5, leading=16, spaceBefore=7, spaceAfter=4,
                         textColor=colors.HexColor("#1f3b73")),
    "p": ParagraphStyle("p", fontName="KR", fontSize=9.4, leading=14.2, spaceAfter=5),
    "b": ParagraphStyle("b", fontName="KR", fontSize=9.4, leading=14.2, leftIndent=12, bulletIndent=2,
                        spaceAfter=2),
    "cap": ParagraphStyle("c", fontName="KR", fontSize=8.3, leading=11.5, textColor=colors.HexColor("#444444"),
                          spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="KR", fontSize=7.6, leading=9.6),
}


def fix(t):  # DroidSansFallback has no U+2212
    return t.replace("\u2212", "-") if isinstance(t, str) else t


def P_(t, s="p"):
    return Paragraph(fix(t), ss[s])


def bullets(items):
    return [Paragraph(fix(t), ss["b"], bulletText="•") for t in items]


def table(rows, widths, head_rows=1, hl_rows=(), font=7.8):
    data = [[Paragraph(fix(c), ss["cell"]) if isinstance(c, str) and len(c) > 26 else fix(c) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=head_rows)
    st = [
        ("FONTNAME", (0, 0), (-1, -1), "KR"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, head_rows - 1), colors.HexColor("#e8edf6")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b7c3")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    for r in hl_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eaf4ea")))
    t.setStyle(TableStyle(st))
    return t


def fmt(x, v=None):
    if v in ("z500", "z850", "msl"):
        return f"{x:.0f}"
    if v == "q700":
        return f"{x:.3f}"
    return f"{x:.2f}"


W = A4[0] - 30 * mm
story = []

# ---------------------------------------------------------------- page 1: summary
pl, kn = ARMS["plus"][1], ARMS["core"][1]
z10 = at(rmse("plus", "z500"), 10)
story += [
    P_("fpk + 실험 결과 정리", "title"),
    P_(f"flow_p_kenel_model · 1.5° 일평균 ERA5 · 학습 1984–2015 (32년) · 시험 {meta['test_year']}년 "
       f"(IC {meta['ics']}개, {meta['members']} member) · 선행 1–10일 · 2026-12-05", "sub"),
    P_("1. 요약", "h1"),
]
h_core = horizon(acc("core", "z500"))
h_plus = horizon(acc("plus", "z500"))
h_coreG = horizon(acc("coreG", "z500"))
t2m_gain10 = gain(at(rmse("core", "t2m"), 10), at(rmse("plus", "t2m"), 10))
t850_gain10 = gain(at(rmse("core", "t850"), 10), at(rmse("plus", "t850"), 10))
t2m_gain1 = gain(at(rmse("core", "t2m"), 1), at(rmse("plus", "t2m"), 1))
story += bullets([
    "<b>최종 모델(+ 모델)</b> = G(x) 있는 kernel과 G(x) 없는 kernel을 반반 섞은 혼합 kernel에 "
    "<b>불변측도 조건</b>(invariant-measure condition)을 얹은 것. 그 위에 코어 4개(시드 2개 추가) · 인접 기압층 · "
    "measure continuation을 더한 것이 <b>711 stack</b>.",
    f"<b>장기 선행에서 강점</b>: 불변측도 조건의 이득은 선행이 길수록 커진다. 예를 들어 t2m은 결정론 core 대비 "
    f"1일 {t2m_gain1:+.1f}% → 10일 {t2m_gain10:+.1f}%, t850은 10일 {t850_gain10:+.1f}%. "
    "모든 10개 변수에서 8–10일 RMSE가 결정론 core보다 낮다. "
    "단, z500 · z850 · msl 은 2–6일에 core보다 1–3% 나쁘다 (중기 구간의 약점).",
    f"<b>10일에도 기후값보다 낫다</b>: z500 RMSE {z10:.0f} vs 기후값 {at(rmse('clim','z500'),10):.0f} m²/s², "
    f"ACC {at(acc('plus','z500'),10):.2f}. 711 stack은 z500 10일 RMSE를 "
    f"{C711['days']['10']['vert+math']['z500']:.0f}까지 더 낮춘다.",
    f"<b>확률 예측</b>: CRPS가 1–10일 모든 선행에서 G(x) 없는 kernel보다 유의하게 낮고(paired bootstrap 95%), "
    f"10일 차이가 가장 크다 ({PAIR_NG['crps']['diff'][-1]:+.4f}). spread/skill ≈ 1 (보정 양호).",
    f"<b>G(x) 경로</b>: G(x)가 들어간 결정론 core는 일관되게 나쁘다 (z500 ACC 0.6 도달 {h_coreG:.1f}일 vs "
    f"G(x) 없음 {h_core:.1f}일). 혼합 kernel에서는 G(x) kernel이 앙상블 다양성에 기여한다.",
])

# headline table: day-10 numbers
rows = [["변수 (단위)", "지속성", "기후값", "core G(x)", "core", "+ 모델", "core 대비 %", "기후값 대비 skill %", "+ 모델 ACC"]]
for v in VARS:
    r = [f"{v} ({UNIT[v]})"] + [fmt(at(rmse(a, v), 10), v) for a in ["pers", "clim", "coreG", "core", "plus"]]
    r += [f"{gain(at(rmse('core', v), 10), at(rmse('plus', v), 10)):+.1f}",
          f"{gain(at(rmse('clim', v), 10), at(rmse('plus', v), 10)):+.1f}",
          f"{at(acc('plus', v), 10):.2f}"]
    rows.append(r)
story += [
    P_("10일 선행 RMSE (앙상블 평균, 낮을수록 좋음)", "h2"),
    table(rows, [27 * mm, 16 * mm, 16 * mm, 18 * mm, 16 * mm, 16 * mm, 20 * mm, 27 * mm, 18 * mm]),
    P_("core = G(x) 없는 결정론 core (기준). 이득 % 는 + 가 좋아짐. 기후값 대비 skill = 1 − RMSE/RMSE_clim.", "cap"),
]

# ---------------------------------------------------------------- page 2: long range
story += [
    PageBreak(),
    P_("2. 장기 선행 성능", "h1"),
    Image(figs["lead"], width=W, height=W * 7.2 / 13),
    P_("그림 1. z500 / t850 / t2m 의 RMSE (위)와 ACC (아래). 가로선 ACC 0.6 (유효 예보 기준).", "cap"),
]
rows = [["모델", "z500", "z850", "t850", "t2m", "msl", "u250"]]
for a in ["pers", "coreG", "core", "kNc", "plus"]:
    rows.append([ARMS[a][0]] + [f"{horizon(acc(a, v)):.1f}" for v in ["z500", "z850", "t850", "t2m", "msl", "u250"]])
story += [
    P_("ACC 0.6 도달 선행 (일, 선형 보간)", "h2"),
    table(rows, [55 * mm] + [20 * mm] * 6, hl_rows=(5,)),
    P_("ACC가 0.6 아래로 떨어지는 첫 선행. 길수록 좋음.", "cap"),
]
story += [
    Image(figs["gain"], width=W, height=W * 4.6 / 13),
    P_("그림 2. 왼쪽: + 모델의 결정론 core(G(x) 없음) 대비 RMSE 이득 %. 오른쪽: 기후값 대비 RMSE skill %. "
       "기온의 이득은 선행과 함께 커지고, 지오퍼텐셜 · 기압은 2–6일 음수에서 장기 양수로 바뀐다.", "cap"),
]
row_c = [Image(figs["cond"], width=W * 0.49, height=W * 0.49 * 4.2 / 6.6),
         Image(figs["acc"], width=W * 0.49, height=W * 0.49 * 4.2 / 6.6)]
story += [
    KeepTogether([Table([row_c], colWidths=[W * 0.5, W * 0.5]),
                  P_("그림 3. 왼쪽: 불변측도 조건이 같은 kernel에 주는 RMSE 이득 % (선행이 길수록 커짐). "
                     "오른쪽: + 모델의 변수별 ACC.", "cap")]),
]
cg = [gain(at(rmse("kN", v), L), at(rmse("kNc", v), L)) for v in ["t2m"] for L in (1, 10)]
story += bullets([
    f"불변측도 조건은 장기에서 기후 통계 쪽으로 평균을 당겨 준다. t2m은 1일 {cg[0]:+.1f}% → 10일 {cg[1]:+.1f}%.",
    "기온(t2m, t850)은 전 선행에서 core보다 좋고 이득이 선행과 함께 커진다 (t2m 1일 +2.9% → 10일 +6.8%).",
    "지오퍼텐셜 · 해면기압(z500, z850, msl)과 250 hPa 바람은 2–6일에 core보다 1–3% 나쁘고, 7–8일 이후 역전해 "
    "10일에 +1.2–1.8% 좋다. 즉 이득의 중심은 장기 구간이다.",
    "이득은 앙상블 평균 기준이며 단일 시험연도(2017, IC 60개)에서 측정한 값이다.",
])

# ---------------------------------------------------------------- page 3+: per-variable tables
story += [PageBreak(), P_("3. 변수별 결과 (선행 1 / 3 / 5 / 7 / 10일)", "h1"),
          P_("RMSE는 앙상블 평균, CRPS·spread/skill은 앙상블 전체(+ 모델 16 member). "
             "결정론 core와 지속성 · 기후값은 CRPS가 없어 RMSE · ACC만 표시.", "p")]
for v in VARS:
    head = ["모델"] + [f"{L}일" for L in SHOW]
    r_rm = [head]
    for a in ["pers", "clim", "coreG", "core", "kNc", "plus"]:
        r_rm.append([ARMS[a][0]] + [fmt(at(rmse(a, v), L), v) for L in SHOW])
    r_ac = [["ACC"] + [f"{L}일" for L in SHOW]]
    for a in ["pers", "core", "kNc", "plus"]:
        r_ac.append([ARMS[a][0]] + [f"{at(acc(a, v), L):.3f}" for L in SHOW])
    pv = ARMS["plus"][1]
    kv = ARMS["kNc"][1]
    sc = SCALE.get(v, 1.0)
    r_ac.append(["+ 모델 CRPS"] + [fmt(at(pv["crps_vars"][v], L) * sc, v) if v not in ("t850", "t2m") or True else ""
                                    for L in SHOW])
    r_ac.append(["kernel G(x) 없음 + 조건 CRPS"] + [fmt(at(kv["crps_vars"][v], L) * sc, v) for L in SHOW])
    r_ac.append(["+ 모델 spread/skill"] + [f"{at(pv['spread_skill_vars'][v], L):.2f}" for L in SHOW])
    blk = [
        P_(f"{v} — {DESC[v]} (RMSE 단위 {UNIT[v]})", "h2"),
        Table([[table(r_rm, [42 * mm] + [9.4 * mm] * 5, hl_rows=(6,), font=7.2),
                table(r_ac, [42 * mm] + [9.4 * mm] * 5, hl_rows=(4,), font=7.2)]],
              colWidths=[W * 0.5, W * 0.5]),
    ]
    story.append(KeepTogether(blk))
story.append(P_("z 단위 m²/s² (9.81로 나누면 gpm). q700은 g/kg로 환산.", "cap"))

# ---------------------------------------------------------------- 711 stack
story += [PageBreak(), P_("4. 711 stack (2016년으로 맞추고 2017년으로 평가)", "h1"),
          P_("코어의 평균을 위도 띠별로 불변측도 조건에 맞추고(bands), 코어를 2개 → 4개로 늘리고(시드 1 자매 코어), "
             "인접 기압층(vert)과 measure continuation(mc0, mc3)을 더한다. 맞춤은 2016년, 평가는 2017년 60 IC.", "p")]
labels = [("bands", "코어 4개: 띠별 조건"), ("vert", "+ 인접 기압층"), ("vert+math", "+ measure continuation (711)")]
two = {"z500": [113.5, 309.7, 488.3, 611.8, 704.6], "t850": [1.160, 1.861, 2.342, 2.720, 2.983],
       "t2m": [0.913, 1.478, 1.786, 2.011, 2.172]}
for v in ["z500", "t850", "t2m"]:
    rows = [[f"{v} RMSE ({UNIT[v]})"] + [f"{L}일" for L in SHOW]]
    rows.append(["+ 모델 (비교)"] + [fmt(at(rmse("plus", v), L), v) for L in SHOW])
    rows.append(["코어 2개: 띠별 조건"] + [fmt(x, v) for x in two[v]])
    for k, lab in labels:
        rows.append([lab] + [fmt(C711["days"][str(L)][k][v], v) for L in SHOW])
    story += [table(rows, [60 * mm] + [20 * mm] * 5, hl_rows=(5,)), Spacer(1, 5)]
rows = [["z500 paired 차이 (95%)", "1일", "3일", "5일", "7일", "10일"]]
for k, lab in [("vert", "+ 인접층 − bands"), ("vert+math", "711 − bands")]:
    rows.append([lab] + [("{:+.2f} [{:+.2f}, {:+.2f}]".format(*C711["days"][str(L)][k]["z500_minus_bands"]))
                         for L in SHOW])
story += [table(rows, [38 * mm] + [28 * mm] * 5, font=7.2),
          P_("모든 선행에서 95% 구간이 0 아래: 711 stack의 개선은 유의하다. 10일에서 가장 크다 (−2.5).", "cap")]
story += [P_("CRPS: 711 평균 위의 kernel 혼합 (mix_fixed711.log)", "h2")]
rows = [["조합", "1일", "3일", "5일", "7일", "10일"],
        ["CRPS 상대 % (기준 + 모델)", "−5.34", "−4.71", "−3.42", "−2.44", "−2.30"],
        ["energy score 상대 %", "−4.73", "−3.96", "−2.51", "−1.39", "−1.29"],
        ["개선된 날짜 비율 %", "100", "100", "100", "98", "95"],
        ["z500 RMSE", "107.7", "299.3", "479.5", "605.9", "698.9"],
        ["spread/skill", "1.06", "1.02", "0.99", "0.98", "0.99"]]
story += [table(rows, [55 * mm] + [20 * mm] * 5),
          P_("조합 sph_p@cm=0.3, sph_ng_p@cm=0.3, sdress45:cm=0.4. 10일 변수 그룹별 CRPS 이득: "
             "z −2.5%, q −3.5%, t −2.5%, u −2.2%, v −1.5%, 지표 −2.9%.", "cap")]

# ---------------------------------------------------------------- kernel comparison + paired
story += [P_("5. kernel 비교와 paired 검정 (65채널 평균)", "h1")]
rows = [["모델", "nRMSE 1일", "5일", "10일", "CRPS 1일", "5일", "10일"]]
for a in ["core", "coreG", "kGc", "kN", "kNc", "plus"]:
    s = ARMS[a][1]
    rows.append([ARMS[a][0]] + [f"{at(s['nrmse'], L):.3f}" for L in (1, 5, 10)]
                + ([f"{at(s['crps'], L):.4f}" for L in (1, 5, 10)] if a not in ("core", "coreG") else ["–"] * 3))
story += [table(rows, [55 * mm] + [19 * mm] * 6, hl_rows=(6,))]
rows = [["+ 모델 − 비교 대상", "1일", "3일", "5일", "7일", "10일"]]
for lab, pr in [("vs kernel G(x) 없음: CRPS", PAIR_NG), ("vs kernel G(x) 있음: CRPS", PAIR_G)]:
    c = pr["crps"]
    rows.append([lab] + [f"{d:+.4f}" for d in c["diff"]])
for lab, pr in [("vs kernel G(x) 없음: nRMSE 이득 %", PAIR_NG), ("vs kernel G(x) 있음: nRMSE 이득 %", PAIR_G)]:
    g, (lo, hi) = pr["nrmse_gain_pct"]
    rows.append([lab] + [f"{x:+.2f} [{a:+.1f},{b:+.1f}]" for x, a, b in zip(g, lo, hi)])
story += [Spacer(1, 6), table(rows, [52 * mm] + [25 * mm] * 5, font=7.0),
          P_("IC에 대한 paired bootstrap 95% 구간. CRPS는 모든 선행에서 유의하게 개선. "
             "nRMSE는 G(x) 없는 kernel 대비 1일과 10일에 유의한 이득, 3–5일은 차이 없음.", "cap")]

# ---------------------------------------------------------------- history + caveats
story += [P_("6. 지금까지의 경과", "h1")]
story += bullets([
    "5.625° 단계 (시험 2017, 65채널 nRMSE 10일): core 0.551 → 메모리 core 0.517 → 16년 메모리 core 0.489 → "
    "띠별 entropy · 구면조화 noise kernel 0.487. CRPS 10일 0.397 → 0.249. FM 계열은 결정론 core를 넘지 못함.",
    "5.625° 711 stack: z500 10일 717.6 (코어 2개) → 714.6 (코어 4개) → 713.4 (+ 기후 · 인접층) → 711.0 (+ measure continuation).",
    "1.5° · 32년 (이번 실험): G(x) 없는 chain과 G(x) chain을 각각 학습(core, kernel, spectral, flow, 자매 core), "
    "혼합 kernel + 조건으로 + 모델, 마지막에 711 stack. 12-02 시작, 12-05 06:21 완료.",
    "devflow_line (flow 계열)은 1.5°에서도 core보다 5–9% 나쁨. 편차 kernel 단독은 평균 기준 core와 같음 (평균을 바꾸지 않음).",
])
story += [P_("7. 한계와 다음 단계", "h1")]
story += bullets([
    "시험 연도는 2017년 하나, IC 60개 (6일 간격). 2018 / 2020 등 다른 연도로 재확인 필요.",
    "711 stack은 2016년 한 해로 계수를 맞춘다. 맞춤 연도를 늘리면 과적합 위험을 더 줄일 수 있다.",
    "z500 · z850 · msl 의 spread/skill이 0.85–0.90 (10일)으로 다소 과소분산. 기온 · 바람은 ≈ 1.",
    "외부 기준(ClimODE, WeatherBench2 등)과의 같은 조건 비교는 이 문서에 포함하지 않았다.",
])
story += [Spacer(1, 6), P_("원자료: docs/results/fpk_plus/ (score_*.json, cond711.json, mix_plus.md, plus711.md). "
                           "생성: scripts/report_plus_pdf.py.", "cap")]


def on_page(c, doc):
    c.saveState()
    c.setFont("KR", 7.5)
    c.setFillColor(colors.HexColor("#888888"))
    c.drawRightString(A4[0] - 15 * mm, 9 * mm, f"fpk + 결과 · {doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                        bottomMargin=15 * mm, title="fpk + 실험 결과 정리", author="flow_p_kenel_model")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(OUT)
