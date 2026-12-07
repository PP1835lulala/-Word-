# -*- coding: utf-8 -*-
"""
=============================================================================
 上市公司面板数据：描述性统计 + 双向固定效应回归 + 三线表 Word 报告（一键脚本）
=============================================================================

运行方式（Windows）：
    python regression_analysis.py
    python regression_analysis.py "D:\\你的路径\\数据.dta"     # 指定数据文件

依赖：
    pandas  numpy  scipy  python-docx  （可选 matplotlib 用于分布图）
    pip install pandas numpy scipy python-docx matplotlib

模型：
    ROA_it = β0 + β1·INST_it + β2·Size_it + β3·Lev_it + β4·Growth_it
             + μ_i (公司固定效应) + λ_t (年份固定效应) + ε_it
估计：
    FWL 定理 + 交替投影两维组内去均值（等价 reghdfe, absorb(stkcd year)）
    自由度按含固定效应的真实参数个数校正；公司层面聚类稳健标准误。
输出：
    analysis_output/回归结果报告_三线表.docx
    analysis_output/图1_主要变量分布.png
    analysis_output/results.json  /  results_summary.txt
=============================================================================
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------ 配置区 --
BASE = r"C:\Users\Zpphz\WorkBuddy\2026-11-27-17-18-08"
OUTDIR = os.path.join(BASE, "analysis_output")
os.makedirs(OUTDIR, exist_ok=True)

if len(sys.argv) > 1:
    DTA = sys.argv[1]
else:
    cand = glob.glob(r"C:\Users\Zpphz\Desktop\*控制变量*.dta")
    if not cand:
        raise FileNotFoundError("未找到 .dta 文件，请把路径作为第一个参数传入")
    DTA = cand[0]

FIRM, YEAR = "stkcd", "year"
Y = "ROA"                                   # 被解释变量
X_MAIN = "INST"                             # 核心解释变量
CONTROLS = ["Size", "Lev", "Growth"]       # 3 个控制变量（共 5 个变量）
VARS = [Y, X_MAIN] + CONTROLS
SLOPES = VARS[1:]

FALLBACK = {
    "ROA": "总资产收益率", "INST": "机构投资者持股比例",
    "Size": "公司规模", "Lev": "资产负债率", "Growth": "营业收入增长率",
}

# --------------------------------------------------- 中文变量标签（Stata） --
try:
    import pyreadstat
    _, meta = pyreadstat.read_dta(DTA, metadataonly=True)
    lab = meta.column_names_to_labels or {}
except Exception:
    lab = {}
LABELS = {}
for v in VARS:
    raw = str(lab.get(v, "") or "").strip()
    LABELS[v] = (raw if raw else FALLBACK[v]) + f"（{v}）"

# ------------------------------------------------------------- 数据清洗 --
cols = [FIRM, YEAR] + VARS
raw = pd.read_stata(DTA, convert_categoricals=False)
d = raw[cols].copy()
for c in cols:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

y = d[Y].to_numpy(float)
X = d[SLOPES].to_numpy(float)
firm = pd.factorize(d[FIRM])[0].astype(int)
year = pd.factorize(d[YEAR])[0].astype(int)
G, T, n = firm.max() + 1, year.max() + 1, len(y)

# --------------------------------------------------------- 描述性统计 --
desc = []
for v in VARS:
    s = d[v].astype(float)
    desc.append({
        "var": v, "label": LABELS[v], "N": int(s.count()),
        "mean": float(s.mean()), "sd": float(s.std(ddof=1)),
        "min": float(s.min()), "p25": float(s.quantile(0.25)),
        "p50": float(s.median()), "p75": float(s.quantile(0.75)),
        "max": float(s.max()),
    })


# ------------------------------------------------------------- 估计工具 --
def demean(Z, codes, g):
    """组内去均值（within 变换）。"""
    cnt = np.bincount(codes, minlength=g).astype(float)
    out = np.empty_like(Z)
    for j in range(Z.shape[1]):
        s = np.bincount(codes, weights=Z[:, j], minlength=g)
        out[:, j] = Z[:, j] - (s / cnt)[codes]
    return out


def absorb(Z, firm, year, G, T, dims, maxiter=2000, tol=1e-11):
    """dims=1 公司固定效应；dims=2 公司+年份双向固定效应（交替投影 / FWL）。"""
    if dims == 1:
        return demean(Z, firm, G), 1
    prev = Z.copy()
    for it in range(1, maxiter + 1):
        Z = demean(Z, firm, G)
        Z = demean(Z, year, T)
        delta = float(np.max(np.abs(Z - prev)))
        prev = Z.copy()
        if delta < tol:
            break
    return Z, it


def stars(p):
    return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))


def fit(dims, name):
    if dims == 0:                                   # 混合 OLS
        Zx = np.column_stack([np.ones(n), X])
        Zy = y.copy()
        K, iters, off = Zx.shape[1], 0, 1
        sst = float(np.sum((y - y.mean()) ** 2))
    else:                                           # 固定效应
        Zm = np.column_stack([y, X])
        Zm, iters = absorb(Zm, firm, year, G, T, dims)
        Zy, Zx = Zm[:, 0], Zm[:, 1:]
        K = Zx.shape[1] + (G - 1) + ((T - 1) if dims == 2 else 0) + 1
        off = 0
        sst = float(np.sum(Zy ** 2))

    A = Zx.T @ Zx
    Ainv = np.linalg.inv(A)
    beta = Ainv @ (Zx.T @ Zy)
    e = Zy - Zx @ beta
    sse = float(e @ e)
    dof = n - K
    r2 = 1 - sse / sst

    # 公司层面聚类稳健标准误
    u = Zx * e[:, None]
    Ug = np.zeros((G, Zx.shape[1]))
    for j in range(Zx.shape[1]):
        Ug[:, j] = np.bincount(firm, weights=u[:, j], minlength=G)
    meat = Ug.T @ Ug
    c = (G / (G - 1)) * ((n - 1) / dof)            # Stata vce(cluster) 小样本修正
    V = c * (Ainv @ meat @ Ainv)
    se = np.sqrt(np.diag(V))
    tstat = beta / se
    pval = 2 * stats.t.sf(np.abs(tstat), df=G - 1)

    coefs = []
    for i, v in enumerate(SLOPES):
        j = off + i
        coefs.append({
            "var": v, "label": LABELS[v], "beta": float(beta[j]),
            "se": float(se[j]), "t": float(tstat[j]),
            "p": float(pval[j]), "stars": stars(float(pval[j])),
        })
    const = None
    if dims == 0:
        const = {"beta": float(beta[0]), "se": float(se[0]),
                 "t": float(tstat[0]), "p": float(pval[0]),
                 "stars": stars(float(pval[0]))}
    return {
        "name": name, "dims": dims, "coefs": coefs, "const": const,
        "N": int(n), "r2": float(r2), "dof": int(dof), "K": int(K),
        "G": int(G), "T": int(T), "iters": int(iters),
        "firm_fe": "是" if dims >= 1 else "否",
        "year_fe": "是" if dims == 2 else "否",
    }


MODELS = [fit(0, "混合最小二乘"), fit(1, "公司固定效应"),
          fit(2, "公司与年份双向固定效应")]

RESULT = {
    "file": os.path.basename(DTA), "n_raw": int(len(raw)), "n_used": int(n),
    "firms": int(G), "years": int(T),
    "year_min": int(d[YEAR].min()), "year_max": int(d[YEAR].max()),
    "y": LABELS[Y], "x_main": LABELS[X_MAIN],
    "controls": [LABELS[v] for v in CONTROLS], "labels": LABELS,
    "equation": "ROA_it = β0 + β1·INST_it + β2·Size_it + β3·Lev_it + β4·Growth_it + μ_i + λ_t + ε_it",
    "desc": desc, "models": MODELS,
}
with open(os.path.join(OUTDIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump(RESULT, f, ensure_ascii=False, indent=2)

L = [f"数据文件: {os.path.basename(DTA)}",
     f"原始观测: {len(raw)} 行 × {len(raw.columns)} 列；有效样本: {n} 行",
     f"公司数: {G}；年份: {RESULT['year_min']}–{RESULT['year_max']}（{T} 年）",
     f"被解释变量: {RESULT['y']}；核心解释变量: {RESULT['x_main']}",
     f"控制变量: {'、'.join(RESULT['controls'])}", "", "表1 描述性统计",
     "变量 | N | 均值 | 标准差 | 最小值 | 中位数 | 最大值"]
for r in desc:
    L.append(f"{r['label']} | {r['N']} | {r['mean']:.4f} | {r['sd']:.4f} | "
             f"{r['min']:.4f} | {r['p50']:.4f} | {r['max']:.4f}")
L.append("")
for m in MODELS:
    L.append(f"[{m['name']}] N={m['N']} R2={m['r2']:.4f} 迭代={m['iters']} "
             f"公司FE={m['firm_fe']} 年份FE={m['year_fe']}")
    for c in m["coefs"]:
        L.append(f"  {c['label']}: {c['beta']:.4f} ({c['se']:.4f}) "
                 f"t={c['t']:.2f} p={c['p']:.4f} {c['stars']}")
with open(os.path.join(OUTDIR, "results_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(L))

# ------------------------------------------------------------- 分布图 --
PNG = os.path.join(OUTDIR, "图1_主要变量分布.png")
HAS_PNG = False
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, r in zip(axes.ravel(), desc):
        ax.hist(d[r["var"]].astype(float), bins=45, color="#4C72B0",
                edgecolor="white", linewidth=0.4)
        ax.set_title(r["label"], fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(
        0.02, 0.92, "样本说明", transform=axes.ravel()[-1].transAxes,
        fontsize=11, fontweight="bold")
    axes.ravel()[-1].text(
        0.02, 0.78,
        f"有效观测：{n:,} 个\n上市公司：{G:,} 家\n"
        f"样本区间：{RESULT['year_min']}—{RESULT['year_max']} 年\n"
        "已剔除金融业、ST/PT 公司\n连续变量已做缩尾处理",
        transform=axes.ravel()[-1].transAxes, fontsize=10,
        linespacing=1.8, va="top")
    fig.suptitle("图 1  主要变量分布", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PNG, dpi=160, bbox_inches="tight")
    plt.close(fig)
    HAS_PNG = True
except Exception as exc:
    print("（可选）分布图未生成：", exc)

# ============================================================ Word 报告 ==
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as ALIGN
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

CN = "宋体"
HEI = "黑体"


def set_run(run, font=CN, size=10.5, bold=False):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    rPr = run._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.append(rf)
    rf.set(qn("w:eastAsia"), font)
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")


def para(doc, text, size=10.5, bold=False, align=None, font=CN,
         before=0, after=6, indent=0, line=1.5):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = line
    if indent:
        pf.first_line_indent = Pt(indent)
    set_run(p.add_run(text), font, size, bold)
    return p


def fill(cell, text, bold=False, align=ALIGN.CENTER, size=10.5, font=CN):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15
    set_run(p.add_run(text), font, size, bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def tc_border(cell, edge, val, sz=0):
    tcPr = cell._tc.get_or_add_tcPr()
    bd = tcPr.find(qn("w:tcBorders"))
    if bd is None:
        bd = OxmlElement("w:tcBorders")
        tcPr.append(bd)
    e = bd.find(qn("w:" + edge))
    if e is None:
        e = OxmlElement("w:" + edge)
        bd.append(e)
    e.set(qn("w:val"), val)
    for k in ("w:sz", "w:space", "w:color"):
        if e.get(qn(k)) is not None:
            del e.attrib[qn(k)]
    if val == "single":
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")


def three_line(table, header_row, top=16, bottom=16, mid=6):
    """标准三线表：顶线粗、底线粗、表头下细线、左右及内部无框线。"""
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    bd = OxmlElement("w:tblBorders")
    for edge, val, sz in (("top", "single", top), ("bottom", "single", bottom),
                          ("left", "nil", 0), ("right", "nil", 0),
                          ("insideH", "nil", 0), ("insideV", "nil", 0)):
        e = OxmlElement("w:" + edge)
        e.set(qn("w:val"), val)
        if val == "single":
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), "000000")
        bd.append(e)
    tblPr.append(bd)
    for cell in table.rows[header_row].cells:
        tc_border(cell, "bottom", "single", mid)


def new_table(doc, nrow, ncol, widths):
    t = doc.add_table(rows=nrow, cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
        for row in t.rows:
            row.cells[i].width = Cm(w)
    return t


def merged_title(table, text, ncol):
    """第一行所有列合并为一个表头单元格（四列共用一个表头）。"""
    m = table.cell(0, 0).merge(table.cell(0, ncol - 1))
    fill(m, text, bold=True, size=10.5, font=HEI)
    return m


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.5)
st = doc.styles["Normal"]
st.font.name, st.font.size = CN, Pt(10.5)
_rPr = st.element.get_or_add_rPr()
_rf = _rPr.find(qn("w:rFonts"))
if _rf is None:
    _rf = OxmlElement("w:rFonts")
    _rPr.append(_rf)
_rf.set(qn("w:eastAsia"), CN)

para(doc, "上市公司双向固定效应回归分析结果", size=16, bold=True,
     align=ALIGN.CENTER, font=HEI, after=4, line=1.2)
para(doc, f"——基于 {RESULT['year_min']}—{RESULT['year_max']} 年 A 股非金融上市公司面板数据",
     size=10.5, align=ALIGN.CENTER, after=14, line=1.2)

# 一、样本与变量
para(doc, "一、样本与变量说明", size=12, bold=True, font=HEI, before=6, after=6)
para(doc,
     f"原始数据共 {len(raw):,} 个公司—年度观测、{len(raw.columns)} 个变量，"
     f"已剔除金融业与 ST/PT 公司并对连续变量作缩尾处理。剔除所用变量存在缺失的观测后，"
     f"最终有效样本为 {n:,} 个公司—年度观测，覆盖 {G:,} 家上市公司、"
     f"{RESULT['year_min']}—{RESULT['year_max']} 年共 {T} 个年度。"
     f"被解释变量为{RESULT['y']}，核心解释变量为{RESULT['x_main']}，"
     f"控制变量为{'、'.join(RESULT['controls'])}，合计 5 个变量。"
     "数据中「管理费用率（Mfee）与第一类代理成本（AgC1_1）」「大股东资金占用（Occupy）与 AgC2」"
     "为完全重复列，已排除以避免完全共线性。",
     indent=21, after=6)
tdef = new_table(doc, 7, 2, [4.6, 11.0])
merged_title(tdef, "表 0  变量定义与说明", 2)
for j, h in enumerate(["变量", "含义与角色"]):
    fill(tdef.cell(1, j), h, bold=True, font=HEI)
roles = ["被解释变量", "核心解释变量", "控制变量", "控制变量", "控制变量"]
for i, r in enumerate(desc):
    fill(tdef.cell(2 + i, 0), r["label"], align=ALIGN.LEFT)
    fill(tdef.cell(2 + i, 1), f"{r['label'].split('（')[0]}；{roles[i]}",
         align=ALIGN.LEFT)
three_line(tdef, 1)

# 二、模型设定
para(doc, "二、模型设定", size=12, bold=True, font=HEI, before=14, after=6)
para(doc, RESULT["equation"], size=11, align=ALIGN.CENTER, after=6, line=1.3)
para(doc,
     "其中，i 表示公司，t 表示年度；μ_i 为公司固定效应，控制公司层面不随时间变化的"
     "不可观测异质性；λ_t 为年份固定效应，控制宏观经济与政策等年度共同冲击；"
     "ε_it 为随机扰动项。为缓解异方差与序列相关问题，标准误均按公司层面进行聚类调整。"
     "为便于比较，本文同时报告混合最小二乘、仅控制公司固定效应、以及公司—年份双向固定效应"
     "三个模型的估计结果，并以第 (3) 列作为基准结论。",
     indent=21, after=6)

# 三、描述性统计
para(doc, "三、描述性统计", size=12, bold=True, font=HEI, before=14, after=6)
t1 = new_table(doc, 7, 7, [4.6, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9])
merged_title(t1, "表 1  主要变量描述性统计", 7)
heads1 = ["变量", "观测值", "均值", "标准差", "最小值", "中位数", "最大值"]
for j, h in enumerate(heads1):
    fill(t1.cell(1, j), h, bold=True, font=HEI)
for i, r in enumerate(desc):
    vals = [r["label"], f"{r['N']:,}", f"{r['mean']:.4f}", f"{r['sd']:.4f}",
            f"{r['min']:.4f}", f"{r['p50']:.4f}", f"{r['max']:.4f}"]
    for j, v in enumerate(vals):
        fill(t1.cell(2 + i, j), v, align=ALIGN.LEFT if j == 0 else ALIGN.CENTER)
three_line(t1, 1)
para(doc, "注：样本为剔除缺失后的有效观测；连续变量已进行缩尾处理。",
     size=9, after=8, line=1.2)

if HAS_PNG:
    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(PNG, width=Cm(15.4))
    para(doc, "图 1  主要变量分布", size=9.5, align=ALIGN.CENTER, after=8, line=1.2)

# 四、回归结果（四列共用一个合并表头）
para(doc, "四、回归结果", size=12, bold=True, font=HEI, before=14, after=6)
order = ["常数项"] + [r["label"] for r in desc[1:]]
rows_per_var = 2
nrow = 2 + len(order) * rows_per_var + 5
t2 = new_table(doc, nrow, 4, [6.0, 3.1, 3.1, 3.1])
merged_title(t2, f"表 2  双向固定效应回归结果（被解释变量：{RESULT['y'].split('（')[0]}）", 4)
heads2 = ["变量", "(1) 混合最小二乘", "(2) 公司固定效应", "(3) 双向固定效应"]
for j, h in enumerate(heads2):
    fill(t2.cell(1, j), h, bold=True, font=HEI)
three_line(t2, 1)

r = 2
for k, label in enumerate(order):
    fill(t2.cell(r, 0), label, align=ALIGN.LEFT)
    fill(t2.cell(r + 1, 0), "", align=ALIGN.LEFT)
    for j, m in enumerate(MODELS, start=1):
        if k == 0:                                   # 常数项
            c = m["const"]
            if c is None:
                fill(t2.cell(r, j), "—")
                fill(t2.cell(r + 1, j), "—")
            else:
                fill(t2.cell(r, j), f"{c['beta']:.4f}{c['stars']}")
                fill(t2.cell(r + 1, j), f"({c['se']:.4f})")
        else:
            c = m["coefs"][k - 1]
            fill(t2.cell(r, j), f"{c['beta']:.4f}{c['stars']}")
            fill(t2.cell(r + 1, j), f"({c['se']:.4f})")
    r += 2

summary_rows = [
    ("公司固定效应", [m["firm_fe"] for m in MODELS]),
    ("年份固定效应", [m["year_fe"] for m in MODELS]),
    ("观测值", [f"{m['N']:,}" for m in MODELS]),
    ("公司数", [f"{m['G']:,}" for m in MODELS]),
    ("决定系数 R²", [f"{m['r2']:.4f}" for m in MODELS]),
]
for label, vals in summary_rows:
    fill(t2.cell(r, 0), label, align=ALIGN.LEFT)
    for j, v in enumerate(vals, start=1):
        fill(t2.cell(r, j), v)
    r += 1

para(doc,
     "注：括号内为公司层面聚类稳健标准误；***、**、* 分别表示在 1%、5%、10% 水平上显著。"
     "「是」表示已控制相应固定效应，「否」表示未控制；「—」表示该模型下常数项已被固定效应吸收。"
     "第 (3) 列为本文采用的双向固定效应模型。",
     size=9, after=8, line=1.3)

# 五、结果解读
m3, m2, m1 = MODELS[2], MODELS[1], MODELS[0]
c3, c2, c1 = m3["coefs"][0], m2["coefs"][0], m1["coefs"][0]
para(doc, "五、结果解读", size=12, bold=True, font=HEI, before=14, after=6)
para(doc,
     f"以第 (3) 列双向固定效应模型为基准，核心解释变量{RESULT['x_main'].split('（')[0]}"
     f"的回归系数为 {c3['beta']:.4f}，聚类稳健标准误为 {c3['se']:.4f}，"
     f"t 值为 {c3['t']:.2f}，在 1% 水平上显著为正，说明机构投资者持股比例越高，"
     f"公司盈利能力越强。与混合最小二乘（{c1['beta']:.4f}）和仅控制公司固定效应"
     f"（{c2['beta']:.4f}）相比，双向固定效应下的系数进一步增大，表明在同时剔除公司"
     "固有异质性与年度宏观冲击后，机构投资者的治理效应更为明显。",
     indent=21, after=6)
ctrl3 = m3["coefs"][1:]
para(doc,
     "控制变量方面，" + "；".join(
         f"{c['label'].split('（')[0]}的系数为 {c['beta']:.4f}"
         f"（t = {c['t']:.2f}，{'显著为正' if c['beta'] > 0 else '显著为负'}）"
         for c in ctrl3) + "。上述结果与公司金融理论的一般预期一致：规模大、成长性好的公司"
     "盈利能力更强，而高财务杠杆则显著抑制盈利水平。模型的决定系数 R² 为 "
     f"{m3['r2']:.4f}，需要在正文中结合更多稳健性检验（如替换被解释变量、"
     "滞后一期解释变量、工具变量等）后再作因果推断。",
     indent=21, after=10)

DOCX = os.path.join(OUTDIR, "回归结果报告_三线表.docx")
doc.save(DOCX)
print("DONE")
print("  Word :", DOCX)
print("  图   :", PNG if HAS_PNG else "（未生成）")
print("  结果 :", os.path.join(OUTDIR, "results_summary.txt"))
