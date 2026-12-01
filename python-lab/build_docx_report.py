"""将定稿 Markdown 实验报告转换为排版精美的 Word (.docx) 文档。"""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "docs"
MD_PATH = DOCS_DIR / "实验报告_基于贝叶斯网络与决策树的疾病诊断系统.md"
DOCX_PATH = DOCS_DIR / "实验报告_基于贝叶斯网络与决策树的疾病诊断系统.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x24, 0x52, 0x8F)
TEXT_DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x67, 0x7A)
CODE_COLOR = RGBColor(0x1E, 0x29, 0x3B)

SUPERSCRIPT_MAP = str.maketrans("0123456789+-=()nijk", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱʲᵏ")
SUBSCRIPT_MAP = str.maketrans("0123456789+-=()aeijoruvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑᵢⱼₒᵣᵤᵥₓ")


def latex_to_unicode(expr: str) -> str:
    """将常见 LaTeX 数学表达式转换为清晰的 Unicode 数学文本，避免 Word 中残留原始 $ 与反斜杠。"""
    s = expr.strip()
    # \underbrace{A}_{B} -> A (B)
    s = re.sub(r"\\underbrace\{([^{}]+)\}_\{([^{}]+)\}", r"\1 [\2]", s)
    # 嵌套 \frac{a}{b} 从内到外展开
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        if s_new == s:
            break
        s = s_new
    replacements = [
        (r"\text{count}", "count"),
        (r"\text{Values}", "Values"),
        (r"\text{base\_log}", "base_log"),
        (r"\sum", "∑"),
        (r"\prod", "∏"),
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\alpha", "α"),
        (r"\Delta", "Δ"),
        (r"\phi", "φ"),
        (r"\rightarrow", "→"),
        (r"\to", "→"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\in", "∈"),
        (r"\mid", "|"),
        (r"\mathcal{C}", "C"),
        (r"\log_2", "log₂"),
        (r"\log", "log"),
        (r"\qquad", "   "),
        (r"\quad", "  "),
        (r"\_", "_"),
        (r"\dots", "…"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    # 处理上标 ^{...} 与 ^x
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(SUPERSCRIPT_MAP), s)
    s = re.sub(r"\^([0-9A-Za-z\-])", lambda m: m.group(1).translate(SUPERSCRIPT_MAP), s)
    # 处理下标 _{...} 与 _x
    s = re.sub(r"_\{([^{}]+)\}", lambda m: m.group(1) if len(m.group(1)) > 3 or not m.group(1).isalnum() else m.group(1).translate(SUBSCRIPT_MAP), s)
    s = re.sub(r"_([0-9a-z])", lambda m: m.group(1).translate(SUBSCRIPT_MAP), s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_inline_math(text: str) -> str:
    text = re.sub(r"\$\$([^$]+)\$\$", lambda m: "  " + latex_to_unicode(m.group(1)) + "  ", text)
    return re.sub(r"\$([^$]+)\$", lambda m: latex_to_unicode(m.group(1)), text)


def set_run_font(run, font_name="Microsoft YaHei", ascii_font="Calibri", size=10.5, bold=False, italic=False, color=TEXT_DARK):
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run._element.rPr.rFonts.set(qn("w:ascii"), ascii_font)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), ascii_font)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_formatted_runs(p, text: str, base_size=10.5, base_color=TEXT_DARK, base_italic=False):
    """解析行内 Markdown：**粗体**、*斜体*、`代码`、[链接](url) 与 $数学$。"""
    text = clean_inline_math(text)
    # 去掉 Markdown 链接壳，保留清晰文本（若是 URL 则保留）
    def repl_link(m):
        label, url = m.group(1), m.group(2)
        if url.startswith("#"):
            return label
        if label.strip("`") == url:
            return label
        return f"{label} ({url})"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            set_run_font(r, size=base_size, italic=base_italic, color=base_color)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # 处理粗体内部嵌套反引号
            sub_parts = re.split(r"(`[^`]+`)", inner)
            for sp in sub_parts:
                if not sp:
                    continue
                if sp.startswith("`") and sp.endswith("`"):
                    r = p.add_run(sp[1:-1])
                    set_run_font(r, font_name="Consolas", ascii_font="Consolas", size=base_size - 0.5, bold=True, color=NAVY)
                else:
                    r = p.add_run(sp)
                    set_run_font(r, size=base_size, bold=True, italic=base_italic, color=base_color)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, font_name="Consolas", ascii_font="Consolas", size=base_size - 0.5, color=NAVY)
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="EEF2F8"/>')
            r._r.get_or_add_rPr().append(shd)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size=base_size, italic=True, color=base_color)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size=base_size, italic=base_italic, color=base_color)


def set_cell_shading(cell, fill_hex: str):
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def set_cell_margins(cell, top=90, bottom=90, left=130, right=130):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_fields(run_Container_p):
    def append_field(field_name):
        fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
        instr = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_name))
        fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
        fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
        r1 = run_Container_p.add_run()
        set_run_font(r1, size=9, color=MUTED)
        r1._r.append(fld_begin)
        r2 = run_Container_p.add_run()
        set_run_font(r2, size=9, color=MUTED)
        r2._r.append(instr)
        r3 = run_Container_p.add_run()
        set_run_font(r3, size=9, color=MUTED)
        r3._r.append(fld_sep)
        r4 = run_Container_p.add_run("1")
        set_run_font(r4, size=9, color=MUTED)
        r5 = run_Container_p.add_run()
        set_run_font(r5, size=9, color=MUTED)
        r5._r.append(fld_end)

    r_pre = run_Container_p.add_run("第 ")
    set_run_font(r_pre, size=9, color=MUTED)
    append_field("PAGE")
    r_mid = run_Container_p.add_run(" 页 / 共 ")
    set_run_font(r_mid, size=9, color=MUTED)
    append_field("NUMPAGES")
    r_suf = run_Container_p.add_run(" 页")
    set_run_font(r_suf, size=9, color=MUTED)


def add_cover_page(doc: Document):
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)

    # 页眉与页脚（正文页）
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hdr.add_run("人工智能导论（第 4 章：知识表达与推理）实验报告  |  基于贝叶斯网络与 ID3 决策树的疾病诊断系统")
    set_run_font(rh, size=8.5, color=MUTED)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/></w:pBdr>')
    hdr._p.get_or_add_pPr().append(pBdr)

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rf_left = ftr.add_run("GitHub: luxiaoyu7548/ddxplus-kr-bayesian-tree-diagnosis    ·    ")
    set_run_font(rf_left, size=8.5, color=MUTED)
    add_page_number_fields(ftr)

    # 封面排版
    p_top = doc.add_paragraph()
    p_top.paragraph_format.space_before = Pt(36)
    p_top.paragraph_format.space_after = Pt(12)
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_tag = p_top.add_run("人工智能导论课程实验报告  ·  第 4 章：知识表达与推理")
    set_run_font(r_tag, size=12, bold=True, color=BLUE)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(14)
    p_title.paragraph_format.line_spacing = 1.25
    r_title = p_title.add_run("基于贝叶斯网络与 ID3 决策树的\n疾病辅助诊断知识表达系统")
    set_run_font(r_title, size=24, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(34)
    r_sub = p_sub.add_run("从课程 5 疾病呼吸系统子集到完整 DDXPlus（49 种疾病 · 102 万病例）的知识推导与实证研究")
    set_run_font(r_sub, size=12, color=MUTED)

    # 封面元信息表格
    meta_rows = [
        ("参考教程与交互台", "https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html\nhttps://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html"),
        ("GitHub 私有仓库", "https://github.com/luxiaoyu7548/ddxplus-kr-bayesian-tree-diagnosis"),
        ("实验数据集规模", "1) 课程子集 data/ddxplus.js：5 疾病 × 16 特征（4,000 训练 / 1,000 测试）\n2) 完整 DDXPlus：49 疾病 × 208 特征（1,025,602 训练 / 4,836 均衡测试）"),
        ("跨界新病例推导", "full-test-0（胃食管反流病 GERD，49 岁女，主诉咳嗽）\nfull-test-7（自发性气胸，97 岁男，主诉静息胸痛）"),
        ("核心实验指标", "5 疾病子集：BN 97.80% ｜ 预剪枝 ID3 85.80% ｜ 未预剪枝 ID3 96.50%\n49 疾病全集：BN Top-1 99.09% (Top-3 100.00%) ｜ 13 项自动化单测全通过"),
    ]
    tbl = doc.add_table(rows=len(meta_rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    for idx, (k, v) in enumerate(meta_rows):
        row = tbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(1.85)
        c1.width = Inches(4.65)
        set_cell_shading(c0, "EEF2FA")
        set_cell_shading(c1, "FFFFFF" if idx % 2 == 0 else "F8FAFC")
        set_cell_margins(c0, 110, 110, 140, 140)
        set_cell_margins(c1, 110, 110, 140, 140)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k)
        set_run_font(r0, size=10, bold=True, color=NAVY)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.line_spacing = 1.25
        r1 = p1.add_run(v)
        set_run_font(r1, size=9.8, color=TEXT_DARK)

    # 教学免责声明框
    p_warn = doc.add_paragraph()
    p_warn.paragraph_format.space_before = Pt(30)
    p_warn.paragraph_format.space_after = Pt(12)
    p_warn.paragraph_format.left_indent = Inches(0.2)
    p_warn.paragraph_format.right_indent = Inches(0.2)
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="10" w:color="D97706"/>'
        f'</w:pBdr>'
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="FFFBEB"/>')
    p_warn._p.get_or_add_pPr().append(pBdr)
    p_warn._p.get_or_add_pPr().append(shd)
    r_w = p_warn.add_run("教学免责声明：本实验报告与随附代码库中的所有统计模型、概率计算结果与病例推导分析仅用于人工智能知识表达与概率推理算法教学研究，不构成任何医学诊断建议或临床决策依据。")
    set_run_font(r_w, size=9.5, bold=False, color=RGBColor(0x92, 0x40, 0x0E))

    doc.add_page_break()


def add_heading(doc: Document, level: int, text: str):
    text = clean_inline_math(text).replace("`", "")
    style_name = f"Heading {min(level, 4)}"
    p = doc.add_paragraph(style=style_name)
    p.paragraph_format.keep_with_next = True
    sizes = {1: 18, 2: 14.5, 3: 12, 4: 11}
    colors = {1: NAVY, 2: NAVY, 3: BLUE, 4: TEXT_DARK}
    p.paragraph_format.space_before = Pt(16 if level <= 2 else 11)
    p.paragraph_format.space_after = Pt(6 if level <= 2 else 4)
    p.text = ""
    r = p.add_run(text)
    set_run_font(r, size=sizes.get(level, 11), bold=True, color=colors.get(level, TEXT_DARK))
    if level == 2:
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="3" w:color="CBD5E1"/></w:pBdr>')
        p._p.get_or_add_pPr().append(pBdr)
    return p


def add_blockquote(doc: Document, lines: list[str]):
    content = " ".join(l.lstrip("> ").strip() for l in lines if l.strip())
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.35
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:left w:val="single" w:sz="16" w:space="8" w:color="24528F"/></w:pBdr>')
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>')
    p._p.get_or_add_pPr().append(pBdr)
    p._p.get_or_add_pPr().append(shd)
    add_formatted_runs(p, content, base_size=9.8, base_color=TEXT_DARK)


def add_code_block(doc: Document, lines: list[str]):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.15)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.18
    p.paragraph_format.keep_together = True
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
        f'<w:left w:val="single" w:sz="12" w:space="8" w:color="64748B"/>'
        f'<w:right w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
        f'</w:pBdr>'
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
    p._p.get_or_add_pPr().append(pBdr)
    p._p.get_or_add_pPr().append(shd)
    r = p.add_run("\n".join(lines))
    set_run_font(r, font_name="Consolas", ascii_font="Consolas", size=8.8, color=CODE_COLOR)


def add_math_block(doc: Document, lines: list[str]):
    expr = " ".join(l.strip() for l in lines)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
    p._p.get_or_add_pPr().append(shd)
    r = p.add_run(latex_to_unicode(expr))
    set_run_font(r, font_name="Cambria Math", ascii_font="Cambria Math", size=10.5, italic=True, color=NAVY)


def add_markdown_table(doc: Document, lines: list[str]):
    def parse_row(line: str) -> list[str]:
        parts = line.strip().strip("|").split("|")
        return [c.strip() for c in parts]

    headers = parse_row(lines[0])
    aligns = parse_row(lines[1])
    rows = [parse_row(l) for l in lines[2:]]
    ncols = len(headers)

    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # 表头
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, 90, 90, 110, 110)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        if j < len(aligns) and aligns[j].startswith(":") and aligns[j].endswith(":"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_formatted_runs(p, htext, base_size=9.5, base_color=RGBColor(0xFF, 0xFF, 0xFF))
        for r in p.runs:
            r.bold = True

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        bg = "FFFFFF" if i % 2 == 0 else "F4F7FC"
        for j in range(ncols):
            val = row_vals[j] if j < len(row_vals) else ""
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, bg)
            set_cell_margins(cell, 80, 80, 110, 110)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.2
            if j < len(aligns) and aligns[j].startswith(":") and aligns[j].endswith(":"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(p, val, base_size=9.2, base_color=TEXT_DARK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_image_with_caption(doc: Document, img_rel: str, alt: str, caption: str | None):
    img_path = (MD_PATH.parent / img_rel).resolve()
    if not img_path.exists():
        raise FileNotFoundError(f"找不到报告引用图片：{img_path}")
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    max_w_in = 6.0
    max_h_in = 7.4
    ratio = w_px / h_px
    width_in = max_w_in
    height_in = width_in / ratio
    if height_in > max_h_in:
        height_in = max_h_in
        width_in = height_in * ratio

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in), height=Inches(height_in))

    cap_text = caption if caption else alt
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    add_formatted_runs(p_cap, cap_text, base_size=9.2, base_color=MUTED, base_italic=True)


def convert_markdown_to_docx():
    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    doc = Document()

    # 配置默认 Normal 样式
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = TEXT_DARK

    add_cover_page(doc)

    i = 0
    # 跳过封面已展示的顶级标题和前 4 行元数据
    if lines and lines[0].startswith("# "):
        i += 1
        while i < len(lines) and (lines[i].startswith(">") or not lines[i].strip()):
            i += 1

    in_toc = False
    toc_first_chapter_seen = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            if in_toc:
                in_toc = False
                doc.add_page_break()
            i += 1
            continue

        # 标题
        m_hdr = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m_hdr:
            lvl = len(m_hdr.group(1))
            htext = m_hdr.group(2).strip()
            if htext == "目录":
                in_toc = True
                add_heading(doc, 2, "目 录")
            else:
                in_toc = False
                if lvl == 2 and htext.startswith("第 ") and toc_first_chapter_seen:
                    pass
                if lvl == 2 and htext.startswith("第 "):
                    toc_first_chapter_seen = True
                add_heading(doc, lvl, htext)
            i += 1
            continue

        # 代码块
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            add_code_block(doc, code_lines)
            i += 1
            continue

        # 块级公式 $$ ... $$
        if stripped.startswith("$$"):
            math_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                math_lines.append(stripped[2:-2])
                i += 1
            else:
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                i += 1
            add_math_block(doc, math_lines)
            continue

        # 引用块
        if stripped.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i])
                i += 1
            add_blockquote(doc, q_lines)
            continue

        # 表格
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            add_markdown_table(doc, t_lines)
            continue

        # 图片 + 紧随图注
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt, rel = m_img.group(1), m_img.group(2)
            caption = None
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt.startswith("*") and nxt.endswith("*") and not nxt.startswith("**"):
                    caption = nxt[1:-1]
                    i += 1
            add_image_with_caption(doc, rel, alt, caption)
            i += 1
            continue

        # 目录列表或普通无序列表
        m_ul = re.match(r"^(\s*)-\s+(.+)$", line)
        if m_ul:
            indent_spaces = len(m_ul.group(1))
            content = m_ul.group(2).strip()
            p = doc.add_paragraph()
            level_indent = indent_spaces // 2
            p.paragraph_format.left_indent = Inches(0.25 + level_indent * 0.22)
            p.paragraph_format.first_line_indent = Inches(-0.15)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5 if in_toc else 3.5)
            p.paragraph_format.line_spacing = 1.32
            bullet_char = "•  " if level_indent == 0 else "◦  "
            rb = p.add_run(bullet_char)
            set_run_font(rb, size=10, bold=True, color=BLUE)
            add_formatted_runs(p, content, base_size=10 if in_toc else 10.2, base_color=TEXT_DARK)
            i += 1
            continue

        # 有序列表（含多行续写，遇到子列表或块级公式时停止合并）
        m_ol = re.match(r"^(\s*)(\d+\.)\s+(.+)$", line)
        if m_ol:
            indent_spaces = len(m_ol.group(1))
            num_label = m_ol.group(2)
            parts = [m_ol.group(3).strip()]
            while (
                i + 1 < len(lines)
                and lines[i + 1].startswith("  ")
                and not re.match(r"^\s*(?:[-*\d]|\$\$)", lines[i + 1])
            ):
                i += 1
                parts.append(lines[i].strip())
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28 + (indent_spaces // 2) * 0.2)
            p.paragraph_format.first_line_indent = Inches(-0.2)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.38
            rn = p.add_run(num_label + " ")
            set_run_font(rn, size=10.2, bold=True, color=NAVY)
            add_formatted_runs(p, " ".join(parts), base_size=10.2, base_color=TEXT_DARK)
            i += 1
            continue

        # 普通段落（合并连续文本行）
        para_parts = [stripped]
        while (
            i + 1 < len(lines)
            and lines[i + 1].strip()
            and not re.match(r"^(#{1,4}\s|```|\$\$|>|\||!\[|\s*[-*]\s|\s*\d+\.\s|---$)", lines[i + 1].strip())
        ):
            i += 1
            para_parts.append(lines[i].strip())
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.42
        add_formatted_runs(p, " ".join(para_parts), base_size=10.5, base_color=TEXT_DARK)
        i += 1

    doc.save(DOCX_PATH)
    print(f"Saved Word document: {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    convert_markdown_to_docx()
