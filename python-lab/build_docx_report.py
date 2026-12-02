"""将定稿 Markdown 实验报告转换为排版精美的 Word (.docx) 文档（支持 Pandoc 原生 OMML 公式与自适应表宽）。"""
import copy
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from lxml import etree
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "docs"
MD_PATH = DOCS_DIR / "实验报告_基于贝叶斯网络与决策树的疾病诊断系统.md"
DOCX_PATH = DOCS_DIR / "实验报告_基于贝叶斯网络与决策树的疾病诊断系统.docx"

BLACK = RGBColor(0x00, 0x00, 0x00)
TEXT_DARK = RGBColor(0x11, 0x11, 0x11)
MUTED = RGBColor(0x55, 0x55, 0x55)
CODE_COLOR = RGBColor(0x1A, 0x1A, 0x1A)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

SUPERSCRIPT_MAP = str.maketrans(
    "0123456789+-=()abcdefghijklmnoprstuvwxyz",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ",
)
SUBSCRIPT_MAP = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx",
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
)


def _find_balanced_brace(text: str, start: int) -> int:
    """给定 text[start] == '{'，返回匹配的 '}' 下标；找不到返回 -1。"""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _replace_two_arg_cmd(text: str, cmd: str, fmt_fn) -> str:
    """支持任意嵌套大括号的双参数 LaTeX 命令替换（如 \\frac、\\underbrace）。"""
    out = []
    i = 0
    while i < len(text):
        if text.startswith(cmd, i):
            j = i + len(cmd)
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] == "{":
                end1 = _find_balanced_brace(text, j)
                if end1 != -1:
                    arg1 = text[j + 1 : end1]
                    k = end1 + 1
                    # \underbrace{A}_{B} 中间带 '_'
                    if cmd == r"\underbrace":
                        while k < len(text) and text[k].isspace():
                            k += 1
                        if k < len(text) and text[k] == "_":
                            k += 1
                    while k < len(text) and text[k].isspace():
                        k += 1
                    if k < len(text) and text[k] == "{":
                        end2 = _find_balanced_brace(text, k)
                        if end2 != -1:
                            arg2 = text[k + 1 : end2]
                            out.append(fmt_fn(arg1, arg2))
                            i = end2 + 1
                            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def latex_to_unicode(expr: str) -> str:
    """平衡括号递归 LaTeX→Unicode 数学转换（作为 Pandoc OMML 不可用时的兜底与标题转换）。"""
    s = expr.strip()
    # 先保护转义花括号、下划线和百分号
    s = s.replace(r"\{", "\uE001").replace(r"\}", "\uE002").replace(r"\_", "\uE003").replace(r"\%", "%")
    # 递归展开 \underbrace 与 \frac（支持任意嵌套 \text / \sum）
    for _ in range(6):
        s_new = _replace_two_arg_cmd(s, r"\underbrace", lambda a, b: f"{a} [{b}]")
        s_new = _replace_two_arg_cmd(s_new, r"\frac", lambda a, b: f"({a}) / ({b})")
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    replacements = [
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
        (r"\dots", "…"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    # 上标 ^{...} 与 ^x
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(SUPERSCRIPT_MAP), s)
    s = re.sub(r"\^([0-9A-Za-z\-])", lambda m: m.group(1).translate(SUPERSCRIPT_MAP), s)
    # 下标 _{...} 与 _x
    def _sub_repl(m):
        inner = m.group(1)
        if len(inner) <= 3 and all(ch in "0123456789+-=()aehijklmnoprstuvx" for ch in inner):
            return inner.translate(SUBSCRIPT_MAP)
        return f"_{inner}"

    s = re.sub(r"_\{([^{}]+)\}", _sub_repl, s)
    s = re.sub(r"_([0-9a-z])", lambda m: m.group(1).translate(SUBSCRIPT_MAP), s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\uE001", "{").replace("\uE002", "}").replace("\uE003", "_")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_code_spans(line: str) -> str:
    return re.sub(r"`[^`]+`", "", line)


def build_omml_cache(md_text: str) -> tuple[dict[str, etree._Element], dict[str, etree._Element]]:
    """使用 Pandoc 一次性批量将全部 LaTeX 公式转换为原生 Word OMML XML 元素。"""
    if not shutil.which("pandoc"):
        return {}, {}

    lines = md_text.splitlines()
    in_code = False
    cleaned = []
    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if not in_code:
            cleaned.append(line)
    text_no_code = "\n".join(cleaned)

    block_exprs = sorted({m.group(1).strip() for m in re.finditer(r"\$\$([^$]+)\$\$", text_no_code)})
    text_no_block = re.sub(r"\$\$([^$]+)\$\$", "", text_no_code)
    text_no_inline_code = "\n".join(_strip_code_spans(l) for l in text_no_block.splitlines())
    inline_exprs = sorted(
        {
            m.group(1).strip()
            for m in re.finditer(r"\$([^$\n]+)\$", text_no_inline_code)
            if m.group(1).strip() != r"\rightarrow"
        }
    )

    if not block_exprs and not inline_exprs:
        return {}, {}

    md_chunks = []
    for i, expr in enumerate(block_exprs):
        md_chunks.append(f"BLK_{i}\n\n$${expr}$$\n")
    for i, expr in enumerate(inline_exprs):
        md_chunks.append(f"INL_{i} ${expr}$\n")

    with tempfile.TemporaryDirectory() as td:
        p_md = Path(td) / "equations.md"
        p_docx = Path(td) / "equations.docx"
        p_md.write_text("\n".join(md_chunks), encoding="utf-8")
        proc = subprocess.run(["pandoc", str(p_md), "-o", str(p_docx)], capture_output=True, text=True)
        if proc.returncode != 0 or not p_docx.exists():
            return {}, {}
        with zipfile.ZipFile(p_docx) as z:
            root = etree.fromstring(z.read("word/document.xml"))

    ns = {"w": W_NS, "m": M_NS}
    paras = root.findall(".//w:body/w:p", ns)
    block_cache: dict[str, etree._Element] = {}
    inline_cache: dict[str, etree._Element] = {}

    for idx, p in enumerate(paras):
        txt = "".join(p.itertext()).strip()
        if txt.startswith("BLK_"):
            eq_idx = int(txt[4:])
            if idx + 1 < len(paras):
                omath_para = paras[idx + 1].find("m:oMathPara", ns)
                if omath_para is not None:
                    block_cache[block_exprs[eq_idx]] = omath_para
        elif txt.startswith("INL_"):
            eq_idx = int(txt.split()[0][4:])
            omath = p.find("m:oMath", ns)
            if omath is not None:
                inline_cache[inline_exprs[eq_idx]] = omath

    return block_cache, inline_cache


def _style_omml_element(elem: etree._Element, size_pt: float, color: RGBColor | None, bold: bool = False):
    """为克隆后的 OMML 元素内每个数学 run 注入字体大小与颜色（确保深色表头内白字可见）。"""
    sz_val = str(int(round(size_pt * 2)))
    color_hex = str(color) if color is not None else None
    for mr in elem.findall(f".//{{{M_NS}}}r"):
        w_rPr = mr.find(f"{{{W_NS}}}rPr")
        if w_rPr is None:
            w_rPr = etree.SubElement(mr, f"{{{W_NS}}}rPr")
        if bold and w_rPr.find(f"{{{W_NS}}}b") is None:
            etree.SubElement(w_rPr, f"{{{W_NS}}}b")
        if color_hex is not None:
            c_el = w_rPr.find(f"{{{W_NS}}}color")
            if c_el is None:
                c_el = etree.SubElement(w_rPr, f"{{{W_NS}}}color")
            c_el.set(f"{{{W_NS}}}val", color_hex)
        for tag in ("sz", "szCs"):
            s_el = w_rPr.find(f"{{{W_NS}}}{tag}")
            if s_el is None:
                s_el = etree.SubElement(w_rPr, f"{{{W_NS}}}{tag}")
            s_el.set(f"{{{W_NS}}}val", sz_val)


def clean_inline_math(text: str) -> str:
    text = re.sub(r"\$\$([^$]+)\$\$", lambda m: "  " + latex_to_unicode(m.group(1)) + "  ", text)
    return re.sub(r"\$([^$]+)\$", lambda m: latex_to_unicode(m.group(1)), text)


def set_run_font(run, font_name="SimSun", ascii_font="Times New Roman", size=12, bold=False, italic=False, color=TEXT_DARK):
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run._element.rPr.rFonts.set(qn("w:ascii"), ascii_font)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), ascii_font)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_formatted_runs(
    p,
    text: str,
    base_size=12,
    base_color=TEXT_DARK,
    base_italic=False,
    base_bold=False,
    omml_inline: dict[str, etree._Element] | None = None,
):
    """解析行内 Markdown：`代码`、$数学$（支持 OMML）、**粗体**、*斜体*、[链接](url)。"""
    def repl_link(m):
        label, url = m.group(1), m.group(2)
        if url.startswith("#"):
            return label
        if label.strip("`") == url:
            return label
        return f"{label} ({url})"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 先匹配 `code` 和 $math$，避免内部下划线/星号触发斜体
    token_re = re.compile(r"(`[^`]+`|\$[^$\n]+\$|\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            set_run_font(r, size=base_size, bold=base_bold, italic=base_italic, color=base_color)
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, font_name="Consolas", ascii_font="Consolas", size=max(base_size - 1.0, 8.5), bold=base_bold, color=base_color)
        elif tok.startswith("$") and tok.endswith("$"):
            expr = tok[1:-1].strip()
            if expr == r"\rightarrow":
                r = p.add_run("→")
                set_run_font(r, size=base_size, bold=base_bold, italic=base_italic, color=base_color)
            elif omml_inline and expr in omml_inline:
                elem = copy.deepcopy(omml_inline[expr])
                _style_omml_element(elem, base_size, base_color, bold=base_bold)
                p._p.append(elem)
            else:
                r = p.add_run(latex_to_unicode(expr))
                set_run_font(r, size=base_size, bold=base_bold, italic=base_italic, color=base_color)
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            add_formatted_runs(
                p,
                inner,
                base_size=base_size,
                base_color=base_color,
                base_italic=base_italic,
                base_bold=True,
                omml_inline=omml_inline,
            )
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            add_formatted_runs(
                p,
                inner,
                base_size=base_size,
                base_color=base_color,
                base_italic=True,
                base_bold=base_bold,
                omml_inline=omml_inline,
            )
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size=base_size, bold=base_bold, italic=base_italic, color=base_color)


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


def set_table_borders(table, border_color="DDDDDD"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_field(p, instr_text: str, placeholder: str = "1", size=9, bold=False, color=MUTED):
    """向段落追加 Word 域代码（如 PAGE、NUMPAGES、PAGEREF）。"""
    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), instr_text))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    for node in (fld_begin, instr, fld_sep):
        r = p.add_run()
        set_run_font(r, size=size, bold=bold, color=color)
        r._r.append(node)
    r_val = p.add_run(placeholder)
    set_run_font(r_val, size=size, bold=bold, color=color)
    r_end = p.add_run()
    set_run_font(r_end, size=size, bold=bold, color=color)
    r_end._r.append(fld_end)


def add_page_number_fields(run_Container_p):
    r_pre = run_Container_p.add_run("第 ")
    set_run_font(r_pre, size=9, color=MUTED)
    add_field(run_Container_p, "PAGE", placeholder="1", size=9, color=MUTED)
    r_mid = run_Container_p.add_run(" 页 / 共 ")
    set_run_font(r_mid, size=9, color=MUTED)
    add_field(run_Container_p, "NUMPAGES", placeholder="1", size=9, color=MUTED)
    r_suf = run_Container_p.add_run(" 页")
    set_run_font(r_suf, size=9, color=MUTED)


def add_bookmark(p, bm_id: int, bm_name: str):
    """在段落内包裹书签起止节点，供目录 PAGEREF 精准引用页码。"""
    bm_start = parse_xml(f'<w:bookmarkStart {nsdecls("w")} w:id="{bm_id}" w:name="{bm_name}"/>')
    bm_end = parse_xml(f'<w:bookmarkEnd {nsdecls("w")} w:id="{bm_id}"/>')
    p._p.insert(1 if p._p.pPr is not None else 0, bm_start)
    p._p.append(bm_end)


def add_cover_page(doc: Document):
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)

    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hdr.add_run("人工智能导论（第 4 章：知识表达与推理）实验报告  |  基于贝叶斯网络与 ID3 决策树的疾病诊断系统")
    set_run_font(rh, size=8.5, color=MUTED)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="4" w:color="CCCCCC"/></w:pBdr>')
    hdr._p.get_or_add_pPr().append(pBdr)

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_fields(ftr)

    p_top = doc.add_paragraph()
    p_top.paragraph_format.space_before = Pt(36)
    p_top.paragraph_format.space_after = Pt(12)
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_tag = p_top.add_run("人工智能导论课程实验报告  ·  第 4 章：知识表达与推理")
    set_run_font(r_tag, font_name="SimHei", ascii_font="SimHei", size=14, bold=False, color=MUTED)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(14)
    p_title.paragraph_format.line_spacing = 1.35
    r_title = p_title.add_run("基于贝叶斯网络与 ID3 决策树的\n疾病辅助诊断知识表达系统")
    set_run_font(r_title, font_name="SimHei", ascii_font="SimHei", size=22, bold=True, color=BLACK)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(34)
    r_sub = p_sub.add_run("从课程 5 疾病呼吸系统子集到完整 DDXPlus（49 种疾病 · 102 万病例）的知识推导与实证研究")
    set_run_font(r_sub, size=12, color=MUTED)

    meta_rows = [
        ("参考教程与交互台", "https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html\nhttps://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html"),
        ("GitHub 仓库", "https://github.com/luxiaoyu7548/ddxplus-kr-bayesian-tree-diagnosis"),
        ("实验数据集规模", "1) 课程子集 data/ddxplus.js：5 疾病 × 16 特征（4,000 训练 / 1,000 测试）\n2) 完整 DDXPlus：49 疾病 × 208 特征（1,025,602 训练 / 4,836 均衡测试）"),
        ("跨界新病例推导", "full-test-0（胃食管反流病 GERD，49 岁女，主诉咳嗽）\nfull-test-7（自发性气胸，97 岁男，主诉静息胸痛）"),
        ("核心实验指标", "5 疾病子集：BN 97.80% ｜ 预剪枝 ID3 85.80% ｜ 未预剪枝 ID3 96.50%\n49 疾病全集：BN Top-1 99.09% (Top-3 100.00%) ｜ 14 项自动化单测全通过"),
    ]
    tbl = doc.add_table(rows=len(meta_rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)
    for idx, (k, v) in enumerate(meta_rows):
        row = tbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(1.85)
        c1.width = Inches(4.61)
        set_cell_shading(c0, "F5F5F5")
        set_cell_shading(c1, "FFFFFF")
        set_cell_margins(c0, 110, 110, 140, 140)
        set_cell_margins(c1, 110, 110, 140, 140)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k)
        set_run_font(r0, size=10, bold=True, color=BLACK)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.line_spacing = 1.25
        r1 = p1.add_run(v)
        set_run_font(r1, size=9.8, color=TEXT_DARK)

    p_warn = doc.add_paragraph()
    p_warn.paragraph_format.space_before = Pt(30)
    p_warn.paragraph_format.space_after = Pt(12)
    p_warn.paragraph_format.left_indent = Inches(0.2)
    p_warn.paragraph_format.right_indent = Inches(0.2)
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="12" w:space="10" w:color="666666"/>'
        f'</w:pBdr>'
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F7F7F7"/>')
    p_warn._p.get_or_add_pPr().append(pBdr)
    p_warn._p.get_or_add_pPr().append(shd)
    r_w = p_warn.add_run("教学免责声明：本实验报告与随附代码库中的所有统计模型、概率计算结果与病例推导分析仅用于人工智能知识表达与概率推理算法教学研究，不构成任何医学诊断建议或临床决策依据。")
    set_run_font(r_w, size=9.5, bold=False, color=TEXT_DARK)

    doc.add_page_break()


def add_heading(doc: Document, level: int, text: str, bookmark: tuple[int, str] | None = None):
    text = clean_inline_math(text).replace("`", "")
    style_name = f"Heading {min(level, 4)}"
    p = doc.add_paragraph(style=style_name)
    p.paragraph_format.space_before = Pt(14 if level <= 2 else 10)
    p.paragraph_format.space_after = Pt(6 if level <= 2 else 4)
    p.paragraph_format.line_spacing = 1.5
    p.text = ""
    r = p.add_run(text)
    # 标题统一使用黑体四号（14 pt）
    set_run_font(r, font_name="SimHei", ascii_font="SimHei", size=14, bold=True, color=BLACK)
    if level == 2:
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="3" w:color="CCCCCC"/></w:pBdr>')
        p._p.get_or_add_pPr().append(pBdr)
    if bookmark is not None:
        add_bookmark(p, bookmark[0], bookmark[1])
    return p


def add_toc_entry(doc: Document, level_indent: int, raw_item: str, bm_name: str | None, omml_inline=None):
    """生成“标题 ............. 页码”版式的目录行（无项目符号，右对齐点状引导线）。"""
    m_link = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", raw_item.strip())
    label = m_link.group(1) if m_link else raw_item.strip()
    is_chapter = level_indent == 0

    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.0 if is_chapter else 0.28)
    p.paragraph_format.space_before = Pt(2 if is_chapter else 0.5)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.5
    # 版心宽度 = 8.27 in - 2 * 2.3 cm ≈ 6.46 in
    p.paragraph_format.tab_stops.add_tab_stop(Inches(6.46), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    add_formatted_runs(p, label, base_size=12, base_color=TEXT_DARK, base_bold=is_chapter, omml_inline=omml_inline)
    rt = p.add_run("\t")
    set_run_font(rt, size=12, bold=is_chapter, color=TEXT_DARK)
    if bm_name:
        add_field(p, f"PAGEREF {bm_name} \\h", placeholder="1", size=12, bold=is_chapter, color=TEXT_DARK)
    else:
        rp = p.add_run("1")
        set_run_font(rp, size=12, bold=is_chapter, color=TEXT_DARK)


def update_docx_fields_via_word(docx_path: Path):
    """若本机安装了 Microsoft Word，则自动重分页并刷新全部目录页码与总页数域。"""
    ps_script = f"""
$path = '{str(docx_path.resolve()).replace("'", "''")}'
try {{
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($path)
    $doc.Repaginate()
    $null = $doc.Fields.Update()
    foreach ($sec in $doc.Sections) {{
        foreach ($ftr in $sec.Footers) {{
            $null = $ftr.Range.Fields.Update()
        }}
    }}
    $doc.Save()
    $doc.Close()
    $word.Quit()
    Write-Output "WORD_FIELDS_UPDATED"
}} catch {{
    Write-Output ("WORD_COM_SKIPPED: " + $_.Exception.Message)
    if ($word) {{ try {{ $word.Quit() }} catch {{}} }}
}}
"""
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.strip():
            print(line.strip())


def set_first_line_indent(p, chars: int = 2, pt_val: float = 24.0):
    """设置标准中文段首缩进（默认首行缩进 2 字符 / 24 pt）。"""
    p.paragraph_format.first_line_indent = Pt(pt_val)
    pPr = p._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:firstLineChars"), str(chars * 100))
    ind.set(qn("w:firstLine"), str(int(round(pt_val * 20))))


def add_blockquote(doc: Document, lines: list[str], omml_inline=None):
    content = " ".join(l.lstrip("> ").strip() for l in lines if l.strip())
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.5
    set_first_line_indent(p)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:left w:val="single" w:sz="12" w:space="8" w:color="888888"/></w:pBdr>')
    p._p.get_or_add_pPr().append(pBdr)
    add_formatted_runs(p, content, base_size=12, base_color=TEXT_DARK, omml_inline=omml_inline)


def add_code_block(doc: Document, lines: list[str]):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.15)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.18
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="4" w:color="D4D4D4"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="4" w:color="D4D4D4"/>'
        f'<w:left w:val="single" w:sz="8" w:space="8" w:color="888888"/>'
        f'<w:right w:val="single" w:sz="4" w:space="4" w:color="D4D4D4"/>'
        f'</w:pBdr>'
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F7F7F7"/>')
    p._p.get_or_add_pPr().append(pBdr)
    p._p.get_or_add_pPr().append(shd)
    r = p.add_run("\n".join(lines))
    set_run_font(r, font_name="Consolas", ascii_font="Consolas", size=8.8, color=CODE_COLOR)


def add_math_block(doc: Document, lines: list[str], omml_block=None, left_indent_in: float = 0.0):
    expr = " ".join(l.strip() for l in lines).strip()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    if left_indent_in > 0:
        p.paragraph_format.left_indent = Inches(left_indent_in)
    if omml_block and expr in omml_block:
        elem = copy.deepcopy(omml_block[expr])
        _style_omml_element(elem, 12, BLACK, bold=False)
        p._p.append(elem)
    else:
        r = p.add_run(latex_to_unicode(expr))
        set_run_font(r, font_name="Cambria Math", ascii_font="Cambria Math", size=12, italic=True, color=BLACK)


def _display_width(text: str) -> int:
    clean = re.sub(r"\*\*|`|\$[^$]+\$", "", text)
    w = 0
    for ch in clean:
        w += 2 if ord(ch) > 127 else 1
    return max(w, 4)


def add_markdown_table(doc: Document, lines: list[str], omml_inline=None):
    def parse_row(line: str) -> list[str]:
        parts = line.strip().strip("|").split("|")
        return [c.strip() for c in parts]

    headers = parse_row(lines[0])
    aligns = parse_row(lines[1])
    rows = [parse_row(l) for l in lines[2:]]
    ncols = len(headers)

    # 基于内容显示长度计算自适应比例列宽（总可用宽度 6.46 英寸）
    total_width_in = 6.46
    col_scores = []
    for j in range(ncols):
        hw = _display_width(headers[j])
        cell_ws = [_display_width(r[j]) for r in rows if j < len(r)]
        avg_w = sum(cell_ws) / len(cell_ws) if cell_ws else hw
        max_w = max(cell_ws, default=hw)
        score = max(hw * 0.9, min(max_w, avg_w * 1.45 + 3))
        col_scores.append(max(score, 6.0))

    raw_fracs = [s / sum(col_scores) for s in col_scores]
    min_w = 0.62 if ncols >= 5 else 0.90
    widths_in = [max(min_w, f * total_width_in) for f in raw_fracs]
    scale = total_width_in / sum(widths_in)
    widths_in = [w * scale for w in widths_in]

    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(round(total_width_in * 1440))}" w:type="dxa"/>'))

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(widths_in[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "F2F2F2")
        set_cell_margins(cell, 90, 90, 100, 100)
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            f'</w:tcBorders>'
        )
        cell._tc.get_or_add_tcPr().append(tcBorders)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        if j < len(aligns) and aligns[j].startswith(":") and aligns[j].endswith(":"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_formatted_runs(p, htext, base_size=9.3, base_color=BLACK, base_bold=True, omml_inline=omml_inline)

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j in range(ncols):
            val = row_vals[j] if j < len(row_vals) else ""
            cell = row.cells[j]
            cell.width = Inches(widths_in[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, 80, 80, 100, 100)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.2
            if j < len(aligns) and aligns[j].startswith(":") and aligns[j].endswith(":"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(p, val, base_size=9.1, base_color=TEXT_DARK, omml_inline=omml_inline)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_image_with_caption(doc: Document, img_rel: str, alt: str, caption: str | None, omml_inline=None):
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
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in), height=Inches(height_in))

    cap_text = caption if caption else alt
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    add_formatted_runs(p_cap, cap_text, base_size=9.2, base_color=MUTED, base_italic=True, omml_inline=omml_inline)


def convert_markdown_to_docx():
    md_text = MD_PATH.read_text(encoding="utf-8")
    omml_block, omml_inline = build_omml_cache(md_text)
    lines = md_text.splitlines()
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.font.color.rgb = TEXT_DARK
    normal.paragraph_format.line_spacing = 1.5

    # 清除内置样式中默认附带的 keepNext / keepLines（避免 Word 在段落左侧显示小黑方块标记）
    for st in doc.styles:
        pPr = st._element.find(qn("w:pPr"))
        if pPr is not None:
            for tag in ("w:keepNext", "w:keepLines"):
                el = pPr.find(qn(tag))
                if el is not None:
                    pPr.remove(el)
        if st.name.startswith("Heading"):
            st.font.name = "SimHei"
            rPr = st._element.get_or_add_rPr()
            rFonts = rPr.get_or_add_rFonts()
            rFonts.set(qn("w:eastAsia"), "SimHei")
            rFonts.set(qn("w:ascii"), "SimHei")
            rFonts.set(qn("w:hAnsi"), "SimHei")
            st.font.size = Pt(14)
            st.font.bold = True
            st.font.color.rgb = BLACK

    add_cover_page(doc)

    # 预扫描所有正文标题并分配唯一书签，供目录页 PAGEREF 引用
    heading_bookmarks: dict[str, tuple[int, str]] = {}
    in_code_scan = False
    bm_counter = 1
    for line in lines:
        s = line.strip()
        if s.startswith("```"):
            in_code_scan = not in_code_scan
            continue
        if in_code_scan:
            continue
        mh = re.match(r"^(#{2,4})\s+(.+)$", s)
        if mh:
            raw_h = mh.group(2).strip()
            if raw_h != "目录":
                norm_h = clean_inline_math(raw_h).replace("`", "").strip()
                if norm_h not in heading_bookmarks:
                    heading_bookmarks[norm_h] = (bm_counter, f"_Toc_{bm_counter:02d}")
                    bm_counter += 1

    i = 0
    if lines and lines[0].startswith("# "):
        i += 1
        while i < len(lines) and (lines[i].startswith(">") or not lines[i].strip()):
            i += 1

    in_toc = False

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

        m_hdr = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m_hdr:
            lvl = len(m_hdr.group(1))
            htext = m_hdr.group(2).strip()
            if htext == "目录":
                in_toc = True
                add_heading(doc, 2, "目 录")
            else:
                in_toc = False
                norm_h = clean_inline_math(htext).replace("`", "").strip()
                add_heading(doc, lvl, htext, bookmark=heading_bookmarks.get(norm_h))
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            add_code_block(doc, code_lines)
            i += 1
            continue

        if stripped.startswith("$$"):
            leading_spaces = len(line) - len(line.lstrip(" "))
            indent_in = 0.28 if leading_spaces >= 2 else 0.0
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
            add_math_block(doc, math_lines, omml_block=omml_block, left_indent_in=indent_in)
            continue

        if stripped.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i])
                i += 1
            add_blockquote(doc, q_lines, omml_inline=omml_inline)
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            add_markdown_table(doc, t_lines, omml_inline=omml_inline)
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt, rel = m_img.group(1), m_img.group(2)
            caption = None
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt.startswith("*") and nxt.endswith("*") and not nxt.startswith("**"):
                    caption = nxt[1:-1]
                    i += 1
            add_image_with_caption(doc, rel, alt, caption, omml_inline=omml_inline)
            i += 1
            continue

        m_ul = re.match(r"^(\s*)-\s+(.+)$", line)
        if m_ul:
            indent_spaces = len(m_ul.group(1))
            content = m_ul.group(2).strip()
            level_indent = indent_spaces // 2
            if in_toc:
                m_link = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", content)
                label = m_link.group(1) if m_link else content
                norm_label = clean_inline_math(label).replace("`", "").strip()
                bm = heading_bookmarks.get(norm_label)
                add_toc_entry(doc, level_indent, content, bm[1] if bm else None, omml_inline=omml_inline)
                i += 1
                continue
            # 去掉无序列表圆点符号，统一转为标准首行缩进 2 字符的正文段落
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            set_first_line_indent(p)
            add_formatted_runs(p, content, base_size=12, base_color=TEXT_DARK, omml_inline=omml_inline)
            i += 1
            continue

        m_ol = re.match(r"^(\s*)(\d+\.)\s+(.+)$", line)
        if m_ol:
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
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            set_first_line_indent(p)
            rn = p.add_run(num_label + " ")
            set_run_font(rn, size=12, bold=True, color=TEXT_DARK)
            add_formatted_runs(p, " ".join(parts), base_size=12, base_color=TEXT_DARK, omml_inline=omml_inline)
            i += 1
            continue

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
        p.paragraph_format.line_spacing = 1.5
        set_first_line_indent(p)
        add_formatted_runs(p, " ".join(para_parts), base_size=12, base_color=TEXT_DARK, omml_inline=omml_inline)
        i += 1

    doc.save(DOCX_PATH)
    if DOCX_PATH.exists():
        update_docx_fields_via_word(DOCX_PATH)
    print(f"Saved Word document: {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1024:.1f} KB, "
          f"OMML block={len(omml_block)}, inline={len(omml_inline)})")


if __name__ == "__main__":
    convert_markdown_to_docx()
