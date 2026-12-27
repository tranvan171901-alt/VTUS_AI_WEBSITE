from __future__ import annotations

r"""
modules/word_omml.py
Bộ chuyển đổi công thức LaTeX sang OMML native (<m:oMath> / <m:oMathPara>) cho Microsoft Word (.docx).
- Thuần Python (dùng lxml có sẵn qua python-docx), không phụ thuộc dịch vụ ngoài.
- Hỗ trợ: phân số (\frac, \dfrac), căn (\sqrt, \sqrt[n]), mũ (^), chỉ số (_),
  kết hợp mũ+chỉ số, toán tử n-ary (\sum, \int, \prod), chữ Hy Lạp & kí hiệu toán Unicode,
  \text/\mathrm, nhóm {...}, (...), [...].
- Công thức xuất ra chỉnh sửa được trực tiếp bằng Equation Editor trong Microsoft Word.
- Nếu công thức lỗi cú pháp, tự động fallback an toàn về văn bản toán Unicode, không gây lỗi file .docx.
"""

import re
from typing import Any, List, Tuple

from lxml import etree

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NSMAP = {"m": M_NS, "w": W_NS}


def _m(tag: str, **attrs: str) -> etree._Element:
    el = etree.Element(f"{{{M_NS}}}{tag}", nsmap=NSMAP)
    for k, v in attrs.items():
        el.set(f"{{{M_NS}}}{k}", v)
    return el


def _m_run(text: str, *, normal: bool = False) -> etree._Element:
    r = _m("r")
    if normal:
        rpr = _m("rPr")
        rpr.append(_m("nor"))
        r.append(rpr)
    t = _m("t")
    t.text = text
    if text and (text[0].isspace() or text[-1].isspace()):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r.append(t)
    return r


_CMD_SYMBOLS: dict[str, str] = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Alpha": "Α", "Beta": "Β", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "infty": "∞",
    "approx": "≈", "equiv": "≡", "neq": "≠", "ne": "≠", "leq": "≤", "le": "≤",
    "geq": "≥", "ge": "≥", "ll": "≪", "gg": "≫", "sim": "∼", "propto": "∝",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "mapsto": "↦",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "supset": "⊃", "supseteq": "⊇",
    "cup": "∪", "cap": "∩", "emptyset": "∅", "forall": "∀", "exists": "∃",
    "partial": "∂", "nabla": "∇", "perp": "⊥", "parallel": "∥", "angle": "∠",
    "circ": "°", "degree": "°", "cdots": "⋯", "ldots": "…", "dots": "…",
    "quad": " ", "qquad": "  ", "sum": "∑", "prod": "∏", "int": "∫", "oint": "∮",
    "sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot", "log": "log", "ln": "ln",
    "exp": "exp", "lim": "lim", "max": "max", "min": "min",
}

_NARY_CHARS: dict[str, str] = {
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "oint": "∮",
}

_MATHBB_MAP: dict[str, str] = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}


class _Parser:
    def __init__(self, src: str) -> None:
        s = (src or "").strip()
        # Normalize accidental double-escaped commands
        s = re.sub(r"\\\\(?=[A-Za-z])", r"\\", s)
        self.s = s
        self.n = len(s)
        self.i = 0

    def _skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def _read_cmd(self) -> str:
        # assumes self.s[self.i] == '\\'
        self.i += 1
        if self.i >= self.n:
            return ""
        if not self.s[self.i].isalpha():
            ch = self.s[self.i]
            self.i += 1
            return ch
        start = self.i
        while self.i < self.n and self.s[self.i].isalpha():
            self.i += 1
        return self.s[start : self.i]

    def _read_group_raw(self) -> str:
        self._skip_ws()
        if self.i >= self.n:
            return ""
        if self.s[self.i] == "{":
            self.i += 1
            depth = 1
            start = self.i
            while self.i < self.n and depth > 0:
                if self.s[self.i] == "{":
                    depth += 1
                elif self.s[self.i] == "}":
                    depth -= 1
                self.i += 1
            end = self.i - 1 if depth == 0 else self.i
            return self.s[start:end]
        if self.s[self.i] == "\\":
            start = self.i
            self._read_cmd()
            return self.s[start : self.i]
        ch = self.s[self.i]
        self.i += 1
        return ch

    def _read_optional_bracket(self) -> str | None:
        self._skip_ws()
        if self.i < self.n and self.s[self.i] == "[":
            self.i += 1
            depth = 1
            start = self.i
            while self.i < self.n and depth > 0:
                if self.s[self.i] == "[":
                    depth += 1
                elif self.s[self.i] == "]":
                    depth -= 1
                self.i += 1
            end = self.i - 1 if depth == 0 else self.i
            return self.s[start:end]
        return None

    def _parse_arg_nodes(self) -> List[etree._Element]:
        raw = self._read_group_raw()
        return _Parser(raw).parse_nodes() if raw else [_m_run("")]

    def _parse_atom(self) -> etree._Element | None:
        self._skip_ws()
        if self.i >= self.n:
            return None
        ch = self.s[self.i]
        if ch == "}":
            self.i += 1
            return None
        if ch == "{":
            nodes = self._parse_arg_nodes()
            return nodes[0] if len(nodes) == 1 else self._wrap_box(nodes)
        if ch == "\\":
            cmd = self._read_cmd()
            if cmd in ("frac", "dfrac", "tfrac"):
                num_nodes = self._parse_arg_nodes()
                den_nodes = self._parse_arg_nodes()
                f = _m("f")
                num = _m("num")
                den = _m("den")
                for nd in num_nodes:
                    num.append(nd)
                for nd in den_nodes:
                    den.append(nd)
                f.append(num)
                f.append(den)
                return f
            if cmd == "sqrt":
                deg_raw = self._read_optional_bracket()
                rad_nodes = self._parse_arg_nodes()
                rad = _m("rad")
                rad_pr = _m("radPr")
                if deg_raw is None:
                    rad_pr.append(_m("degHide", val="1"))
                    rad.append(rad_pr)
                    rad.append(_m("deg"))
                else:
                    rad.append(rad_pr)
                    deg_el = _m("deg")
                    for nd in _Parser(deg_raw).parse_nodes():
                        deg_el.append(nd)
                    rad.append(deg_el)
                e_el = _m("e")
                for nd in rad_nodes:
                    e_el.append(nd)
                rad.append(e_el)
                return rad
            if cmd in ("text", "mathrm", "mathbf", "mathit", "operatorname", "mathsf"):
                raw_txt = self._read_group_raw()
                return _m_run(raw_txt, normal=(cmd in ("text", "mathrm", "operatorname")))
            if cmd == "mathbb":
                raw_txt = self._read_group_raw().strip()
                return _m_run(_MATHBB_MAP.get(raw_txt, raw_txt))
            if cmd in ("left", "right", "big", "Big", "bigg", "Bigg"):
                self._skip_ws()
                if self.i < self.n and self.s[self.i] in "()[]|.{}":
                    dch = self.s[self.i]
                    self.i += 1
                    return None if dch == "." else _m_run(dch)
                if self.i < self.n and self.s[self.i] == "\\":
                    sub_c = self._read_cmd()
                    if sub_c in ("{", "}"):
                        return _m_run(sub_c)
                    return _m_run(_CMD_SYMBOLS.get(sub_c, ""))
                return None
            if cmd in _NARY_CHARS:
                return self._build_nary(_NARY_CHARS[cmd])
            if cmd in ("{", "}", "%", "$", "_", "#"):
                return _m_run(cmd)
            if cmd in (",", ";", ":", "!", " "):
                return _m_run(" ")
            if cmd in _CMD_SYMBOLS:
                is_func = cmd in ("sin", "cos", "tan", "cot", "log", "ln", "exp", "lim", "max", "min")
                return _m_run(_CMD_SYMBOLS[cmd], normal=is_func)
            return _m_run(cmd)
        # Ordinary character(s)
        if ch in "^_":
            return None
        start = self.i
        while self.i < self.n and self.s[self.i] not in "\\{}^_ \t\r\n":
            self.i += 1
        return _m_run(self.s[start : self.i])

    def _wrap_box(self, nodes: List[etree._Element]) -> etree._Element:
        # Use <m:arg> or <m:e> style inline sequence via <m:r> fallback only when needed;
        # callers iterating parse_nodes handle lists directly.
        if not nodes:
            return _m_run("")
        box = _m("d")
        dpr = _m("dPr")
        dpr.append(_m("begChr", val=""))
        dpr.append(_m("endChr", val=""))
        box.append(dpr)
        e_el = _m("e")
        for nd in nodes:
            e_el.append(nd)
        box.append(e_el)
        return box

    def _build_nary(self, op_char: str) -> etree._Element:
        sub_nodes: List[etree._Element] = []
        sup_nodes: List[etree._Element] = []
        for _ in range(2):
            self._skip_ws()
            if self.i < self.n and self.s[self.i] == "_":
                self.i += 1
                sub_nodes = self._parse_arg_nodes()
            elif self.i < self.n and self.s[self.i] == "^":
                self.i += 1
                sup_nodes = self._parse_arg_nodes()
            else:
                break
        nary = _m("nary")
        npr = _m("naryPr")
        npr.append(_m("chr", val=op_char))
        npr.append(_m("limLoc", val="undOvr" if op_char in ("∑", "∏") else "subSup"))
        if not sub_nodes:
            npr.append(_m("subHide", val="1"))
        if not sup_nodes:
            npr.append(_m("supHide", val="1"))
        nary.append(npr)

        sub_el = _m("sub")
        for nd in sub_nodes:
            sub_el.append(nd)
        nary.append(sub_el)

        sup_el = _m("sup")
        for nd in sup_nodes:
            sup_el.append(nd)
        nary.append(sup_el)

        e_el = _m("e")
        body_node = self._parse_atom()
        if body_node is not None:
            e_el.append(body_node)
        else:
            e_el.append(_m_run(""))
        nary.append(e_el)
        return nary

    def parse_nodes(self) -> List[etree._Element]:
        out: List[etree._Element] = []
        while self.i < self.n:
            self._skip_ws()
            if self.i >= self.n:
                break
            if self.s[self.i] == "}":
                break
            atom = self._parse_atom()
            if atom is None:
                # Skip dangling script markers safely
                if self.i < self.n and self.s[self.i] in "^_}":
                    self.i += 1
                continue
            # Check trailing _ / ^ scripts
            sub_nodes: List[etree._Element] = []
            sup_nodes: List[etree._Element] = []
            while True:
                self._skip_ws()
                if self.i < self.n and self.s[self.i] == "_":
                    self.i += 1
                    sub_nodes = self._parse_arg_nodes()
                elif self.i < self.n and self.s[self.i] == "^":
                    self.i += 1
                    sup_nodes = self._parse_arg_nodes()
                else:
                    break
            if sub_nodes and sup_nodes:
                ss = _m("sSubSup")
                e_el = _m("e")
                e_el.append(atom)
                sub_el = _m("sub")
                for nd in sub_nodes:
                    sub_el.append(nd)
                sup_el = _m("sup")
                for nd in sup_nodes:
                    sup_el.append(nd)
                ss.append(e_el)
                ss.append(sub_el)
                ss.append(sup_el)
                out.append(ss)
            elif sub_nodes:
                ss = _m("sSub")
                e_el = _m("e")
                e_el.append(atom)
                sub_el = _m("sub")
                for nd in sub_nodes:
                    sub_el.append(nd)
                ss.append(e_el)
                ss.append(sub_el)
                out.append(ss)
            elif sup_nodes:
                ss = _m("sSup")
                e_el = _m("e")
                e_el.append(atom)
                sup_el = _m("sup")
                for nd in sup_nodes:
                    sup_el.append(nd)
                ss.append(e_el)
                ss.append(sup_el)
                out.append(ss)
            else:
                out.append(atom)
        return out


def build_omath_element(latex_expr: str) -> etree._Element:
    """Tạo phần tử inline `<m:oMath>` sửa được trực tiếp trong Microsoft Word Equation Editor."""
    om = _m("oMath")
    try:
        nodes = _Parser(latex_expr).parse_nodes()
        if not nodes:
            nodes = [_m_run(latex_expr)]
        for nd in nodes:
            om.append(nd)
    except Exception:
        om.append(_m_run(latex_expr))
    return om


def build_omath_para_element(latex_expr: str) -> etree._Element:
    """Tạo phần tử block `<m:oMathPara>` căn giữa trong Microsoft Word."""
    omp = _m("oMathPara")
    omp.append(build_omath_element(latex_expr))
    return omp


_INLINE_MATH_SPLIT_RE = re.compile(r"(\$\$[^$\n]+?\$\$|\\\[[^\]\n]+?\\\]|\\\([^\)\n]+?\\\)|(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$))")


def split_text_and_math(text: str) -> List[Tuple[str, str]]:
    """Tách đoạn văn thành chuỗi xen kẽ `[('text', ...), ('math', latex), ...]`."""
    src = text or ""
    if "$" not in src and "\\(" not in src and "\\[" not in src:
        return [("text", src)]
    parts: List[Tuple[str, str]] = []
    pos = 0
    for m in _INLINE_MATH_SPLIT_RE.finditer(src):
        if m.start() > pos:
            parts.append(("text", src[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("$$") and tok.endswith("$$"):
            expr = tok[2:-2].strip()
        elif tok.startswith("\\[") and tok.endswith("\\]"):
            expr = tok[2:-2].strip()
        elif tok.startswith("\\(") and tok.endswith("\\)"):
            expr = tok[2:-2].strip()
        else:
            expr = tok[1:-1].strip()
        if expr:
            parts.append(("math", expr))
        pos = m.end()
    if pos < len(src):
        parts.append(("text", src[pos:]))
    return parts or [("text", src)]
