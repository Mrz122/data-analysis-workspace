# -*- coding: utf-8 -*-
"""
把「价值深挖」四份报告（块10~13）合成一个 HTML，方便直接阅读与分享。

只做排版，不碰内容——所有数字仍以各块 md 为准，改数字请改各块的 py。
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_数据准备"))

PARTS = [
    ("10_买家印象标签.md", "块10", "#3E7BFA"),
    ("11_货龄与临期风险.md", "块11", "#1FBF9F"),
    ("12_客单价结构.md", "块12", "#B36BE0"),
    ("13_经营诊断与行动建议.md", "块13", "#F0932B"),
]


def inline(t: str) -> str:
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"🔴", '<span class="flag red">●</span>', t)
    t = re.sub(r"🟢", '<span class="flag green">●</span>', t)
    t = re.sub(r"🟡", '<span class="flag amber">●</span>', t)
    t = re.sub(r"✅", '<span class="flag green">✓</span>', t)
    t = re.sub(r"❌", '<span class="flag red">✕</span>', t)
    t = re.sub(r"⚠️", '<span class="flag amber">!</span>', t)
    return t


def md_to_html(src: str) -> str:
    out, rows = [], src.split("\n")
    i, n = 0, len(rows)
    while i < n:
        s = rows[i].rstrip()
        if not s.strip():
            i += 1
            continue
        if s.strip().startswith("```"):
            i += 1
            blk = []
            while i < n and not rows[i].strip().startswith("```"):
                blk.append(rows[i])
                i += 1
            i += 1
            out.append("<pre><code>" + "\n".join(
                b.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for b in blk
            ) + "</code></pre>")
            continue
        if s.startswith("|"):
            blk = []
            while i < n and rows[i].strip().startswith("|"):
                blk.append(rows[i].strip())
                i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in blk]
            head, body = cells[0], cells[2:]
            out.append('<div class="tw"><table><thead><tr>' +
                       "".join(f"<th>{inline(c)}</th>" for c in head) +
                       "</tr></thead><tbody>")
            for r in body:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table></div>")
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            lv = len(m.group(1))
            txt = inline(m.group(2))
            anchor = ""
            if lv == 2:
                anchor = f' id="h{len(out)}"'
            out.append(f"<h{lv}{anchor}>{txt}</h{lv}>")
            i += 1
            continue
        if s.startswith(">"):
            blk = []
            while i < n and rows[i].strip().startswith(">"):
                blk.append(rows[i].strip().lstrip(">").strip())
                i += 1
            blk = [b for b in blk if b]
            if blk:
                out.append('<blockquote class="hl">' +
                           "<br>".join(inline(b) for b in blk) + "</blockquote>")
            continue
        if re.match(r"^\d+\.\s", s) or s.startswith("- "):
            ordered = bool(re.match(r"^\d+\.\s", s))
            blk = []
            while i < n and (re.match(r"^\d+\.\s", rows[i].strip())
                             or rows[i].strip().startswith("- ")):
                blk.append(re.sub(r"^(\d+\.|-)\s*", "", rows[i].strip()))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(b)}</li>" for b in blk) + f"</{tag}>")
            continue
        if s.strip() == "---":
            out.append("<hr>")
            i += 1
            continue
        out.append(f"<p>{inline(s)}</p>")
        i += 1
    return "\n".join(out)


body_parts = []
for fname, label, color in PARTS:
    p = HERE / fname
    if not p.exists():
        print(f"跳过（不存在）：{fname}")
        continue
    txt = p.read_text(encoding="utf-8")
    # 去掉各块自己的 H1，改用统一的一级标题
    txt = re.sub(r"^#\s+.*?\n", "", txt, count=1)
    body_parts.append(
        f'<section class="block" style="--accent:{color}">'
        f'<div class="blabel">{label} · {fname.split("_",1)[1].replace(".md","")}</div>'
        f"{md_to_html(txt)}</section>"
    )

html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>项目7 价值深挖与行动建议</title>
<style>
  :root{
    --ink:#13202E; --sub:#5A6C80; --line:#E3E9F0; --bg:#F6F8FB; --card:#FFFFFF;
    --accent:#3E7BFA;
  }
  *{box-sizing:border-box;}
  body{margin:0;background:var(--bg);color:var(--ink);
       font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
       line-height:1.75;font-size:15.5px;}
  .wrap{max-width:1000px;margin:0 auto;padding:48px 28px 90px;}
  header.top{margin-bottom:40px;}
  header.top .kick{font-size:13px;letter-spacing:.16em;color:var(--accent);font-weight:700;text-transform:uppercase;}
  header.top h1{font-size:32px;margin:10px 0 14px;letter-spacing:-.4px;}
  header.top p{color:var(--sub);margin:0;max-width:760px;}
  header.top .meta{margin-top:18px;font-size:13px;color:var(--sub);
       border-top:1px solid var(--line);padding-top:14px;}
  section.block{background:var(--card);border:1px solid var(--line);border-radius:14px;
       padding:34px 38px 30px;margin:26px 0;border-top:3px solid var(--accent);}
  .blabel{font-size:12px;letter-spacing:.14em;font-weight:700;color:var(--accent);
       text-transform:uppercase;margin-bottom:8px;}
  h2{font-size:23px;margin:34px 0 12px;letter-spacing:-.2px;padding-bottom:8px;
     border-bottom:1px solid var(--line);}
  h2:first-of-type{margin-top:6px;}
  h3{font-size:17.5px;margin:26px 0 8px;}
  h4{font-size:15.5px;margin:18px 0 6px;color:var(--sub);}
  p{margin:9px 0;}
  strong{font-weight:700;}
  code{background:#EEF3FA;padding:1.5px 5px;border-radius:4px;font-size:13.5px;
       font-family:ui-monospace,Consolas,monospace;color:#1F4E9C;}
  pre{background:#0F1B2A;color:#D8E4F2;padding:16px 18px;border-radius:10px;
      overflow-x:auto;font-size:13px;line-height:1.6;}
  pre code{background:none;color:inherit;padding:0;}
  blockquote.hl{margin:14px 0;padding:14px 18px;background:#F2F6FD;
      border-left:3px solid var(--accent);border-radius:0 8px 8px 0;color:#243447;font-size:15px;}
  blockquote.hl strong{color:#0D2F63;}
  .tw{overflow-x:auto;margin:14px 0;}
  table{border-collapse:collapse;width:100%;font-size:13.8px;}
  th{background:#F0F4FA;text-align:left;padding:9px 11px;border-bottom:2px solid var(--line);
     font-weight:700;white-space:nowrap;}
  td{padding:8px 11px;border-bottom:1px solid var(--line);vertical-align:top;}
  tr:last-child td{border-bottom:none;}
  tbody tr:hover{background:#FAFCFF;}
  ul,ol{margin:10px 0;padding-left:24px;}
  li{margin:5px 0;}
  hr{border:none;border-top:1px solid var(--line);margin:30px 0;}
  .flag{font-size:13px;font-weight:900;}
  .flag.red{color:#E5484D;} .flag.green{color:#12A594;} .flag.amber{color:#E5A50A;}
  .toc{background:var(--card);border:1px solid var(--line);border-radius:14px;
       padding:22px 28px;margin:26px 0;}
  .toc h3{margin:0 0 12px;font-size:15px;color:var(--sub);letter-spacing:.1em;text-transform:uppercase;}
  .toc ol{margin:0;padding-left:20px;font-size:14.5px;}
  .toc a{color:var(--ink);text-decoration:none;border-bottom:1px dotted var(--line);}
  .toc a:hover{color:var(--accent);}
  @media (max-width:720px){
    .wrap{padding:28px 14px 60px;}
    section.block{padding:22px 18px;}
    header.top h1{font-size:24px;}
    h2{font-size:19px;}
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="kick">项目7 · 休闲零食双品牌运营分析</div>
    <h1>把数据集挖到底：三块新证据 + 一份行动建议</h1>
    <p>在原有 9 块分析之外，又找到四个从未使用过的字段（评价标签、生产日期、付款人数、邮费），
       从中挖出三条此前完全没有的结论，并据此给出可执行的建议。</p>
    <div class="meta">
      数据源：老街口 / 良品铺子 天猫旗舰店生意参谋商品级导出（21 个文件，6.4 MB）<br>
      快照日：老街口 2022-07-16 · 良品铺子 2022-05-30　|　口径层：<code>01_数据准备/common.py</code>（唯一来源）
    </div>
  </header>

  <div class="toc">
    <h3>四份报告</h3>
    <ol>
      <li><a href="#b0">块10 买家印象标签：平台替我们做过的语义归类</a></li>
      <li><a href="#b1">块11 货龄与临期风险：食品类最该盯的指标</a></li>
      <li><a href="#b2">块12 客单价结构：同样的客单价，两种拼法</a></li>
      <li><a href="#b3">块13 经营诊断与行动建议</a></li>
    </ol>
  </div>

""" + "\n".join(
    p.replace('<section class="block"', f'<section id="b{i}" class="block"')
    for i, p in enumerate(body_parts)
) + """

  <footer style="margin-top:40px;padding-top:18px;border-top:1px solid var(--line);
                 font-size:13px;color:var(--sub);">
    生成脚本：<code>07_价值深挖/14_生成HTML.py</code>　|　
    本页只做排版，所有数字以各块 <code>.md</code> 为准
  </footer>
</div>
</body>
</html>
"""

OUT = HERE / "价值深挖与行动建议.html"
OUT.write_bytes(html.replace("\n", "\r\n").encode("utf-8"))
print(f"已生成 {OUT.name}（{len(html):,} 字符，{len(body_parts)} 块）")
