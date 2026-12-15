"""把一页的分片拼回可读的整页正文。

## 为什么需要它

检索调试台原来点命中标题直接跳 wiki 外链。问题不在「跳外链」这个动作本身，
而在**版本对不上**：检索吃进去的是入库那一刻的快照，外链打开的是线上最新版。
wiki 是持续被编辑的，两者一旦不同，演示时就变成「系统答的和页面上写的不一样」，
而且现场没人说得清该信哪个。

所以改成从**本地向量库**按页取整页正文 —— 它和检索结果必然是同一份快照。

## 拼之前必须知道的三件事（都来自 chunker 的实际行为）

1. **库里的 `documents` 不是纯正文。** 入库时存的是 `chunk_to_index_text()` 的产物，
   `embed_mode=title` 时每块开头多一行 `标题（小节）`。实测本地 sr 库 3932/3932 条
   都带这个前缀，不剥掉的话整页里会重复几十遍标题。
2. **同一小节内相邻块有整句重叠。** chunker 的 overlap 是「从已落的块尾部倒着取整句」，
   所以下一块开头带着上一块的尾句。不去重就会把同一句话印两遍。
3. **段与段之间没有重叠。** 跨小节去重会把正文吃掉一截。

## 去重为什么要求「重叠必须以句末标点收尾」

这是本模块最关键的一条，也是最容易写错的地方。

如果只按「上一块的结尾 == 下一块的开头」取最长匹配去重，那么上一块以「的」结尾、
下一块以「的」开头这种**巧合**也会被当成重叠，静默吃掉一个字符 —— 整页读起来
只是略微不通顺，不报错，没人发现。

要求重叠以句末标点收尾是安全的，理由是 chunker 的 overlap 永远由**整句**构成：
`SENT_SPLIT_RE` 按句末标点切句，回退时取的也是整句，所以真实重叠的最后一个字符
必然是句末标点。唯一没有句末标点的句子是「整段最后一句」，而它只可能出现在
本小节最后一块里，后面没有下一块可以重叠。

这条规则的失败方向也是安全的：万一将来 chunker 改成非整句重叠，这里会**匹配不上**
（正文重复，肉眼可见），而不是**匹配错**（正文被吃掉，无声无息）。

## 断行为什么要合并，而且只在这里合并

入库清洗时，`template_parser._template_to_text()` 会给**每一个**展平后的模板
首尾各补一个换行（它本意是保住 section 边界：相邻两个模板不能被拼进同一段）。
但 `{{图标|停转的萨尔索图}}`、`{{link|藿藿/攻略；藿藿}}` 这类**行内**模板也被
同样对待，于是原文里好好的一句话被切成碎片：

    原文：  但是一般来说，{{图标|停转的萨尔索图}}和{{图标|繁星竞技场}}提供的暴击率…
    入库后：但是一般来说，\\n停转的萨尔索图\\n和\\n繁星竞技场\\n提供的暴击率…

实测 sr 库 706 页里，22714 行中有 3743 处断行属于这种「句子没说完就换行」。
整页弹窗是给人读的，所以在这里把它们接回一行。

**为什么不在清洗器里修**：那会改变入库文本 → 切分结果变 → 全部 chunk_id 错位 →
既有评测产物的 p 值不可复现，而且要重算全部 embedding。弹窗这一层合并是纯展示，
不动库、不动检索、不影响任何实验口径。

## 已知的、这里修不了的缺口

- `min_len=40` 的短块在入库前就被丢弃了，所以拼出来的整页**可能比原文短**，
  中间会有内容缺口。丢弃时不占 `chunk_index`，因此从序号上**检测不到**缺口。
- 单句超长被硬切时，切出来的片之间既无重叠也无分隔符，这里按原样相接；
  但硬切出来的碎片同样可能被 `min_len` 丢掉。

这两条都是「入库时就没存」，不是拼接的 bug。要补齐只能改 chunker 并重跑入库，
那会改变全部 chunk_id，进而让既有评测产物失效 —— 不是这个端点该做的事。
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from app.ingest.chunker import SENT_END_CHARS

#: 行首出现这些字符 = 这一行是列表项 / 缩进 / 表格骨架，不是被切断的句子，必须另起一行。
#: `*` `#` `:` `;` 是 MediaWiki 的列表与缩进；`!` `|` `{` 是表格骨架；
#: `-` 是 `|-`（表格行分隔）被清洗器吃掉竖线之后剩下的那一截。
_LINE_MARKERS = "*#:;!|{-"

#: 上一行以这些字符结尾 = 这句话已经说完，下一行应当另起一段。
#: 直接复用 chunker 的句末标点集 —— 两处各写一份的话，那边一改这里就会跟着漂，
#: 而「句末标点」在这两个地方本来就是同一个概念。只额外补一个省略号：
#: 中文里「……」通常也收着一句话。
_PARAGRAPH_END = SENT_END_CHARS + "…"


def strip_index_prefix(doc: str, page_title: str, section: str) -> str:
    """剥掉 `embed_mode=title` 存进去的 `标题（小节）\\n` 前缀。

    只在**确实以此开头**时才剥。`embed_mode=text` 的语料（variant b3）存的是纯正文，
    那里没有前缀，原样返回 —— 靠"猜"去剥会把正文开头吃掉。
    """
    prefix = f"{page_title}（{section}）\n"
    return doc[len(prefix):] if doc.startswith(prefix) else doc


def _as_int(value: object) -> int | None:
    """把 metadata 里的序号转成 int，转不了就返回 None（表示"这条没有序号"）。

    bool 单独挡掉：`int(True) == 1`，让它混进排序会把布尔值当序号用。
    """
    if isinstance(value, bool):
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _order_rows(rows: Sequence[tuple[str, str, dict]]) -> list[tuple[str, str, dict]]:
    """按页内顺序排好。

    两个后端的 `get()` 都**不保证顺序**（NumPy 走 metadata 扫描、Lance 走全表扫），
    所以顺序必须自己定，而且不能靠 `chunk_id` 字符串排序 —— 那是碰巧对：
    格式 `{game}-{page_id}-{序号:04d}` 靠零填充才让字符串序等于序号序，
    页内一旦超过一万块（`10000` > `9999`）就会错位。

    只有当**每一行**都带得动 `chunk_index` 时才按它排；只要有一行缺，整页改用
    `chunk_id` 字符串序 —— 混着排没有意义（缺的行不知道该插在哪），而整页回落到
    字符串序在当前格式下仍然是对的。
    """
    indexed = [(_as_int(m.get("chunk_index")), cid, doc, m) for cid, doc, m in rows]
    if all(i is not None for i, _, _, _ in indexed):
        indexed.sort(key=lambda r: (r[0], r[1]))
    else:
        indexed.sort(key=lambda r: r[1])
    return [(cid, doc, m) for _, cid, doc, m in indexed]


def _overlap_len(acc: str, nxt: str) -> int:
    """`nxt` 开头有多少个字符是 `acc` 结尾的重复。0 表示没有重叠。

    从长到短找第一个匹配，拿到的是**最长**重叠；并且要求这段重叠以句末标点收尾
    （理由见模块 docstring：真实重叠必然是整句，巧合匹配不是）。
    上限取 `len(nxt) - 1`：永远不把下一块整块吃掉。
    """
    for k in range(min(len(acc), len(nxt) - 1), 0, -1):
        head = nxt[:k]
        if head[-1] in SENT_END_CHARS and acc.endswith(head):
            return k
    return 0


def _starts_new_line(line: str) -> bool:
    """这一行是不是「本来就该另起一行」（列表项 / 缩进 / 表格骨架）。"""
    s = line.lstrip()
    return bool(s) and s[0] in _LINE_MARKERS


def _ends_sentence(line: str) -> bool:
    """上一行是不是已经把话说完了。"""
    s = line.rstrip()
    return bool(s) and s[-1] in _PARAGRAPH_END


def join_broken_lines(text: str) -> str:
    """把被行内模板打断的句子接回一行，段落、列表、缩进原样保留。

    判断只有三条，按顺序来：

    1. **空行 = 段落分隔**，永远保留 —— 展平后的相邻模板之间本来就隔一个空行，
       那是有意义的结构，不能拍平。
    2. **行首是列表/缩进/表格标记** → 另起一行。列表项不能被上一句话吃掉。
    3. **上一行以句末标点结尾** → 另起一行。这句话已经说完，下一行是新的一段。

    三条都不满足，说明上一行停在句子中间（也就是被 `{{图标|…}}` 这类行内模板
    切断的地方），直接接到上一行末尾 —— 中文词间不需要空格。

    失败方向是安全的：判断错了最多是「该换行的地方没换」或「该接的地方没接」，
    两种都是**看得见**的排版问题，不会吃掉任何一个字符。
    """
    if "\n" not in text:
        return text

    out: list[str] = []
    # 只认**纯换行**（`\n{2,}`），不用 `\n\s*\n`：这样除了换行符本身，
    # 一个字符都不会被吃掉，可以用一个不变量钉死
    # ——「去掉所有换行后，合并前后必须逐字相同」（见 tests/test_page_view.py）。
    for para in re.split(r"\n{2,}", text):
        merged: list[str] = []
        for line in para.split("\n"):
            if not merged:
                merged.append(line)
                continue
            prev = merged[-1]
            if _starts_new_line(line) or _ends_sentence(prev):
                merged.append(line)
            else:
                merged[-1] = prev + line
        out.append("\n".join(merged))
    return "\n\n".join(out)


def join_hit_text(text: str, page_title: str, section: str) -> str:
    """给命中卡片用的展示文本：前缀行原样保留，正文里的断行合并。

    命中卡片显示的是 `chunk_to_index_text()` 的产物，`embed_mode=title` 时第一行是
    `标题（小节）` 前缀。这一行**不能**参与合并 —— 它以「）」结尾，既不是句末标点
    也不是列表标记，按 `join_broken_lines` 的规则会被并进正文第一行，变成
    「太空封印站（搭配推荐 > 遗器说明）只要是倍率为攻击力的输出角色…」，
    前缀本来是给人定位小节用的，粘在正文前面反而读不出来。

    所以这里先把前缀摘出来、只合并正文，再把前缀原样接回去。
    `text` 本身不动 —— 调试台还要能看见检索真实吃进去的原文。
    """
    body = strip_index_prefix(text, page_title, section)
    prefix = text[: len(text) - len(body)]
    return prefix + join_broken_lines(body)


def assemble_page(rows: Sequence[tuple[str, str, dict]]) -> dict:
    """把一页的全部分片拼成按小节分段的正文。

    入参 `rows` 是 `(chunk_id, document, metadata)` 三元组，顺序任意。
    返回值直接作为 `/api/page` 的响应体。

    抛 `ValueError` 表示"一条分片都没有"—— 调用方据此返回 404。
    不抛而返回空页是不行的：那会被读成"这一页本来就是空的"，
    而实际上更可能是标题写错了、或者这个 variant 里没有这一页。
    """
    if not rows:
        raise ValueError("没有任何分片，拼不出整页")

    ordered = _order_rows(rows)
    first = ordered[0][2]

    sections: list[dict] = []
    cur_section: str | None = None
    acc = ""
    for _cid, doc, meta in ordered:
        section = str(meta.get("section") or "正文")
        text = strip_index_prefix(str(doc or ""), str(meta.get("page_title", "")), section)
        if section != cur_section:
            # 换小节：段与段之间没有重叠，所以**不做**去重，直接起新段。
            if cur_section is not None:
                sections.append({"section": cur_section, "text": acc})
            cur_section, acc = section, text
            continue
        acc += text[_overlap_len(acc, text):]
    if cur_section is not None:
        sections.append({"section": cur_section, "text": acc})

    # 断行合并必须放在**最后**做：去重是在原始分片文本上按字符比对的，
    # 先合并再去重就对不上了（合并会改变行结构，也可能在两块之间造出新的"重叠"）。
    for sec in sections:
        sec["text"] = join_broken_lines(sec["text"])

    return {
        "title": str(first.get("page_title", "")),
        "game": str(first.get("game", "")),
        "url": str(first.get("source_url", "")),
        "last_revision_ts": str(first.get("last_revision_ts") or ""),
        "chunk_count": len(ordered),
        "char_count": sum(len(s["text"]) for s in sections),
        "sections": sections,
    }
