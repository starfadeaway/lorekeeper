"""整页拼接的纯函数守卫。

为什么要单独测：检索调试台原来点标题直接跳 wiki 外链，看到的是**线上最新版本**，
而检索吃进去的是**入库那一刻的快照** —— 两者可能不是同一版内容。
改成从本地向量库按页取整页正文之后，「拼得对不对」就成了正确性问题：

1. 库里的 `documents` 存的是 `chunk_to_index_text()` 的产物，`embed_mode=title` 时
   每块开头都有一行 `标题（小节）`，不剥掉的话整页里会重复几十遍标题；
2. 同一小节内相邻块有**整句重叠**（chunker 的 overlap 是整句回退），
   不去重就会把同一句话印两遍；
3. 段与段之间**没有**重叠，跨小节去重是错的。

这三条都能在纯函数层面钉死，不需要向量库、不需要临时目录，所以这里的测试全部离线。

4. 拼好之后还要把**被行内模板打断的句子接回一行**（`{{图标|…}}` 展平时首尾各补一个换行，
   原文的一句整话会被切成好几行）。这条同样只能靠样例钉死：接错位置是排版问题，
   看一眼就知道，但漏掉就会让整页读起来像被撕过。
"""
from __future__ import annotations

import pytest

from app.retrieval.page_view import (
    assemble_page,
    join_broken_lines,
    join_hit_text,
    strip_index_prefix,
)

TITLE = "奔狼的都蓝王朝"


def _row(idx: int, text: str, section: str = "正文", **extra) -> tuple[str, str, dict]:
    """造一条**形状与生产一致**的 (chunk_id, document, metadata)。

    document 刻意带上 `标题（小节）\\n` 前缀 —— 实测本地库 3932/3932 条都带，
    测试里不带上就等于在测一条生产上不存在的路径。
    """
    meta = {
        "game": "sr",
        "page_id": 1494,
        "page_title": TITLE,
        "section": section,
        "chunk_index": idx,
        "last_revision": 1,
        "last_revision_ts": "2026-02-20T02:13:56Z",
        "source_url": f"https://wiki.biligame.com/sr/{TITLE}",
        "truncated": 0,
        **extra,
    }
    return (f"sr-1494-{idx:04d}", f"{TITLE}（{section}）\n{text}", meta)


def test_剥掉标题小节前缀():
    doc = f"{TITLE}（正文）\n名称：奔狼的都蓝王朝；类别：位面饰品。"
    assert strip_index_prefix(doc, TITLE, "正文") == "名称：奔狼的都蓝王朝；类别：位面饰品。"


def test_没有前缀时原样返回():
    # embed_mode=text 的语料（variant b3）存的是纯正文，不能被"修"成别的样子。
    doc = "名称：奔狼的都蓝王朝；类别：位面饰品。"
    assert strip_index_prefix(doc, TITLE, "正文") == doc


def test_按_chunk_index_排序而不是按返回顺序():
    # 两个后端的 get() 都不保证顺序（NumPy 走 metadata 扫描、Lance 走全表扫），
    # 拼页必须自己排。排错的后果是整页读起来语无伦次，而且不报错。
    rows = [_row(2, "丙。"), _row(0, "甲。"), _row(1, "乙。")]
    page = assemble_page(rows)
    assert page["sections"][0]["text"] == "甲。乙。丙。"


def test_同一小节内的整句重叠只保留一次():
    # 这正是 chunker 的 overlap 行为：下一块开头带着上一块的尾句。
    rows = [_row(0, "第一句。第二句。"), _row(1, "第二句。第三句。")]
    page = assemble_page(rows)
    assert page["sections"][0]["text"] == "第一句。第二句。第三句。"


def test_跨小节不合并也不去重():
    # 段与段之间没有 overlap，跨小节去重会把正文吃掉一截。
    rows = [_row(0, "甲。", section="正文"), _row(1, "乙。", section="搭配推荐 > 遗器说明")]
    page = assemble_page(rows)
    assert [s["section"] for s in page["sections"]] == ["正文", "搭配推荐 > 遗器说明"]
    assert page["sections"][0]["text"] == "甲。"
    assert page["sections"][1]["text"] == "乙。"


def test_整页里不重复出现标题小节前缀():
    rows = [_row(0, "甲。"), _row(1, "乙。"), _row(2, "丙。")]
    page = assemble_page(rows)
    assert f"{TITLE}（正文）" not in page["sections"][0]["text"]


def test_巧合的单字后缀不会被当成重叠():
    # 上一块以「的」结尾、下一块以「的」开头，但两块之间没有整句重叠。
    # 只按「最长后缀 == 前缀」去重会吃掉一个字，而且不报错 —— 这是本模块最危险的坑。
    rows = [_row(0, "他喜欢的"), _row(1, "的确如此。")]
    page = assemble_page(rows)
    assert page["sections"][0]["text"] == "他喜欢的的确如此。"


def test_硬切产生的相邻块直接相接():
    # 单句超长时 chunker 走硬切，切出来的片之间既没有重叠也没有分隔符。
    rows = [_row(0, "很长的一句话被硬切开的前半", truncated=1), _row(1, "后半。", truncated=1)]
    page = assemble_page(rows)
    assert page["sections"][0]["text"] == "很长的一句话被硬切开的前半后半。"


def test_缺_chunk_index_时整页按_chunk_id_排():
    # 老库/手工造的库可能没有这个字段。回落到 chunk_id 字符串序：
    # 格式是 `{game}-{page_id}-{序号:04d}`，零填充 4 位，页内不到一万块时
    # 字符串序就等于序号序。
    rows = [
        _row(2, "丙。"),
        _row(0, "甲。"),
        _row(1, "乙。"),
    ]
    stripped = [(cid, doc, {k: v for k, v in m.items() if k != "chunk_index"}) for cid, doc, m in rows]
    page = assemble_page(stripped)
    assert page["sections"][0]["text"] == "甲。乙。丙。"


def test_空输入抛错而不是返回空页():
    # 调用方（端点）靠这个区分「库里没这一页」和「这一页真的是空的」。
    with pytest.raises(ValueError):
        assemble_page([])


def test_返回页面的来源字段与分片数():
    rows = [_row(0, "甲。"), _row(1, "乙。")]
    page = assemble_page(rows)
    assert page["title"] == TITLE
    assert page["game"] == "sr"
    assert page["url"] == f"https://wiki.biligame.com/sr/{TITLE}"
    assert page["last_revision_ts"] == "2026-02-20T02:13:56Z"
    assert page["chunk_count"] == 2
    assert page["char_count"] == sum(len(s["text"]) for s in page["sections"])


# --------------------------------------------------------------------------- #
# 断行合并
# --------------------------------------------------------------------------- #

def test_行内模板打断的句子被接回一行():
    # 原文是「但是一般来说，{{图标|停转的萨尔索图}}和{{图标|繁星竞技场}}提供的…」
    # 入库清洗给每个模板首尾补了换行，于是句子被切成五行。
    text = (
        "但是一般来说，\n停转的萨尔索图\n和\n繁星竞技场\n"
        "提供的暴击率和增伤相比于攻击力稀释度更小，提升更大。"
    )
    assert join_broken_lines(text) == (
        "但是一般来说，停转的萨尔索图和繁星竞技场提供的暴击率和增伤相比于攻击力稀释度更小，提升更大。"
    )


def test_句末标点之后的换行保留():
    # 上一行以「。」结尾说明这段话说完了，下一行是原文里的另一个段落（源头的 <br>）。
    text = "提升更大。\n类似赛道中也实装了\n苍穹战线格拉默\n，速度需要至少达到135。"
    assert join_broken_lines(text) == (
        "提升更大。\n类似赛道中也实装了苍穹战线格拉默，速度需要至少达到135。"
    )


def test_空行是段落分隔不会被拍平():
    # 展平后的相邻模板之间隔一个空行，那是有意义的结构。
    assert join_broken_lines("开始\n\n显示内容") == "开始\n\n显示内容"


def test_列表项与缩进行另起一行():
    # `*` 是 MediaWiki 列表项：它自己起一行，后面的续行接回它，
    # 但下一个 `*` 必须另起一行，否则两条列表项会粘成一条。
    text = "Dot手选择：\n*\n海瑟音\n：现版本核心。\n*其他生存位在此不作推荐。"
    assert join_broken_lines(text) == (
        "Dot手选择：\n*海瑟音：现版本核心。\n*其他生存位在此不作推荐。"
    )


def test_表格骨架行不会被并进上一句():
    text = '前一句还没说完\n{| class="wikitable"\n! 3.0 前\n|-'
    assert join_broken_lines(text) == text


def test_字段列表以分号结尾时保留换行():
    # 展平后的字段列表用「；」分隔，行尾是「；」说明这一条已经结束，
    # 下一行是另一条字段 —— 接在一起会读成「4件套；隧洞遗器2：…」这种断不开的串。
    text = "隧洞遗器1：哀歌覆国的诗人；4件套；\n隧洞遗器2：恶海逐波的船长；4件套"
    assert join_broken_lines(text) == text


def test_合并只动换行不丢任何字符():
    # 不变量：去掉换行之后，合并前后必须逐字相同。
    # 这条比「看起来对不对」更硬 —— 排版可以商量，吞字不行。
    text = (
        "但是一般来说，\n停转的萨尔索图\n和\n繁星竞技场\n提供的暴击率更高。\n\n"
        "类似赛道中也实装了\n苍穹战线格拉默\n，速度需要至少达到135。\n"
        "* 列表项\n: 缩进行\n{| class=\"wikitable\""
    )
    out = join_broken_lines(text)
    assert out.replace("\n", "") == text.replace("\n", "")


def test_合并是幂等的():
    # 整页可能被重复调用（前端重开弹窗不会重算，但函数本身不该有状态），
    # 跑两遍不能越合越少。
    text = "但是一般来说，\n停转的萨尔索图\n和\n繁星竞技场\n提供的暴击率更高。"
    once = join_broken_lines(text)
    assert join_broken_lines(once) == once


def test_省略号结尾也算说完():
    assert join_broken_lines("他停住了……\n第二天") == "他停住了……\n第二天"


def test_没有换行时原样返回():
    assert join_broken_lines("甲。乙。丙。") == "甲。乙。丙。"


def test_整页正文里的断行被合并():
    rows = [_row(0, "但是一般来说，\n停转的萨尔索图\n和\n繁星竞技场\n提供的暴击率更高。")]
    page = assemble_page(rows)
    assert page["sections"][0]["text"] == "但是一般来说，停转的萨尔索图和繁星竞技场提供的暴击率更高。"


def test_命中卡片保留前缀行只合并正文():
    # 命中卡片第一行是 `标题（小节）` 前缀，以「）」结尾 —— 直接丢给 join_broken_lines
    # 会被并进正文第一行，前缀就粘在句子前面读不出来了。
    text = f"{TITLE}（正文）\n但是一般来说，\n停转的萨尔索图\n和\n繁星竞技场\n提供的暴击率更高。"
    assert join_hit_text(text, TITLE, "正文") == (
        f"{TITLE}（正文）\n但是一般来说，停转的萨尔索图和繁星竞技场提供的暴击率更高。"
    )


def test_命中卡片没有前缀时整段合并():
    # embed_mode=text 的语料（variant b3）没有前缀行，这时整段都该合并。
    text = "但是一般来说，\n停转的萨尔索图\n和\n繁星竞技场\n提供的暴击率更高。"
    assert join_hit_text(text, TITLE, "正文") == (
        "但是一般来说，停转的萨尔索图和繁星竞技场提供的暴击率更高。"
    )
