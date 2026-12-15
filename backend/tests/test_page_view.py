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
"""
from __future__ import annotations

import pytest

from app.retrieval.page_view import assemble_page, strip_index_prefix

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
