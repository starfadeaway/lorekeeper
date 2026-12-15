"""`GET /api/page` 端到端：真实 ASGI 路由 + 打桩的向量库，不碰磁盘、不联网。

这个端点存在的理由：检索调试台原来点标题直接跳 wiki 外链，看到的是**线上最新版本**，
而检索吃进去的是**入库那一刻的快照**。演示时这两者一旦对不上，就成了「系统答的和
页面上写的不一样」，而且没人说得清是哪个版本。

所以这里要钉住三件事：
1. where 必须同时带上 game 与 page_title —— 只带一个就会把别的页/别的游戏一起捞出来；
2. 库里没有这一页时是 404 且说明原因，不是 200 + 空正文（后者会被读成「这一页是空的」）；
3. variant / embed_model 真的透传到 collection —— 否则读到的是另一个实验分支的快照。
"""
from __future__ import annotations

import app.main as main
import httpx
from app.store.types import build_where_clause

TITLE = "奔狼的都蓝王朝"


def _row(idx: int, text: str, section: str = "正文") -> tuple[str, str, dict]:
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
    }
    return (f"sr-1494-{idx:04d}", f"{TITLE}（{section}）\n{text}", meta)


class _FakeCollection:
    def __init__(self, rows) -> None:
        self.rows = rows
        self.calls: list[dict] = []

    def get(self, ids=None, where=None, include=()):  # noqa: ANN001 - 与两个真实后端同签名
        self.calls.append({"ids": ids, "where": where, "include": tuple(include)})
        rows = self.rows
        return {
            "ids": [r[0] for r in rows],
            "documents": [r[1] for r in rows] if "documents" in include else [],
            "metadatas": [r[2] for r in rows] if "metadatas" in include else [],
        }


class _FakeStore:
    def __init__(self, rows) -> None:
        self.col = _FakeCollection(rows)
        self.collection_calls: list[tuple] = []

    def get_collection(self, game, model=None, variant="base"):  # noqa: ANN001
        self.collection_calls.append((game, model, variant))
        return self.col

    def build_where(self, **kw):  # noqa: ANN003 - 与真实 store 同签名
        return build_where_clause(**kw)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")


async def test_整页端点返回分节正文(monkeypatch):
    store = _FakeStore([_row(0, "第一句。第二句。"), _row(1, "第二句。第三句。")])
    monkeypatch.setattr(main, "get_vector_store", lambda _s: store)

    async with _client() as c:
        r = await c.get("/api/page", params={"title": TITLE, "game": "sr"})

    assert r.status_code == 200
    body = r.json()
    assert body["title"] == TITLE
    assert body["chunk_count"] == 2
    assert body["sections"][0]["section"] == "正文"
    # 整句重叠只留一次，标题前缀不重复出现
    assert body["sections"][0]["text"] == "第一句。第二句。第三句。"
    assert f"{TITLE}（正文）" not in body["sections"][0]["text"]


async def test_where_同时带上_game_与_page_title(monkeypatch):
    store = _FakeStore([_row(0, "甲。")])
    monkeypatch.setattr(main, "get_vector_store", lambda _s: store)

    async with _client() as c:
        await c.get("/api/page", params={"title": TITLE, "game": "sr"})

    assert store.col.calls[0]["where"] == {
        "$and": [{"game": "sr"}, {"page_title": {"$in": [TITLE]}}]
    }
    # 正文与元数据都要取，否则拼不出小节标题也拼不出正文。
    assert set(store.col.calls[0]["include"]) >= {"documents", "metadatas"}


async def test_库里没有这一页返回_404_并说明原因(monkeypatch):
    store = _FakeStore([])
    monkeypatch.setattr(main, "get_vector_store", lambda _s: store)

    async with _client() as c:
        r = await c.get("/api/page", params={"title": "不存在的页面", "game": "sr"})

    assert r.status_code == 404
    assert "本地库里没有" in r.json()["detail"]


async def test_缺_title_返回_422(monkeypatch):
    monkeypatch.setattr(main, "get_vector_store", lambda _s: _FakeStore([_row(0, "甲。")]))

    async with _client() as c:
        r = await c.get("/api/page", params={"game": "sr"})

    assert r.status_code == 422


async def test_variant_与_embed_model_透传到_collection(monkeypatch):
    store = _FakeStore([_row(0, "甲。")])
    monkeypatch.setattr(main, "get_vector_store", lambda _s: store)

    async with _client() as c:
        r = await c.get(
            "/api/page",
            params={"title": TITLE, "game": "zzz", "variant": "b3", "embed_model": "embo-01"},
        )

    assert r.status_code == 200
    assert store.collection_calls == [("zzz", "embo-01", "b3")]
