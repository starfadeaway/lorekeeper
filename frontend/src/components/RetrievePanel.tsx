import { useEffect, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'
import { FALLBACK_GAMES, getPage, retrieve } from '../api'
import type { Health, PageView, RetrieveHit } from '../types'

interface Result {
  query: string
  label: string
  hits: RetrieveHit[]
  ms: number
}

interface Props {
  health: Health | null
  onOpenSettings: () => void
}

/**
 * 检索调试台：不开 Agent，直接调 /retrieve 对比不同检索策略。
 * 这是把「实验 A 的结论」变成可以当场演示的东西 ——
 * 技术答辩时不用念 PPT，改一个开关就能看到 top-5 换一批。
 */
export function RetrievePanel({ health, onOpenSettings }: Props) {
  const [query, setQuery] = useState('位面饰品太空封印站的两件套效果是什么')
  const [game, setGame] = useState('sr')
  const [topK, setTopK] = useState(5)
  const [useBm25, setUseBm25] = useState(true)
  const [useVector, setUseVector] = useState(true)
  const [useRerank, setUseRerank] = useState(true)
  const [sinceDate, setSinceDate] = useState('')
  const [result, setResult] = useState<Result | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // 整页弹窗：pageReq 非 null 即"弹窗开着"。
  // 单独存一份请求而不是只存结果，是因为加载中/失败时也要有东西可显示。
  const [pageReq, setPageReq] = useState<{ title: string; section: string } | null>(null)
  const [page, setPage] = useState<PageView | null>(null)
  const [pageBusy, setPageBusy] = useState(false)
  const [pageError, setPageError] = useState<string | null>(null)

  // 游戏列表同样由后端下发，不在前端写死
  const games = useMemo(() => Object.entries(health?.games ?? FALLBACK_GAMES), [health])
  useEffect(() => {
    if (games.length && !games.some(([slug]) => slug === game)) setGame(games[0][0])
  }, [games, game])

  const run = async () => {
    if (!query.trim() || busy) return
    setBusy(true)
    setError(null)
    const t0 = performance.now()
    try {
      const r = await retrieve({
        query: query.trim(),
        game,
        top_k: topK,
        use_bm25: useBm25,
        use_vector: useVector,
        use_rerank: useRerank,
        min_revision_ts: sinceDate || undefined,
      })
      setResult({ ...r, ms: Math.round(performance.now() - t0) })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setResult(null)
    } finally {
      setBusy(false)
    }
  }

  const closePage = () => {
    setPageReq(null)
    setPage(null)
    setPageError(null)
  }

  /**
   * 从**本地向量库**取整页正文。
   *
   * 不去现抓 wiki 的原因：外链打开的是线上最新版，检索吃进去的是入库快照，
   * 两者可能不是同一版 —— 演示时说不清该信哪个。读本地库则必然同一份快照，
   * 而且不依赖网络与 wiki 限流。
   */
  const openPage = async (h: RetrieveHit) => {
    setPageReq({ title: h.page_title, section: h.section })
    setPage(null)
    setPageError(null)
    setPageBusy(true)
    try {
      setPage(await getPage({ title: h.page_title, game }))
    } catch (e) {
      setPageError(e instanceof Error ? e.message : String(e))
    } finally {
      setPageBusy(false)
    }
  }

  // Esc 关弹窗。只在弹窗开着时挂监听，避免平时白占一个全局 handler。
  useEffect(() => {
    if (!pageReq) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closePage()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [pageReq])

  return (
    <div className="retrieve">
      <header className="chat-head">
        <div>
          <h1>检索调试</h1>
          <p className="muted">切换开关即时对比 A0 仅BM25 / A1 仅向量 / A2 融合 / A3 加重排</p>
        </div>
        <div className="head-actions">
          <button className="icon-btn" onClick={onOpenSettings} aria-label="外观设置">
            ⚙
          </button>
        </div>
      </header>

      <div className="controls">
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="输入检索问题" />
        <select value={game} onChange={(e) => setGame(e.target.value)}>
          {games.map(([slug, label]) => (
            <option key={slug} value={slug}>
              {label}
            </option>
          ))}
        </select>
        <label>
          top_k
          <input
            type="number"
            min={1}
            max={20}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
          />
        </label>
        <label className="switch" title="稀疏检索：按词面匹配。星铁的「位面饰品」「行迹」这类低频专名靠它才召得回。">
          <input type="checkbox" checked={useBm25} onChange={(e) => setUseBm25(e.target.checked)} />
          BM25
        </label>
        <label className="switch" title="稠密检索：按语义相似度召回。⚠ 在本语料上单独用会翻车：sr-007「攻击力不够还想更快」这类不含道具名的题，实测纯向量 mrr=0（gold 页在 top-3 里一次都没出现），BM25 反而能蹭到第 3。它的价值在于和 BM25 互补走融合，而不是单独用。详见 docs/failure_analysis.md">
          <input type="checkbox" checked={useVector} onChange={(e) => setUseVector(e.target.checked)} />
          向量
        </label>
        <label
          className="switch"
          title="重排（Cross-Encoder）：把候选逐条和问题一起送进模型重新打分。recall@3 从 0.828 拉到 0.897，但平均检索延迟从 272ms 涨到 784ms（单条探针口径下是 37ms → 763ms）—— 效果与代价最大的取舍。详见 docs/rerank.md"
        >
          <input type="checkbox" checked={useRerank} onChange={(e) => setUseRerank(e.target.checked)} />
          重排
        </label>
        <label
          className="since"
          title="版本感知检索：只保留在这个日期之后被修订过的页面。wiki 每次改动都是新版本，这个开关能直接看到某个结论是不是最近才改的。"
        >
          修订于
          <input
            type="date"
            value={sinceDate}
            onChange={(e) => setSinceDate(e.target.value)}
          />
          {sinceDate && (
            <button className="link-clear" onClick={() => setSinceDate('')} title="清除版本过滤">
              ✕
            </button>
          )}
        </label>
        <button onClick={run} disabled={busy}>
          {busy ? '检索中…' : '检索'}
        </button>
      </div>

      <div className="preset-help muted">
        {useBm25 && !useVector && 'A0 仅 BM25：只用词面匹配，最快，低频专名能中'}
        {!useBm25 && useVector && 'A1 仅向量：只用语义相似度；低频专名多的语料上单独用会翻车'}
        {useBm25 && useVector && !useRerank && 'A2 融合：BM25 + 向量取并集后按 RRF 合并排名，兼顾两者'}
        {useBm25 && useVector && useRerank && 'A3 融合+重排：把候选和问题一起送 Cross-Encoder 精排，精度最高也最慢'}
        {!useBm25 && !useVector && '未启用任何检索'}
      </div>

      {error && <div className="error">检索失败：{error}</div>}

      {result && (
        <>
          <div className="summary">
            配置 <code>{result.label}</code> · 命中 {result.hits.length} 条 · 端到端 {result.ms}ms
            {sinceDate && (
              <span className="muted"> · 仅看 {sinceDate} 之后修订的内容</span>
            )}
            <span className="muted">
              {' '}
              （{useBm25 && !useVector && '仅BM25'}
              {!useBm25 && useVector && '仅向量'}
              {useBm25 && useVector && !useRerank && 'RRF融合'}
              {useBm25 && useVector && useRerank && '融合+重排'}
              {!useBm25 && !useVector && '无检索'})
            </span>
          </div>
          <div className="hits">
            {result.hits.map((h) => (
              <div key={h.chunk_id} className="hit">
                <div className="hit-head">
                  <span className="rank">#{h.rank}</span>
                  <span className="score" title="相似度 / 重排相关度">
                    {h.score.toFixed(4)}
                  </span>
                  <span className="src">{h.source}</span>
                  {/* 标题 = 看本地库里的整页；wiki 外链降为次要动作。
                      原来这里是标题直接链到 wiki，点一下就跳走，看不到任何正文。 */}
                  <button
                    className="hit-title"
                    onClick={() => openPage(h)}
                    title="查看本地向量库里的整页正文"
                  >
                    {h.page_title}
                  </button>
                  <span className="section">{h.section}</span>
                  <a
                    className="hit-wiki"
                    href={h.url}
                    target="_blank"
                    rel="noreferrer"
                    title="打开 wiki 原文（线上最新版，可能与入库快照不同）"
                  >
                    wiki ↗
                  </a>
                </div>
                {/* 整段命中正文展示。早先这里是 slice(0, 220)：
                    实测单块 480~520 字，被砍到 220 且没有省略号也没有展开，
                    看上去就是「资料不全」。
                    现在优先用 display_text（后端把被行内模板打断的句子接回了一行），
                    拿不到就退回 text —— 那是入库原文，一字未改。 */}
                <div
                  className="hit-text"
                  title="已把被行内模板打断的句子接回一行；入库原文见接口返回的 text 字段"
                >
                  {h.display_text ?? h.text}
                </div>
                <div className="hit-foot">
                  <code>{h.chunk_id}</code>
                  {h.last_revision_ts && <span className="muted">修订 {h.last_revision_ts}</span>}
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {pageReq &&
        // portal 到 body：.retrieve 上有入场动画，动画期间 transform 会让它变成
        // fixed 定位的包含块，弹窗会被关在面板里而不是盖住整个视口。
        createPortal(
          <div className="page-scrim" onClick={closePage}>
            <div
              className="page-modal"
              role="dialog"
              aria-label={`${pageReq.title} 整页正文`}
              onClick={(e) => e.stopPropagation()}
            >
              <header className="page-head">
                <div>
                  <h2>{pageReq.title}</h2>
                  <p className="muted">
                    {page
                      ? `本地库 ${page.chunk_count} 个分片 · ${page.char_count} 字${
                          page.last_revision_ts ? ` · 页面修订 ${page.last_revision_ts}` : ''
                        }`
                      : '　'}
                  </p>
                </div>
                <div className="page-actions">
                  {page?.url && (
                    <a className="page-wiki" href={page.url} target="_blank" rel="noreferrer">
                      wiki 原文 ↗
                    </a>
                  )}
                  <button className="icon-btn" onClick={closePage} aria-label="关闭">
                    ✕
                  </button>
                </div>
              </header>

              <div className="page-body">
                {pageBusy && <p className="muted">正在从本地库取整页…</p>}
                {pageError && <div className="error">取整页失败：{pageError}</div>}
                {page?.sections.map((s, i) => (
                  <section
                    key={`${s.section}-${i}`}
                    className={
                      s.section === (pageReq.section || '正文') ? 'page-section is-hit' : 'page-section'
                    }
                  >
                    <h3>{s.section}</h3>
                    <div className="page-text">{s.text}</div>
                  </section>
                ))}
                {page && (
                  <p className="page-note muted">
                    正文来自本地向量库，与检索结果是同一份入库快照。为便于阅读，被行内模板
                    （图标、链接）打断的句子已接回一行，列表与段落保持原样。入库时短于 40
                    字的碎片已被丢弃，所以这里可能比 wiki 原文略短。
                  </p>
                )}
              </div>
            </div>
          </div>,
          document.body,
        )}
    </div>
  )
}
