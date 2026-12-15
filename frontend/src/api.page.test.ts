/**
 * `getPage` 的守卫：整页正文是从**本地向量库**取的，标题是查询串里的值。
 *
 * ## 为什么这里值得单独测
 *
 * 页面标题是中文、而且 wiki 标题里真的会带 `&` `/` `·` 这类字符。
 * 手工拼 `?title=${title}` 的话，`&` 会被当成参数分隔符 —— 后端拿到的就是
 * 一个被截断的标题，于是返回 404，而界面上写的是「本地库里没有这一页」。
 * 这类错误不抛异常、只在特定标题上出现，靠手测点几个页面是碰不到的。
 *
 * 这里只测纯逻辑（URL 构造 + 失败路径）。弹窗渲染与交互不覆盖：
 * 项目没有 jsdom / testing-library，引入那套依赖的收益抵不上成本
 * （与 `DeliverablePanel.test.ts` 同样的取舍）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getPage } from './api'

afterEach(() => {
  vi.unstubAllGlobals()
})

function stubJson(body: unknown, ok = true, status = 200) {
  const spy = vi.fn(async (_url: RequestInfo | URL, _init?: RequestInit) =>
    ({
      ok,
      status,
      text: async () => JSON.stringify(body),
      json: async () => body,
    }) as unknown as Response,
  )
  vi.stubGlobal('fetch', spy)
  return spy
}

function calledUrl(spy: ReturnType<typeof stubJson>): URL {
  return new URL(String(spy.mock.calls[0][0]), 'http://localhost')
}

describe('getPage 查询串', () => {
  it('中文标题能被后端原样读回', async () => {
    const spy = stubJson({ title: '奔狼的都蓝王朝' })
    await getPage({ title: '奔狼的都蓝王朝', game: 'sr' })

    const url = calledUrl(spy)
    expect(url.pathname).toBe('/api/page')
    expect(url.searchParams.get('title')).toBe('奔狼的都蓝王朝')
    expect(url.searchParams.get('game')).toBe('sr')
  })

  it('标题里的 & 与 / 不会把查询串拆坏', async () => {
    // wiki 标题真的会带这些字符。拼错的话后端收到的是截断的标题，
    // 表现为「本地库里没有这一页」—— 界面上看不出是编码问题。
    const spy = stubJson({})
    await getPage({ title: 'A&B/C', game: 'sr' })

    const url = calledUrl(spy)
    expect(url.searchParams.get('title')).toBe('A&B/C')
    expect(url.searchParams.getAll('title')).toHaveLength(1)
  })

  it('不传 variant 时不往查询串里塞空值', async () => {
    const spy = stubJson({})
    await getPage({ title: '虫网', game: 'sr' })

    expect(calledUrl(spy).searchParams.has('variant')).toBe(false)
  })

  it('传了 variant 就带上', async () => {
    const spy = stubJson({})
    await getPage({ title: '虫网', game: 'sr', variant: 'b3' })

    expect(calledUrl(spy).searchParams.get('variant')).toBe('b3')
  })
})

describe('getPage 失败路径', () => {
  it('库里没这一页时抛错，错误里带状态码', async () => {
    stubJson({ detail: '本地库里没有这一页' }, false, 404)
    await expect(getPage({ title: '不存在的页面', game: 'sr' })).rejects.toThrow(/404/)
  })

  it('后端挂掉时也抛错而不是静默返回空页', async () => {
    stubJson({ detail: 'boom' }, false, 500)
    await expect(getPage({ title: '虫网', game: 'sr' })).rejects.toThrow(/500/)
  })
})
