import { describe, expect, it } from 'vitest'
import { formatSegments, parseSegments } from './agent.js'

describe('parseSegments', () => {
  it('lee varios tramos con espacios y decimales con punto', () => {
    expect(parseSegments('2-4, 6.5 - 8')).toEqual([
      { inicio_s: 2, fin_s: 4 },
      { inicio_s: 6.5, fin_s: 8 },
    ])
  })

  it('rechaza texto vacío, formato raro e inicio >= fin', () => {
    expect(() => parseSegments('')).toThrow()
    expect(() => parseSegments('dos a cuatro')).toThrow()
    expect(() => parseSegments('4-2')).toThrow()
  })

  it('formatSegments y parseSegments son inversos', () => {
    const tramos = [{ inicio_s: 0, fin_s: 2 }, { inicio_s: 4, fin_s: 5 }]
    expect(parseSegments(formatSegments(tramos))).toEqual(tramos)
  })
})
