import { describe, expect, it } from 'vitest'
import { describeSteps, formatSegments, parseSegments } from './agent.js'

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

describe('describeSteps', () => {
  // Eventos tomados de una ejecución real (caso 1), recortados.
  const eventos = [
    { t: '2026-12-08T18:19:23.628+00:00', tipo: 'entrada', mensaje: 'Revisa este video', video: { nombre: 'clip_demo.avi' } },
    { t: '2026-12-08T18:19:34.511+00:00', tipo: 'router', intento: 1, validado: { ruta: 'analizar_video' } },
    { t: '2026-12-08T18:19:37.520+00:00', tipo: 'decision', intento: 1, validado: { accion: 'ejecutar' } },
    { t: '2026-12-08T18:19:40.826+00:00', tipo: 'herramienta', nombre: 'analizar_video',
      resultado: { veredicto: 'sospechoso', tramos_analizados: 3, tramos_sospechosos: [{}, {}, {}] } },
    { t: '2026-12-08T18:19:43.115+00:00', tipo: 'decision', intento: 1, validado: { accion: 'responder' } },
    { t: '2026-12-08T18:19:43.115+00:00', tipo: 'respuesta', estado: 'esperando_aprobacion' },
    { t: '2026-12-08T18:23:06.439+00:00', tipo: 'decision_humana', decision: 'aprobar', estado: 'registrado' },
  ]

  it('convierte cada evento en un paso legible, en orden', () => {
    const steps = describeSteps(eventos)
    expect(steps.map(s => s.titulo)).toEqual(['Pedido', 'Router', 'Especialista', 'Herramienta',
      'Especialista', 'Respuesta', 'Decisión humana'])
    expect(steps[1].detalle).toBe('elige la ruta «Análisis de video»')
    expect(steps[3].detalle).toBe('analizar_video → sospechoso, 3 de 3 tramos sobre el umbral')
    expect(steps[6].detalle).toBe('Aprobado')
  })

  it('muestra fallos del LLM y de la herramienta', () => {
    const steps = describeSteps([
      { t: 'x', tipo: 'router', intento: 1, error: 'json' },
      { t: 'x', tipo: 'herramienta', nombre: 'analizar_video', error: 'servicio', detalle: 'API caída' },
    ])
    expect(steps[0].detalle).toContain('no válida')
    expect(steps[1].detalle).toBe('analizar_video falló: API caída')
    expect(steps[0].hora).toBe('')
  })

  it('tolera un registro sin eventos', () => {
    expect(describeSteps(undefined)).toEqual([])
  })
})
