// Funciones puras de la pestaña Asistente (proyecto final de Lorgio).
// Están aparte del componente para poder probarlas con vitest sin navegador.

// Texto de cada estado que devuelve el servicio del agente (agent/agent.py).
export const ESTADOS = {
  respondido: 'Respondido',
  pedir_info: 'Necesito más información',
  esperando_aprobacion: 'Esperando tu aprobación',
  error: 'Error',
  registrado: 'Incidente registrado',
  rechazado: 'No registrado',
}

// Nombre legible de la ruta que eligió el router (patrón 7).
export const RUTAS = {
  analizar_video: 'Análisis de video',
  consulta_sistema: 'Consulta sobre Vigía',
  fuera_de_alcance: 'Fuera de alcance',
}

// Convierte "2-4, 6-8" en [{ inicio_s: 2, fin_s: 4 }, ...]. Es el formato
// con el que la persona corrige los tramos antes de aprobar. La coma separa
// tramos, así que los decimales van con punto (2.5-4). Lanza Error si
// algún tramo no tiene inicio < fin: mejor avisar acá que mandar basura al
// backend (que de todos modos vuelve a validar contra la duración real).
export function parseSegments(text) {
  const parts = String(text ?? '').split(',').map(part => part.trim()).filter(Boolean)
  if (!parts.length) throw new Error('Escribe al menos un tramo, por ejemplo 2-4.')
  return parts.map((part) => {
    const match = part.match(/^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$/)
    if (!match) throw new Error(`Tramo no válido: "${part}". Usa inicio-fin en segundos.`)
    const [start, end] = [Number(match[1]), Number(match[2])]
    if (!(start < end)) throw new Error(`En "${part}" el inicio debe ser menor que el fin.`)
    return { inicio_s: start, fin_s: end }
  })
}

// Qué hace cada acción que el LLM puede elegir (DECISION_SCHEMA en agent.py).
const ACCIONES = {
  ejecutar: 'ejecutar una herramienta',
  responder: 'responder',
  pedir_info: 'pedir información',
}

// Cómo se nombra la decisión humana en la lista de pasos.
const DECISIONES = { aprobar: 'Aprobado', corregir: 'Tramos corregidos', rechazar: 'Rechazado' }

// Hora local HH:MM:SS a partir del ISO en UTC que guarda el registro.
function clock(iso) {
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleTimeString('es-BO', { hour12: false })
}

// Resume el resultado de una herramienta en una línea. Para analizar_video
// muestra el veredicto y cuántos tramos marcó; para las demás basta saber
// que respondió (el detalle completo sigue en el JSON del registro).
function toolSummary(event) {
  if (event.error) return `${event.nombre} falló: ${event.detalle ?? event.error}`
  const output = event.resultado
  if (output && output.veredicto) {
    const marked = output.tramos_sospechosos?.length ?? 0
    return `${event.nombre} → ${output.veredicto}, ${marked} de ${output.tramos_analizados} tramos sobre el umbral`
  }
  return `${event.nombre} → respondió`
}

// Convierte los eventos del registro (agent/run_log.py) en pasos legibles
// para mostrarlos en el chat. Así la demo enseña la ruta, cada decisión del
// LLM, la herramienta y la aprobación humana sin abrir el JSON crudo.
// Devuelve [{ tipo, hora, titulo, detalle }]; ignora eventos desconocidos.
export function describeSteps(eventos) {
  const steps = []
  for (const event of eventos ?? []) {
    const hora = clock(event.t)
    const add = (titulo, detalle) => steps.push({ tipo: event.tipo, hora, titulo, detalle })
    if (event.tipo === 'entrada') {
      add('Pedido', event.video ? `«${event.mensaje}» con el video ${event.video.nombre}` : `«${event.mensaje}»`)
    } else if (event.tipo === 'router') {
      if (event.validado) add('Router', `elige la ruta «${RUTAS[event.validado.ruta] ?? event.validado.ruta}»`)
      else add('Router', 'respuesta no válida del LLM, se reintenta')
    } else if (event.tipo === 'decision') {
      const accion = event.validado?.accion
      if (accion) add('Especialista', `el LLM decide ${ACCIONES[accion] ?? accion}`)
      else add('Especialista', 'respuesta no válida del LLM, se reintenta')
    } else if (event.tipo === 'herramienta') {
      add('Herramienta', toolSummary(event))
    } else if (event.tipo === 'error') {
      add('Error', event.detalle ?? event.tipo_error ?? 'error del asistente')
    } else if (event.tipo === 'respuesta') {
      add('Respuesta', ESTADOS[event.estado] ?? event.estado)
    } else if (event.tipo === 'decision_humana') {
      const texto = DECISIONES[event.decision] ?? event.decision
      add('Decisión humana', event.error ? `${texto}: no se pudo aplicar (${event.error})` : texto)
    }
  }
  return steps
}

// Lo inverso: muestra los tramos propuestos en el campo de corrección.
export function formatSegments(tramos) {
  return (tramos ?? []).map(t => `${t.inicio_s}-${t.fin_s}`).join(', ')
}
