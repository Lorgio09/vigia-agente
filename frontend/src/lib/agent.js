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

// Lo inverso: muestra los tramos propuestos en el campo de corrección.
export function formatSegments(tramos) {
  return (tramos ?? []).map(t => `${t.inicio_s}-${t.fin_s}`).join(', ')
}
