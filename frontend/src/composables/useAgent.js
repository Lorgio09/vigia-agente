// Cliente del servicio del agente (agent/server.py, puerto 8001).
// Es aparte de useApi.js porque habla con otro servicio y otros endpoints.
import { AGENT_URL } from '../config.js'

async function request(path, options) {
  let response
  try {
    response = await fetch(`${AGENT_URL}${path}`, options)
  } catch {
    throw new Error('No se pudo conectar con el asistente. Inícialo con: uvicorn agent.server:app --port 8001')
  }
  if (!response.ok) {
    let detail
    try {
      detail = (await response.json()).detail
    } catch {
      detail = null
    }
    throw new Error(typeof detail === 'string' ? detail : `El asistente respondió ${response.status}.`)
  }
  return response.json()
}

export function useAgent() {
  return {
    // Mensaje y video opcional en multipart, como espera POST /agent.
    ask: (message, file) => {
      const body = new FormData()
      body.append('mensaje', message)
      if (file) body.append('file', file)
      return request('/agent', { method: 'POST', body })
    },
    // Decisión humana: { decision, tramos?, nota? }.
    decide: (runId, payload) => request(`/agent/runs/${encodeURIComponent(runId)}/decision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
    // Registro guardado de una ejecución; la pestaña lo usa para listar los pasos.
    getRun: runId => request(`/agent/runs/${encodeURIComponent(runId)}`),
    // Enlace al registro completo en JSON.
    runUrl: runId => `${AGENT_URL}/agent/runs/${encodeURIComponent(runId)}`,
  }
}
