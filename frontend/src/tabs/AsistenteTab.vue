<script setup>
// Pestaña "Asistente" (proyecto final de Lorgio): conversa con el agente de
// agent/server.py. El agente decide la ruta y las herramientas; esta vista
// solo envía el pedido, muestra la respuesta y recoge la decisión humana
// cuando el agente propone registrar un incidente (patrón Human in the loop).
import { computed, ref } from 'vue'
import { useAgent } from '../composables/useAgent.js'
import { ESTADOS, RUTAS, describeSteps, formatSegments, parseSegments } from '../lib/agent.js'

const MAX_CHARS = 500
// Ejemplos de los casos de prueba del diseño, para probar rápido en la demo.
const EXAMPLES = [
  'Revisa este video',
  '¿Qué tan preciso es el modo interior?',
  'Revisa si hubo un asalto',
  '¿Quién es la persona del video?',
]

const agent = useAgent()
const message = ref('')
const file = ref(null)
const fileInput = ref(null)
const loading = ref(false)
const error = ref('')
// Cada entrada: { role: 'user' | 'agent', text, file?, estado?, ruta?, runId?,
// steps?, stepsError? }. steps se llena al pulsar «ver pasos».
const history = ref([])
// Incidente pendiente: { runId, propuesta }. Solo hay uno a la vez.
const pending = ref(null)
const correcting = ref(false)
const segmentsText = ref('')
const note = ref('')
const decisionError = ref('')

const canSend = computed(() => !loading.value && message.value.trim().length > 0
  && message.value.length <= MAX_CHARS)

function pickFile(event) {
  file.value = event.target.files[0] ?? null
}

function clearFile() {
  file.value = null
  if (fileInput.value) fileInput.value.value = ''
}

async function send() {
  if (!canSend.value) return
  const text = message.value.trim()
  const video = file.value
  history.value.push({ role: 'user', text, file: video?.name })
  message.value = ''
  clearFile()
  error.value = ''
  pending.value = null
  loading.value = true
  try {
    const result = await agent.ask(text, video)
    history.value.push({ role: 'agent', text: result.mensaje, estado: result.estado,
      ruta: result.ruta, runId: result.run_id })
    if (result.estado === 'esperando_aprobacion') {
      pending.value = { runId: result.run_id, propuesta: result.propuesta }
      resetDecision()
    }
  } catch (cause) {
    error.value = cause.message
  } finally {
    loading.value = false
  }
}

// Muestra u oculta los pasos de una ejecución. Se piden al servidor cada vez
// que se abren, así incluyen la decisión humana si se aprobó después.
async function toggleSteps(entry) {
  if (entry.steps) {
    entry.steps = null
    return
  }
  entry.stepsError = ''
  try {
    const run = await agent.getRun(entry.runId)
    entry.steps = describeSteps(run.eventos)
  } catch (cause) {
    entry.stepsError = cause.message
  }
}

function resetDecision() {
  correcting.value = false
  segmentsText.value = formatSegments(pending.value?.propuesta.tramos)
  note.value = ''
  decisionError.value = ''
}

async function decide(decision) {
  decisionError.value = ''
  const payload = { decision, nota: note.value }
  if (decision === 'corregir') {
    try {
      payload.tramos = parseSegments(segmentsText.value)
    } catch (cause) {
      decisionError.value = cause.message
      return
    }
  }
  try {
    const outcome = await agent.decide(pending.value.runId, payload)
    history.value.push({ role: 'agent', text: outcome.mensaje, estado: outcome.estado,
      runId: pending.value.runId })
    if (outcome.estado === 'esperando_aprobacion') {
      // Corrección: se vuelve a mostrar la propuesta con los tramos nuevos.
      pending.value = { runId: pending.value.runId, propuesta: outcome.propuesta }
      resetDecision()
    } else {
      pending.value = null
    }
  } catch (cause) {
    decisionError.value = cause.message
  }
}
</script>

<template>
  <section class="tab-content">
    <div class="section-heading">
      <div><p class="eyebrow">Agente de IA</p><h2>Asistente de revisión</h2></div>
      <p class="muted">Pide revisar una grabación o pregunta sobre Vigía</p>
    </div>

    <div class="chat card" aria-live="polite">
      <p v-if="!history.length" class="muted">
        Ejemplo: sube un video y escribe «revisa este video». El asistente elige el modo,
        llama al clasificador de Vigía y te pide aprobación antes de registrar un incidente.
      </p>
      <div v-for="(entry, index) in history" :key="index" class="bubble" :class="entry.role">
        <p v-if="entry.role === 'agent'" class="meta">
          <span class="state" :class="entry.estado">{{ ESTADOS[entry.estado] ?? entry.estado }}</span>
          <span v-if="entry.ruta"> · {{ RUTAS[entry.ruta] ?? entry.ruta }}</span>
          <template v-if="entry.runId">
            · <button type="button" class="link" @click="toggleSteps(entry)">{{ entry.steps ? 'ocultar pasos' : 'ver pasos' }}</button>
            · <a :href="agent.runUrl(entry.runId)" target="_blank" rel="noopener">JSON</a>
          </template>
        </p>
        <p class="text">{{ entry.text }}</p>
        <ol v-if="entry.steps" class="steps" aria-label="Pasos del agente">
          <li v-for="(step, i) in entry.steps" :key="i" :class="step.tipo">
            <span class="step-time">{{ step.hora }}</span>
            <strong>{{ step.titulo }}</strong>
            <span>{{ step.detalle }}</span>
          </li>
        </ol>
        <p v-if="entry.stepsError" class="error" role="alert">{{ entry.stepsError }}</p>
        <p v-if="entry.file" class="meta">📎 {{ entry.file }}</p>
      </div>
      <div v-if="loading" class="loading-line" role="status"><span class="spinner" /> El asistente está trabajando… (puede tardar hasta un minuto)</div>
    </div>

    <section v-if="pending" class="card approval" aria-label="Aprobación del incidente">
      <p class="eyebrow">Tu decisión</p>
      <p class="muted">Modo {{ pending.propuesta.modo }} · umbral {{ pending.propuesta.umbral }}
        <span v-if="pending.propuesta.corregido"> · tramos corregidos por ti</span></p>
      <table>
        <thead><tr><th>Inicio</th><th>Fin</th><th>Probabilidad</th></tr></thead>
        <tbody>
          <tr v-for="(t, index) in pending.propuesta.tramos" :key="index">
            <td>{{ t.inicio_s }} s</td><td>{{ t.fin_s }} s</td>
            <td>{{ t.probabilidad == null ? '—' : (t.probabilidad * 100).toFixed(1) + ' %' }}</td>
          </tr>
        </tbody>
      </table>
      <label v-if="correcting" class="field">Tramos corregidos (segundos, ej. 2-4, 6.5-8)
        <input v-model="segmentsText" type="text" />
      </label>
      <label class="field">Nota (opcional)
        <input v-model="note" type="text" maxlength="500" />
      </label>
      <div class="actions">
        <template v-if="!correcting">
          <button type="button" class="button" @click="decide('aprobar')">Aprobar y registrar</button>
          <button type="button" @click="correcting = true">Corregir tramos</button>
          <button type="button" @click="decide('rechazar')">Rechazar</button>
        </template>
        <template v-else>
          <button type="button" class="button" @click="decide('corregir')">Guardar corrección</button>
          <button type="button" @click="resetDecision">Cancelar</button>
        </template>
      </div>
      <p v-if="decisionError" class="error" role="alert">{{ decisionError }}</p>
    </section>

    <form class="composer card" @submit.prevent="send">
      <div class="examples">
        <button v-for="example in EXAMPLES" :key="example" type="button" class="chip"
          :disabled="loading" @click="message = example">{{ example }}</button>
      </div>
      <textarea v-model="message" rows="2" :maxlength="MAX_CHARS" placeholder="Escribe tu pedido…"
        aria-label="Mensaje para el asistente" @keydown.enter.exact.prevent="send" />
      <div class="composer-row">
        <label class="file">
          <input ref="fileInput" type="file" accept=".mp4,.avi,.mov" :disabled="loading" @change="pickFile" />
        </label>
        <button v-if="file" type="button" class="link" @click="clearFile">Quitar video</button>
        <span class="muted counter">{{ message.length }}/{{ MAX_CHARS }}</span>
        <button type="submit" class="button" :disabled="!canSend">Enviar</button>
      </div>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </form>
  </section>
</template>

<style scoped>
.chat { display: flex; flex-direction: column; gap: 12px; min-height: 160px; }
.bubble { max-width: 85%; padding: 10px 14px; border-radius: 12px; border: 1px solid var(--border); }
.bubble.user { align-self: flex-end; background: color-mix(in srgb, var(--accent) 10%, var(--surface)); }
.bubble.agent { align-self: flex-start; background: var(--surface); }
.text { margin: 0; white-space: pre-line; }
.meta { margin: 0 0 4px; font-size: .8rem; color: var(--muted); }
.meta a { color: var(--accent); }
.state { font-weight: 700; }
.state.error { color: var(--danger); }
.state.esperando_aprobacion, .state.pedir_info { color: var(--warn, #b7791f); }
.state.registrado, .state.respondido { color: var(--ok, #2e7d4f); }
.approval table { border-collapse: collapse; margin: 8px 0; }
.approval th, .approval td { text-align: left; padding: 4px 16px 4px 0; border-bottom: 1px solid var(--border); }
.field { display: flex; flex-direction: column; gap: 4px; font-size: .85rem; color: var(--muted); margin-top: 8px; }
.field input, textarea { font: inherit; padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); color: var(--text); }
textarea { width: 100%; resize: vertical; }
.actions, .composer-row, .examples { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
.examples { margin: 0 0 10px; }
.chip { font-size: .8rem; padding: 4px 10px; border-radius: 999px; }
.counter { margin-left: auto; }
.meta .link { font-size: inherit; padding: 0; border: 0; background: none; color: var(--accent); cursor: pointer; text-decoration: underline; }
.steps { list-style: none; margin: 10px 0 0; padding: 10px 0 0; border-top: 1px solid var(--border); display: grid; gap: 4px; font-size: .85rem; }
.steps li { display: grid; grid-template-columns: 70px 120px 1fr; gap: 8px; }
.step-time { color: var(--muted); font-variant-numeric: tabular-nums; }
.steps .router strong, .steps .decision_humana strong { color: var(--accent); }
.steps .error strong { color: var(--danger); }
</style>
