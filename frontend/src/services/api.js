import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const client = axios.create({ baseURL: API_BASE_URL, timeout: 120000 })

export function getErrorMessage(err, fallback = 'Something went wrong.') {
  if (err?.code === 'ERR_CANCELED') return ''
  if (!err.response) {
    return err.code === 'ECONNABORTED'
      ? 'The request timed out. Please try again.'
      : 'Cannot reach the Aegis server. Is the backend running?'
  }
  const detail = err.response.data?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail.map((item) => item?.msg || JSON.stringify(item)).join('; ')
  }
  if (detail && typeof detail === 'object') return detail.message || JSON.stringify(detail)
  return `${fallback} (HTTP ${err.response.status})`
}

export function normalizeVerifyResponse(data) {
  const num = (value) => (typeof value === 'number' ? value : null)
  const normalizeModality = (raw, fallbackScore = null, fallbackThreshold = null, includeMargin = false) => {
    const score = num(raw?.score ?? fallbackScore)
    return {
      status: raw?.status ?? (score !== null ? 'ran' : 'error'),
      verdict: raw?.verdict ?? null,
      score,
      threshold: num(raw?.threshold_used ?? fallbackThreshold),
      frames: num(raw?.frames_analyzed),
      chunks: num(raw?.chunks_analyzed),
      windows: Array.isArray(raw?.windows) ? raw.windows.filter((window) => typeof window?.start === 'number' && typeof window?.end === 'number' && typeof window?.score === 'number') : [],
      modelLabel: raw?.model_label ?? null,
      calibration: raw?.calibration_status ?? null,
      uncertainMargin: includeMargin ? num(raw?.uncertain_margin) : null,
      thresholdValidationMatchesRuntime: typeof raw?.threshold_validation_matches_runtime === 'boolean'
        ? raw.threshold_validation_matches_runtime
        : null,
    }
  }

  const c2pa = data.c2pa_status ?? 'ABSENT'
  const onChainMatch = Boolean(data.on_chain_match)
  const resolvedEarlier = c2pa !== 'ABSENT' || onChainMatch
  const visual = normalizeModality(data.visual, data.ai_score, data.threshold_used)
  const audio = normalizeModality(data.audio ?? { status: 'not_applicable' }, null, null, true)
  const detectorsPresent = Boolean(data.visual || data.audio) || visual.score !== null
  const signerRaw = data.signer && typeof data.signer === 'object' ? data.signer : null
  const signer = signerRaw ? {
    issuer: typeof signerRaw.issuer === 'string' ? signerRaw.issuer.slice(0, 200) : '',
    commonName: typeof signerRaw.common_name === 'string' ? signerRaw.common_name.slice(0, 200) : '',
    alg: typeof signerRaw.alg === 'string' ? signerRaw.alg.slice(0, 50) : '',
    certSerialNumber: typeof signerRaw.cert_serial_number === 'string' ? signerRaw.cert_serial_number.slice(0, 100) : '',
    certSha256: typeof signerRaw.cert_sha256 === 'string' ? signerRaw.cert_sha256.slice(0, 64) : '',
  } : null

  let layer3 = 'error'
  if (detectorsPresent) layer3 = 'ran'
  else if (resolvedEarlier) layer3 = 'not_needed'

  return {
    verdict: data.verdict ?? 'INCONCLUSIVE',
    reason: data.reason ?? '',
    c2pa,
    onChainMatch,
    registryApplicable: data.registry_status !== 'NOT_APPLICABLE',
    mediaType: data.media_type ?? 'image',
    visual,
    audio,
    triggeredBy: Array.isArray(data.triggered_by) ? data.triggered_by : [],
    diagnosis: data.diagnosis ?? null,
    audioAssessed: Boolean(data.audio_assessed),
    durationSeconds: typeof data.media_duration_seconds === 'number' ? data.media_duration_seconds : null,
    detectorReason: data.detector_reason ?? '',
    layer3,
    signer,
    signerTrust: typeof data.signer_trust === 'string' ? data.signer_trust : null,
    declaredAiGenerated: typeof data.declared_ai_generated === 'boolean' ? data.declared_ai_generated : null,
    provenanceNote: typeof data.provenance_note === 'string' ? data.provenance_note.slice(0, 1000) : '',
  }
}

export function normalizeExplainResponse(data) {
  const isNumber = (value) => typeof value === 'number' && Number.isFinite(value)
  const isBase64 = (value) => typeof value === 'string' && /^[A-Za-z0-9+/=]+$/.test(value)
  const grid = data?.grid
  const items = Array.isArray(data?.items) ? data.items.flatMap((item) => {
    if (
      !isNumber(item?.score) || item.score < 0 || item.score > 1 ||
      !isNumber(item?.raw_peak) || item.raw_peak < 0 ||
      !['face', 'center'].includes(item?.crop_kind) ||
      typeof item?.no_positive_evidence !== 'boolean' ||
      !isBase64(item?.crop_jpeg_b64) ||
      !isBase64(item?.heatmap_png_b64) ||
      !isBase64(item?.overlay_jpeg_b64)
    ) return []

    return [{
      frameIndex: Number.isInteger(item.frame_index) ? item.frame_index : null,
      timestamp: isNumber(item.timestamp) && item.timestamp >= 0 ? item.timestamp : null,
      score: item.score,
      cropKind: item.crop_kind,
      rawPeak: item.raw_peak,
      noPositiveEvidence: item.no_positive_evidence,
      cropUrl: `data:image/jpeg;base64,${item.crop_jpeg_b64}`,
      heatmapUrl: `data:image/png;base64,${item.heatmap_png_b64}`,
      overlayUrl: `data:image/jpeg;base64,${item.overlay_jpeg_b64}`,
    }]
  }) : []

  return {
    method: typeof data?.method === 'string' ? data.method : 'Grad-CAM (ViT token-grid variant, last encoder layer)',
    target: typeof data?.target === 'string' ? data.target : 'synthetic-score logit',
    grid: Number.isInteger(grid) && grid > 0 ? grid : null,
    modelLabel: typeof data?.model_label === 'string' ? data.model_label : null,
    caveat: typeof data?.caveat === 'string' ? data.caveat : '',
    items,
  }
}

export function normalizeRegisterResponse(data) {
  const artifactId = typeof data.artifact_id === 'string' && /^[a-f0-9]{32}$/.test(data.artifact_id)
    ? data.artifact_id
    : null
  const isDownloadPath = (value, kind) => (
    artifactId && value === `/api/v1/registration/${artifactId}/${kind}`
      ? `${API_BASE_URL}${value}`
      : null
  )
  return {
    blockNumber: data.block_number ?? null,
    falconKeyHash: data.falcon_key_hash ?? '',
    manifestHash: data.manifest_hash ?? '',
    explorerUrl: data.explorer_url ?? '',
    message: data.message ?? '',
    artifactId,
    mediaDownloadUrl: isDownloadPath(data.media_download_url, 'media'),
    reportDownloadUrl: isDownloadPath(data.report_download_url, 'report'),
  }
}

export async function verifyMedia(file, { onProgress, signal } = {}) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await client.post('/api/v1/verify', formData, {
    timeout: 180000,
    signal,
    onUploadProgress: (event) => {
      if (onProgress && event.total) onProgress(Math.round((event.loaded * 100) / event.total))
    },
  })
  return normalizeVerifyResponse(response.data)
}

export async function explainMedia(file, { signal } = {}) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await client.post('/api/v1/explain', formData, {
    timeout: 180000,
    signal,
  })
  return normalizeExplainResponse(response.data)
}

export async function downloadReport(file, { signal } = {}) {
  const formData = new FormData()
  formData.append('file', file)
  try {
    const response = await client.post('/api/v1/report', formData, {
      responseType: 'blob',
      timeout: 240000,
      signal,
    })
    const match = /filename="?([A-Za-z0-9._-]+)"?/.exec(response.headers['content-disposition'] || '')
    return { blob: response.data, filename: match ? match[1] : 'aegis-report.pdf' }
  } catch (error) {
    if (typeof Blob !== 'undefined' && error.response?.data instanceof Blob) {
      try {
        error.response.data = JSON.parse(await error.response.data.text())
      } catch {
        // Keep the original response when the server body is not JSON.
      }
    }
    throw error
  }
}

export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export async function registerMedia(file) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await client.post('/api/v1/register', formData)
  return normalizeRegisterResponse(response.data)
}
