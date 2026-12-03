import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, Cpu, Database, Eye, KeyRound, Mic, MinusCircle, ShieldCheck, XCircle } from 'lucide-react'
import { downloadReport, explainMedia, getErrorMessage, saveBlob, verifyMedia } from '../services/api'
import DropZone from './DropZone'
import { IMAGE_TYPES, VIDEO_TYPES, isVideoFile } from './fileTypes'
import AudioTimeline from './AudioTimeline'
import DiagnosisBadge from './DiagnosisBadge'
import HeatmapPanel from './HeatmapPanel'
import VerdictBadge from './VerdictBadge'

const ACCEPTED = [...IMAGE_TYPES, ...VIDEO_TYPES]

function ModalityRow({ icon: Icon, label, unit, modality }) {
  if (modality.status === 'ran') {
    const count = modality.frames ?? modality.chunks
    return (
      <div className="space-y-1">
        <div className="flex items-center gap-2 font-mono text-[10px] tracking-[0.12em] text-slate-500"><Icon className="h-4 w-4 text-purple-300" />{label}</div>
        <p className="text-sm font-semibold text-slate-200">Score {modality.score.toFixed(2)}{modality.threshold !== null && <span className="font-normal text-slate-500"> · threshold {modality.threshold.toFixed(2)}</span>}</p>
        <div className="h-1.5 overflow-hidden rounded-full bg-slate-800"><div className="h-full rounded-full bg-purple-300" style={{ width: `${Math.round(modality.score * 100)}%` }} /></div>
        {count !== null && count !== undefined && <p className="text-xs text-slate-500">{count} {unit} analyzed</p>}
      </div>
    )
  }
  if (modality.status === 'not_applicable') return <span className="status-muted">Not applicable</span>
  if (modality.status === 'no_audio_track') return <span className="status-muted">No audio track</span>
  if (modality.status === 'no_usable_audio') return <span className="status-muted">No usable speech (silent or too short)</span>
  if (modality.status === 'disabled') return <span className="status-warn"><AlertTriangle /> Detector offline</span>
  return <span className="status-warn"><AlertTriangle /> Analysis failed</span>
}

export default function VerifyView() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const requestId = useRef(0)
  const abortRef = useRef(null)
  const [explanation, setExplanation] = useState(null)
  const [explainLoading, setExplainLoading] = useState(false)
  const [explainError, setExplainError] = useState(null)
  const [reportLoading, setReportLoading] = useState(false)
  const [reportError, setReportError] = useState(null)
  const explainRequestId = useRef(0)
  const reportRequestId = useRef(0)
  const explainAbortRef = useRef(null)
  const reportAbortRef = useRef(null)

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview)
  }, [preview])

  useEffect(() => () => {
    requestId.current += 1
    explainRequestId.current += 1
    reportRequestId.current += 1
    abortRef.current?.abort()
    explainAbortRef.current?.abort()
    reportAbortRef.current?.abort()
  }, [])

  const handleFile = (nextFile, validationError) => {
    requestId.current += 1
    explainRequestId.current += 1
    reportRequestId.current += 1
    abortRef.current?.abort()
    explainAbortRef.current?.abort()
    reportAbortRef.current?.abort()
    setResult(null)
    setExplanation(null)
    setLoading(false)
    setExplainLoading(false)
    setReportLoading(false)
    setExplainError(null)
    setReportError(null)
    setProgress(0)
    setError(validationError)
    if (validationError) {
      setFile(null)
      setPreview(null)
      return
    }
    setFile(nextFile)
    setPreview(URL.createObjectURL(nextFile))
  }

  const handleVerify = async () => {
    if (!file) return
    explainRequestId.current += 1
    reportRequestId.current += 1
    explainAbortRef.current?.abort()
    reportAbortRef.current?.abort()
    setExplanation(null)
    setExplainLoading(false)
    setReportLoading(false)
    setExplainError(null)
    setReportError(null)
    const id = ++requestId.current
    const controller = new AbortController()
    abortRef.current = controller
    setLoading(true)
    setProgress(0)
    setError(null)
    try {
      const nextResult = await verifyMedia(file, { onProgress: setProgress, signal: controller.signal })
      if (id === requestId.current) setResult(nextResult)
    } catch (requestError) {
      if (id === requestId.current && requestError?.code !== 'ERR_CANCELED') setError(getErrorMessage(requestError, 'Verification service failed.'))
    } finally {
      if (id === requestId.current) setLoading(false)
    }
  }

  const handleExplain = async () => {
    if (!file) return
    const id = ++explainRequestId.current
    explainAbortRef.current?.abort()
    const controller = new AbortController()
    explainAbortRef.current = controller
    setExplainLoading(true)
    setExplainError(null)
    setExplanation(null)
    try {
      const nextExplanation = await explainMedia(file, { signal: controller.signal })
      if (id === explainRequestId.current) setExplanation(nextExplanation)
    } catch (requestError) {
      if (id === explainRequestId.current && requestError?.code !== 'ERR_CANCELED') {
        setExplainError(getErrorMessage(requestError, 'Visual explanation failed.'))
      }
    } finally {
      if (id === explainRequestId.current) setExplainLoading(false)
    }
  }

  const handleReport = async () => {
    if (!file) return
    const id = ++reportRequestId.current
    reportAbortRef.current?.abort()
    const controller = new AbortController()
    reportAbortRef.current = controller
    setReportLoading(true)
    setReportError(null)
    try {
      const report = await downloadReport(file, { signal: controller.signal })
      if (id === reportRequestId.current) saveBlob(report.blob, report.filename)
    } catch (requestError) {
      if (id === reportRequestId.current && requestError?.code !== 'ERR_CANCELED') {
        setReportError(getErrorMessage(requestError, 'Report generation failed.'))
      }
    } finally {
      if (id === reportRequestId.current) setReportLoading(false)
    }
  }

  const video = file ? isVideoFile(file) : false
  const buttonLabel = !loading ? 'Verify provenance' : progress < 100 ? `Uploading ${progress}%` : video ? 'Analyzing frames and audio...' : 'Running verification...'

  return (
    <section className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-4 py-8 sm:px-8 lg:grid-cols-[minmax(300px,0.8fr)_minmax(0,1.2fr)] lg:py-12">
      <div className="space-y-5">
        <div className="max-w-xl"><p className="eyebrow">Three-layer media analysis</p><h1 className="mt-3 font-display text-4xl font-semibold tracking-tight text-slate-100 sm:text-5xl">See what the file can prove.</h1><p className="mt-4 text-sm leading-6 text-slate-400">Aegis checks embedded provenance first, then the Polygon registry, and only uses visual and audio detectors when those signals are unavailable.</p></div>
        <div className="panel space-y-4">
          <div><p className="eyebrow">Input asset</p><h2 className="mt-2 text-lg font-semibold text-slate-100">Verify provenance</h2></div>
          <DropZone onFile={handleFile} accepted={ACCEPTED} fileName={file?.name} label="Choose or drop an image or video" hint="Images: JPG, PNG, WEBP up to 15 MB · Videos: MP4, MOV, WEBM up to 50 MB and 2 minutes" />
          {preview && <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">{video ? <video src={preview} controls muted playsInline className="h-48 w-full object-cover" /> : <img src={preview} alt="Selected media preview" className="h-48 w-full object-cover" />}</div>}
          <button type="button" onClick={handleVerify} disabled={!file || loading} className="button-primary w-full">{buttonLabel}</button>
          {error && <div role="alert" className="alert-error">{error}</div>}
        </div>
      </div>

      <div className="min-h-[28rem]">
        {result ? <div className="panel space-y-6">
          <div className="space-y-3 border-b border-slate-800 pb-5"><p className="eyebrow">Assessment</p>{result.diagnosis ? <><DiagnosisBadge diagnosis={result.diagnosis} audioAssessed={result.audioAssessed} /><div><p className="mb-1 text-[10px] font-mono tracking-[0.14em] text-slate-500">DETECTOR VERDICT</p><VerdictBadge verdict={result.verdict} /></div></> : <VerdictBadge verdict={result.verdict} />}{result.triggeredBy.length > 0 && <p className="text-xs text-slate-400">Flagged by: {result.triggeredBy.join(' and ')}. Either detector can flag the file.</p>}</div>
          {result.reason && <p className="rounded-xl border border-slate-800 bg-slate-950/75 p-4 text-sm leading-6 text-slate-300">{result.reason}</p>}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <article className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4"><div className="mb-3 flex items-center gap-2 font-mono text-[10px] tracking-[0.16em] text-slate-500"><KeyRound className="h-4 w-4 text-cyan-300" />LAYER 1 · C2PA</div>{result.c2pa === 'VALID' ? <span className="status-good"><CheckCircle2 /> Valid signature</span> : result.c2pa === 'TAMPERED' ? <span className="status-bad"><XCircle /> Tampered</span> : <span className="status-muted"><MinusCircle /> Absent or unreadable</span>}{result.signerTrust && <p className="mt-2 text-xs text-slate-400">Trust: {result.signerTrust === 'TRUSTED_INTERNAL' ? 'Aegis trusted' : result.signerTrust === 'EXTERNAL_VALID' ? 'External valid signer' : result.signerTrust === 'UNREADABLE' ? 'Unreadable' : result.signerTrust === 'INVALID_OR_TAMPERED' ? 'Invalid or tampered' : 'Absent'}</p>}{result.signer?.commonName && <p className="mt-1 text-xs text-slate-400">Signer: {result.signer.commonName}{result.signer.issuer ? ` · ${result.signer.issuer}` : ''}</p>}{result.declaredAiGenerated && <p className="mt-1 text-xs text-amber-200">Creator tool declares AI-generated content.</p>}{result.provenanceNote && <p className="mt-2 text-xs leading-5 text-slate-500">{result.provenanceNote}</p>}</article>
            <article className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4"><div className="mb-3 flex items-center gap-2 font-mono text-[10px] tracking-[0.16em] text-slate-500"><Database className="h-4 w-4 text-cyan-300" />LAYER 2 · REGISTRY</div>{!result.registryApplicable ? <span className="status-muted"><MinusCircle /> Not applicable to video</span> : result.onChainMatch ? <span className="status-good"><CheckCircle2 /> Registered on-chain</span> : <span className="status-muted"><MinusCircle /> Not registered</span>}</article>
            <article className="space-y-3 rounded-2xl border border-slate-800 bg-slate-950/70 p-4"><div className="flex items-center gap-2 font-mono text-[10px] tracking-[0.16em] text-slate-500"><Cpu className="h-4 w-4 text-cyan-300" />LAYER 3 · AI DETECTORS</div>{result.layer3 === 'ran' && <><ModalityRow icon={Eye} label="Visual · SigLIP-2" unit="frames" modality={result.visual} />{result.mediaType === 'video' && <><ModalityRow icon={Mic} label={result.audio.modelLabel || 'Audio detector'} unit="chunks" modality={result.audio} /><AudioTimeline windows={result.audio.windows} threshold={result.audio.threshold} margin={result.audio.uncertainMargin ?? 0.15} durationSeconds={result.durationSeconds} />{result.audio.calibration !== 'calibrated' && <span className="inline-flex rounded-full border border-amber-300/20 bg-amber-300/10 px-2 py-1 text-[10px] text-amber-200">{result.audio.calibration === 'provisional' ? 'Provisional threshold (small test set)' : 'Uncalibrated threshold'}</span>}{result.visual.thresholdValidationMatchesRuntime === false && <p className="text-xs text-amber-200">Video threshold was validated with a different frame sampling and aggregation method than the runtime uses.</p>}</>}<p className="text-xs leading-5 text-slate-500">Uncalibrated model outputs, not proof.{result.mediaType === 'video' && ' The audio detector targets synthetic speech only; it does not detect lip-sync mismatch, face swaps, or a different real person dubbed over the video.'}</p></>}{result.layer3 === 'not_needed' && <div className="text-sm text-slate-400">Not needed (resolved by Layer 1/2)</div>}{result.layer3 === 'error' && <span className="status-warn"><AlertTriangle /> Unavailable (detector error)</span>}</article>
          </div>
          <div className="space-y-3">
            <div className="flex flex-col gap-3 sm:flex-row">
              {result.layer3 === 'ran' && result.visual.status === 'ran' && (
                <button type="button" onClick={handleExplain} disabled={explainLoading} className="button-secondary flex-1 disabled:opacity-60">
                  {explainLoading ? 'Generating explanation…' : 'Explain visual score'}
                </button>
              )}
              <button type="button" onClick={handleReport} disabled={reportLoading} className="button-secondary flex-1 disabled:opacity-60">
                {reportLoading ? 'Generating report…' : 'Download PDF report'}
              </button>
            </div>
            {reportError && <div role="alert" className="alert-error">{reportError}</div>}
            {(explanation || explainLoading || explainError) && (
              <HeatmapPanel explanation={explanation} loading={explainLoading} error={explainError} />
            )}
          </div>
        </div> : <div className="flex h-full min-h-[28rem] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/25 p-10 text-center"><ShieldCheck className="h-16 w-16 text-cyan-300/20" /><p className="mt-5 max-w-sm text-sm leading-6 text-slate-500">Upload an image or video to see the evidence hierarchy and detector breakdown.</p></div>}
      </div>
    </section>
  )
}
