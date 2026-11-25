import { useState } from 'react'

const DEFAULT_CAVEAT = "Highlights regions that raised the detector's synthetic score. It is not proof of where a manipulation occurred."

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds))
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

export default function HeatmapPanel({ explanation, loading, error }) {
  const [opacity, setOpacity] = useState(70)
  const items = explanation?.items || []

  return (
    <section className="panel space-y-5" aria-labelledby="heatmap-title">
      <div>
        <p className="eyebrow">Visual explanation</p>
        <h2 id="heatmap-title" className="mt-2 text-lg font-semibold text-slate-100">Grad-CAM evidence</h2>
        <p className="mt-2 text-xs leading-5 text-slate-400">{explanation?.method || 'Grad-CAM (ViT token-grid variant, last encoder layer)'}</p>
      </div>

      {loading && <p aria-live="polite" className="text-sm text-slate-400">Generating visual explanation…</p>}
      {error && <p role="alert" className="alert-error">{error}</p>}

      {items.map((item, index) => {
        const timeLabel = item.timestamp === null ? null : formatTime(item.timestamp)
        const alt = `Heatmap over the analyzed crop${timeLabel ? ` at ${timeLabel}` : ''}`
        return (
          <article key={`${item.frameIndex ?? 'image'}-${item.timestamp ?? index}`} className="space-y-3">
            <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
              <div className="relative mx-auto max-w-sm">
                <img src={item.cropUrl} alt="Analyzed model-input crop" className="block h-auto w-full" />
                <img
                  src={item.heatmapUrl}
                  alt={alt}
                  className="absolute inset-0 h-full w-full object-contain"
                  style={{ opacity: opacity / 100 }}
                />
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-slate-300">
              <span>{timeLabel ? `Frame at ${timeLabel} · ` : ''}Synthetic score {item.score.toFixed(3)}</span>
              <label className="flex items-center gap-2 text-xs text-slate-400">
                Heatmap opacity
                <input
                  type="range"
                  min="0"
                  max="100"
                  value={opacity}
                  onChange={(event) => setOpacity(Number(event.target.value))}
                  aria-label="Heatmap opacity"
                  className="accent-cyan-300"
                />
                <span className="w-8 text-right">{opacity}%</span>
              </label>
            </div>
            {item.cropKind === 'center' && <p className="text-xs text-amber-200">No face detected; centre crop used.</p>}
            {item.noPositiveEvidence && <p className="text-xs text-slate-400">No positive Grad-CAM evidence was returned for this item.</p>}
          </article>
        )
      })}

      <div className="flex items-center gap-2 text-xs text-slate-400" aria-label="Heatmap legend">
        <span className="h-3 w-16 rounded-full bg-gradient-to-r from-blue-500 via-yellow-300 to-red-500" />
        <span>lower to higher contribution to the synthetic score</span>
      </div>
      <p className="border-t border-slate-800 pt-3 text-xs leading-5 text-slate-400">
        {explanation?.caveat || DEFAULT_CAVEAT}
      </p>
    </section>
  )
}
