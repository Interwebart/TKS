import React from 'react'

function Summary({ tray, summary, ocrData }) {
  const runLength = (tray.depth_to - tray.depth_from).toFixed(1)

  return (
    <div className="bg-gradient-to-br from-slate-800 via-slate-750 to-slate-700 rounded-xl shadow-lg overflow-hidden">
      {/* Header */}
      <div className="px-6 py-4 border-b border-white/10">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-bold text-white">
              {ocrData?.well || tray.well || 'Скважина'} — {tray.depth_from}-{tray.depth_to} м
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              {ocrData?.site || 'Участок'} &middot; Длина рейса {runLength} м &middot; {ocrData?.date || ''}
            </p>
          </div>
          {summary.predominant_rock && summary.predominant_rock !== '-' && (
            <div className="bg-emerald-500/20 border border-emerald-500/30 rounded-lg px-3 py-1.5 text-right">
              <div className="text-[10px] text-emerald-300 uppercase">Порода</div>
              <div className="text-sm font-bold text-emerald-400">{summary.predominant_rock}</div>
            </div>
          )}
        </div>
      </div>

      {/* Metrics row */}
      <div className="grid grid-cols-4 gap-px bg-white/5">
        <div className="bg-slate-800/50 p-4 text-center">
          <div className="text-2xl font-bold text-green-400">{summary.total_scr_m ?? '-'}</div>
          <div className="text-[10px] text-slate-400 uppercase mt-1">SCR, м</div>
        </div>
        <div className="bg-slate-800/50 p-4 text-center">
          <div className="text-2xl font-bold text-blue-400">{summary.total_rqd_m ?? '-'}</div>
          <div className="text-[10px] text-slate-400 uppercase mt-1">RQD, м</div>
        </div>
        <div className="bg-slate-800/50 p-4 text-center">
          <div className="text-2xl font-bold text-orange-400">{summary.total_fractures ?? 0}</div>
          <div className="text-[10px] text-slate-400 uppercase mt-1">Трещины</div>
        </div>
        <div className="bg-slate-800/50 p-4 text-center">
          <div className="flex justify-center gap-1.5 text-xs">
            <span className="bg-white/10 text-slate-300 px-1.5 py-0.5 rounded" title="0-30°">{summary.fractures_0_30 || 0}</span>
            <span className="bg-white/10 text-slate-300 px-1.5 py-0.5 rounded" title="30-60°">{summary.fractures_30_60 || 0}</span>
            <span className="bg-white/10 text-slate-300 px-1.5 py-0.5 rounded" title="60-90°">{summary.fractures_60_90 || 0}</span>
          </div>
          <div className="text-[10px] text-slate-400 mt-1.5">0-30 / 30-60 / 60-90°</div>
        </div>
      </div>

      {/* Description */}
      {summary.description && summary.description !== '-' && (
        <div className="px-6 py-4 border-t border-white/5">
          <p className="text-sm text-slate-300 leading-relaxed">{summary.description}</p>
        </div>
      )}
    </div>
  )
}

export default Summary
