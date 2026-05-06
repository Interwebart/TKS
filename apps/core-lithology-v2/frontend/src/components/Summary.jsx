import React from 'react'

function Summary({ tray, summary, ocrData }) {
  return (
    <div className="bg-gradient-to-r from-slate-800 to-slate-700 rounded-lg shadow-lg p-6 text-white">
      <h2 className="text-xl font-bold mb-4">Сводка по лотку #{tray.number}</h2>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
        {/* Site & Well */}
        <div className="bg-white/10 rounded p-3">
          <div className="text-xs text-slate-300 uppercase">Участок</div>
          <div className="font-semibold">{ocrData?.site || '-'}</div>
        </div>
        <div className="bg-white/10 rounded p-3">
          <div className="text-xs text-slate-300 uppercase">Скважина</div>
          <div className="font-semibold">{ocrData?.well || '-'}</div>
        </div>

        {/* Depth */}
        <div className="bg-white/10 rounded p-3">
          <div className="text-xs text-slate-300 uppercase">Интервал</div>
          <div className="font-semibold">{tray.depth_from} - {tray.depth_to} м</div>
        </div>
        <div className="bg-white/10 rounded p-3">
          <div className="text-xs text-slate-300 uppercase">Преобладающая порода</div>
          <div className="font-semibold">{summary.predominant_rock || '-'}</div>
        </div>
      </div>

      {/* Metrics */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-white rounded p-3 text-center text-gray-800">
          <div className="text-2xl font-bold text-green-600">{summary.total_scr_m ?? '-'}</div>
          <div className="text-xs text-gray-500">SCR, м</div>
        </div>
        <div className="bg-white rounded p-3 text-center text-gray-800">
          <div className="text-2xl font-bold text-blue-600">{summary.total_rqd_m ?? '-'}</div>
          <div className="text-xs text-gray-500">RQD, м</div>
        </div>
        <div className="bg-white rounded p-3 text-center text-gray-800">
          <div className="text-2xl font-bold text-orange-600">{summary.total_fractures ?? 0}</div>
          <div className="text-xs text-gray-500">Всего трещин</div>
        </div>
        <div className="bg-white rounded p-3 text-center text-gray-800">
          <div className="flex justify-center gap-2 text-sm">
            <span title="0-30°" className="bg-gray-100 px-1.5 py-0.5 rounded">{summary.fractures_0_30 || 0}</span>
            <span title="30-60°" className="bg-gray-100 px-1.5 py-0.5 rounded">{summary.fractures_30_60 || 0}</span>
            <span title="60-90°" className="bg-gray-100 px-1.5 py-0.5 rounded">{summary.fractures_60_90 || 0}</span>
          </div>
          <div className="text-xs text-gray-500 mt-1">0-30° / 30-60° / 60-90°</div>
        </div>
      </div>

      {summary.description && summary.description !== '-' && (
        <div className="mt-4 bg-white/10 rounded p-3">
          <div className="text-xs text-slate-300 uppercase mb-1">Описание</div>
          <p className="text-sm">{summary.description}</p>
        </div>
      )}
    </div>
  )
}

export default Summary
