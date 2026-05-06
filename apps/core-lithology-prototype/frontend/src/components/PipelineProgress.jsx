import React from 'react'

const MODELS = [
  {
    id: 'yolo',
    name: 'YOLO',
    desc: 'Сегментация',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" className="w-6 h-6">
        <rect x="3" y="3" width="7" height="7" rx="1" strokeWidth={1.8} />
        <rect x="14" y="3" width="7" height="7" rx="1" strokeWidth={1.8} />
        <rect x="3" y="14" width="7" height="7" rx="1" strokeWidth={1.8} />
        <rect x="14" y="14" width="7" height="7" rx="1" strokeWidth={1.8} />
      </svg>
    ),
  },
  {
    id: 'qwen',
    name: 'Qwen3-VL',
    desc: 'Наблюдение',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" className="w-6 h-6">
        <circle cx="12" cy="12" r="3" strokeWidth={1.8} />
        <path d="M2 12c2.5-5 6-7.5 10-7.5s7.5 2.5 10 7.5c-2.5 5-6 7.5-10 7.5S4.5 17 2 12z" strokeWidth={1.8} />
      </svg>
    ),
  },
  {
    id: 'claude',
    name: 'Gemma3',
    desc: 'Литология',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" className="w-6 h-6">
        <path d="M12 2L2 7l10 5 10-5-10-5z" strokeWidth={1.8} />
        <path d="M2 17l10 5 10-5" strokeWidth={1.8} />
        <path d="M2 12l10 5 10-5" strokeWidth={1.8} />
      </svg>
    ),
  },
]

function PipelineProgress({ stages, currentCore, totalCores }) {
  // stages: { yolo: 'idle'|'running'|'done', qwen: ..., claude: ... }
  // currentCore: number, totalCores: number

  const getStatusColor = (status) => {
    switch (status) {
      case 'running': return { bg: 'bg-amber-50', border: 'border-amber-400', text: 'text-amber-600', glow: 'shadow-amber-300/50' }
      case 'done': return { bg: 'bg-emerald-50', border: 'border-emerald-400', text: 'text-emerald-600', glow: 'shadow-emerald-300/50' }
      default: return { bg: 'bg-gray-50', border: 'border-gray-200', text: 'text-gray-400', glow: '' }
    }
  }

  const getStatusLabel = (status) => {
    switch (status) {
      case 'running': return 'Работает...'
      case 'done': return 'Готово'
      default: return 'Ожидание'
    }
  }

  const progressPercent = totalCores > 0
    ? Math.round(((currentCore - 1) / totalCores) * 100 + (1 / totalCores) * (stages.claude === 'done' ? 100 : stages.qwen === 'done' ? 66 : stages.yolo === 'done' ? 33 : 10) )
    : 0

  return (
    <div className="bg-white rounded-xl shadow-lg p-5 border border-gray-100">
      {/* Header */}
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="text-sm font-bold text-slate-700">AI Pipeline</h3>
          <p className="text-xs text-gray-400 mt-0.5">
            {currentCore > 0
              ? `Керн ${currentCore} из ${totalCores}`
              : totalCores > 0 ? 'Генерация сводки...' : 'Инициализация...'
            }
          </p>
        </div>
        <div className="text-right">
          <span className="text-lg font-bold text-slate-700">{Math.min(progressPercent, 100)}%</span>
        </div>
      </div>

      {/* Progress bar */}
      <div className="w-full bg-gray-100 rounded-full h-1.5 mb-5 overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-700 ease-out"
          style={{
            width: `${Math.min(progressPercent, 100)}%`,
            background: 'linear-gradient(90deg, #10B981, #3B82F6, #8B5CF6)',
          }}
        />
      </div>

      {/* Model cards */}
      <div className="flex gap-3">
        {MODELS.map((model, idx) => {
          const status = stages[model.id] || 'idle'
          const colors = getStatusColor(status)
          const isRunning = status === 'running'

          return (
            <React.Fragment key={model.id}>
              <div
                className={`flex-1 rounded-xl border-2 p-3 transition-all duration-500 ${colors.bg} ${colors.border} ${isRunning ? `shadow-lg ${colors.glow}` : ''}`}
              >
                {/* Icon */}
                <div className={`flex items-center justify-center mb-2 ${colors.text} transition-colors duration-500`}>
                  <div className={`relative ${isRunning ? 'animate-pulse' : ''}`}>
                    {model.icon}
                    {/* Green dot for done */}
                    {status === 'done' && (
                      <div className="absolute -top-1 -right-1 w-3 h-3 bg-emerald-500 rounded-full border-2 border-white">
                        <svg className="w-full h-full text-white" viewBox="0 0 12 12" fill="none">
                          <path d="M3 6l2 2 4-4" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      </div>
                    )}
                    {/* Spinning ring for running */}
                    {isRunning && (
                      <div className="absolute -inset-2">
                        <div className="w-full h-full rounded-full border-2 border-transparent border-t-amber-400 animate-spin" />
                      </div>
                    )}
                  </div>
                </div>

                {/* Label */}
                <div className="text-center">
                  <div className={`text-xs font-bold ${colors.text} transition-colors duration-500`}>
                    {model.name}
                  </div>
                  <div className="text-[10px] text-gray-400 mt-0.5">{model.desc}</div>
                  <div className={`text-[10px] font-medium mt-1 ${colors.text}`}>
                    {getStatusLabel(status)}
                  </div>
                </div>
              </div>

              {/* Arrow between models */}
              {idx < MODELS.length - 1 && (
                <div className="flex items-center">
                  <svg className="w-4 h-4 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                  </svg>
                </div>
              )}
            </React.Fragment>
          )
        })}
      </div>
    </div>
  )
}

export default PipelineProgress
