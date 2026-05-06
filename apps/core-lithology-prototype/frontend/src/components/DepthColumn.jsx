import React, { useState } from 'react'

// Color palette for rock types
const ROCK_COLORS = {
  // Igneous
  'андезит': { bg: '#6B7280', pattern: 'igneous' },
  'базальт': { bg: '#374151', pattern: 'igneous' },
  'диорит': { bg: '#9CA3AF', pattern: 'igneous' },
  'габбро': { bg: '#1F2937', pattern: 'igneous' },
  'гранит': { bg: '#F87171', pattern: 'igneous' },
  'риолит': { bg: '#FCA5A5', pattern: 'igneous' },
  'порфир': { bg: '#7C3AED', pattern: 'igneous' },
  'долерит': { bg: '#4B5563', pattern: 'igneous' },
  'дацит': { bg: '#A78BFA', pattern: 'igneous' },
  // Sedimentary
  'песчаник': { bg: '#F59E0B', pattern: 'sedimentary' },
  'алевролит': { bg: '#D97706', pattern: 'sedimentary' },
  'аргиллит': { bg: '#92400E', pattern: 'sedimentary' },
  'доломит': { bg: '#FDE68A', pattern: 'sedimentary' },
  'сланец': { bg: '#78716C', pattern: 'metamorphic' },
  // Metamorphic
  'мрамор': { bg: '#E5E7EB', pattern: 'metamorphic' },
  'гнейс': { bg: '#9CA3AF', pattern: 'metamorphic' },
  'скарн': { bg: '#059669', pattern: 'metamorphic' },
  // Ore
  'брекчия': { bg: '#DC2626', pattern: 'breccia' },
}

function getColorForRock(rockName) {
  if (!rockName) return { bg: '#D1D5DB', pattern: 'unknown' }
  const name = rockName.toLowerCase()
  for (const [key, val] of Object.entries(ROCK_COLORS)) {
    if (name.includes(key)) return val
  }
  return { bg: '#94A3B8', pattern: 'unknown' }
}

function getPatternStyle(pattern, bg) {
  switch (pattern) {
    case 'igneous':
      return {
        background: `repeating-linear-gradient(45deg, ${bg}, ${bg} 4px, ${bg}CC 4px, ${bg}CC 8px)`,
      }
    case 'sedimentary':
      return {
        background: `repeating-linear-gradient(0deg, ${bg}, ${bg} 3px, ${bg}AA 3px, ${bg}AA 5px)`,
      }
    case 'metamorphic':
      return {
        background: `repeating-linear-gradient(135deg, ${bg}, ${bg} 3px, ${bg}BB 3px, ${bg}BB 6px)`,
      }
    case 'breccia':
      return {
        background: `radial-gradient(circle 4px, ${bg}DD 30%, ${bg} 70%)`,
      }
    default:
      return { background: bg }
  }
}

function DepthColumn({ cores, depthFrom, depthTo, onCoreClick, selectedCore }) {
  const [hoveredCore, setHoveredCore] = useState(null)

  if (!cores || cores.length === 0) return null

  const totalDepth = depthTo - depthFrom
  if (totalDepth <= 0) return null

  // Metrics tracks (RQD, SCR, fractures)
  const maxRQD = Math.max(...cores.map(c => c.lithology?.rqd_м || 0), 0.1)
  const maxSCR = Math.max(...cores.map(c => c.lithology?.scr_м || 0), 0.1)
  const maxFrac = Math.max(...cores.map(c => {
    const l = c.lithology || {}
    return (l.трещины_0_30 || 0) + (l.трещины_30_60 || 0) + (l.трещины_60_90 || 0)
  }), 1)

  return (
    <div className="bg-white rounded-xl shadow-lg border border-gray-100 overflow-hidden">
      {/* Header */}
      <div className="bg-gradient-to-r from-slate-800 to-slate-700 px-4 py-3">
        <h3 className="text-sm font-bold text-white">Литологическая колонка</h3>
        <p className="text-xs text-slate-400 mt-0.5">{depthFrom} - {depthTo} м</p>
      </div>

      {/* Column tracks header */}
      <div className="flex text-[10px] font-medium text-gray-500 border-b bg-gray-50 px-1">
        <div className="w-12 text-center py-1.5">Глуб.</div>
        <div className="w-14 text-center py-1.5 border-l">Литол.</div>
        <div className="flex-1 text-center py-1.5 border-l">Порода</div>
        <div className="w-10 text-center py-1.5 border-l">SCR</div>
        <div className="w-10 text-center py-1.5 border-l">RQD</div>
        <div className="w-10 text-center py-1.5 border-l">Трещ.</div>
      </div>

      {/* Column body */}
      <div className="relative" style={{ minHeight: `${Math.max(cores.length * 56, 200)}px` }}>
        {cores.map((core, i) => {
          const litho = core.lithology || {}
          const rockColor = getColorForRock(litho.порода)
          const coreHeight = ((core.depth_to - core.depth_from) / totalDepth) * 100
          const isHovered = hoveredCore === i
          const isSelected = selectedCore === core.number

          const totalFrac = (litho.трещины_0_30 || 0) + (litho.трещины_30_60 || 0) + (litho.трещины_60_90 || 0)
          const rqdPct = maxRQD > 0 ? ((litho.rqd_м || 0) / maxRQD) * 100 : 0
          const scrPct = maxSCR > 0 ? ((litho.scr_м || 0) / maxSCR) * 100 : 0
          const fracPct = maxFrac > 0 ? (totalFrac / maxFrac) * 100 : 0

          return (
            <div
              key={core.number}
              className={`flex items-stretch border-b cursor-pointer transition-all duration-200 ${
                isSelected ? 'ring-2 ring-blue-400 ring-inset bg-blue-50/50' :
                isHovered ? 'bg-blue-50/30' : ''
              }`}
              style={{ minHeight: `${Math.max(coreHeight, 48)}px` }}
              onClick={() => onCoreClick?.(core.number)}
              onMouseEnter={() => setHoveredCore(i)}
              onMouseLeave={() => setHoveredCore(null)}
            >
              {/* Depth scale */}
              <div className="w-12 flex flex-col justify-between py-1 px-1 text-[10px] text-gray-500 border-r bg-gray-50/50">
                <span>{core.depth_from}</span>
                <span>{core.depth_to}</span>
              </div>

              {/* Lithology pattern column */}
              <div className="w-14 border-r relative overflow-hidden">
                <div
                  className="absolute inset-0"
                  style={getPatternStyle(rockColor.pattern, rockColor.bg)}
                />
                {/* Fracture lines */}
                {litho.трещины_0_30 > 0 && (
                  <div className="absolute inset-x-0 top-1/4 h-px bg-red-500 opacity-70" style={{ transform: 'rotate(-10deg)' }} />
                )}
                {litho.трещины_30_60 > 0 && (
                  <div className="absolute inset-x-0 top-1/2 h-px bg-red-500 opacity-70" style={{ transform: 'rotate(-45deg)' }} />
                )}
                {litho.трещины_60_90 > 0 && (
                  <div className="absolute inset-x-0 top-3/4 h-px bg-red-500 opacity-70" style={{ transform: 'rotate(-80deg)' }} />
                )}
              </div>

              {/* Rock name & info */}
              <div className="flex-1 px-2 py-1.5 flex flex-col justify-center min-w-0">
                <div className="text-xs font-semibold text-slate-700 truncate">{litho.порода || '?'}</div>
                <div className="text-[10px] text-gray-400 truncate">{litho.цвет || ''}</div>
                {litho.вторичные_изменения && litho.вторичные_изменения !== 'нет' && (
                  <div className="text-[10px] text-orange-500 truncate">{litho.вторичные_изменения}</div>
                )}
              </div>

              {/* SCR bar */}
              <div className="w-10 flex items-center justify-center border-l px-0.5">
                <div className="w-full h-3/4 bg-gray-100 rounded-sm relative overflow-hidden">
                  <div
                    className="absolute bottom-0 left-0 right-0 bg-green-400 rounded-sm transition-all duration-500"
                    style={{ height: `${scrPct}%` }}
                  />
                </div>
              </div>

              {/* RQD bar */}
              <div className="w-10 flex items-center justify-center border-l px-0.5">
                <div className="w-full h-3/4 bg-gray-100 rounded-sm relative overflow-hidden">
                  <div
                    className="absolute bottom-0 left-0 right-0 bg-blue-400 rounded-sm transition-all duration-500"
                    style={{ height: `${rqdPct}%` }}
                  />
                </div>
              </div>

              {/* Fractures bar */}
              <div className="w-10 flex items-center justify-center border-l px-0.5">
                <div className="w-full h-3/4 bg-gray-100 rounded-sm relative overflow-hidden">
                  <div
                    className="absolute bottom-0 left-0 right-0 bg-orange-400 rounded-sm transition-all duration-500"
                    style={{ height: `${fracPct}%` }}
                  />
                </div>
              </div>
            </div>
          )
        })}
      </div>

      {/* Legend */}
      <div className="p-3 border-t bg-gray-50">
        <div className="text-[10px] text-gray-500 font-medium mb-1.5 uppercase">Легенда</div>
        <div className="flex flex-wrap gap-x-3 gap-y-1">
          {[...new Set(cores.map(c => c.lithology?.порода).filter(Boolean))].map(rock => {
            const color = getColorForRock(rock)
            return (
              <div key={rock} className="flex items-center gap-1">
                <div className="w-3 h-3 rounded-sm border border-gray-300" style={{ background: color.bg }} />
                <span className="text-[10px] text-gray-600">{rock}</span>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

export default DepthColumn
