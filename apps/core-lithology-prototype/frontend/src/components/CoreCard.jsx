import React, { useState } from 'react'

function CoreCard({ core }) {
  const [showModal, setShowModal] = useState(false)
  const [modalType, setModalType] = useState('dry')
  const litho = core.lithology || {}
  const miner = litho.минерализация || {}
  const rockCls = core.rock_classification || {}

  const drySrc = core.image_url || (core.image_base64 ? `data:image/jpeg;base64,${core.image_base64}` : null)
  const wetSrc = core.wet_image_url || (core.wet_image_base64 ? `data:image/jpeg;base64,${core.wet_image_base64}` : null)
  const hasDry = !!drySrc
  const hasWet = !!wetSrc

  const totalFrac = (litho.трещины_0_30 || 0) + (litho.трещины_30_60 || 0) + (litho.трещины_60_90 || 0)
  const hasMiner = miner.наличие && miner.наличие !== 'Не наблюдается' && miner.наличие !== 'Визуально не наблюдается'

  return (
    <>
      <div className="bg-white rounded-xl shadow-md overflow-hidden hover:shadow-lg transition-shadow border border-gray-100">
        {/* Header: number + depth + rock */}
        <div className="flex items-stretch">
          <div className="bg-slate-700 text-white px-3 py-2.5 flex flex-col justify-center min-w-[52px]">
            <span className="text-lg font-bold leading-none">#{core.number}</span>
            <span className="text-[10px] text-slate-400 mt-0.5">{core.depth_from}-{core.depth_to}м</span>
          </div>
          <div className="flex-1 px-3 py-2 flex items-center justify-between bg-gradient-to-r from-emerald-50 to-white">
            <div>
              <div className="text-sm font-bold text-slate-800">{litho.порода || '—'}</div>
              <div className="text-[11px] text-gray-500">{litho.цвет || ''}{litho.структура ? ` / ${litho.структура}` : ''}</div>
            </div>
            {rockCls.rock_type && rockCls.rock_type !== '-' && (
              <div className="text-right">
                <div className="text-[10px] text-violet-500 font-medium">{rockCls.rock_type}</div>
                <div className="text-[10px] text-violet-400">{rockCls.confidence}%</div>
              </div>
            )}
          </div>
        </div>

        {/* Photos */}
        <div className={`grid ${hasDry && hasWet ? 'grid-cols-2' : 'grid-cols-1'} gap-px bg-gray-100`}>
          {hasDry && (
            <div className="relative bg-white cursor-pointer group" onClick={() => { setModalType('dry'); setShowModal(true) }}>
              <img src={drySrc} alt={`Dry ${core.number}`} className="h-32 w-full object-contain group-hover:brightness-95 transition" />
              <span className="absolute top-1 left-1 text-[9px] font-medium text-amber-700 bg-amber-50/90 px-1.5 py-0.5 rounded">СУХ</span>
            </div>
          )}
          {hasWet && (
            <div className="relative bg-white cursor-pointer group" onClick={() => { setModalType('wet'); setShowModal(true) }}>
              <img src={wetSrc} alt={`Wet ${core.number}`} className="h-32 w-full object-contain group-hover:brightness-95 transition" />
              <span className="absolute top-1 left-1 text-[9px] font-medium text-cyan-700 bg-cyan-50/90 px-1.5 py-0.5 rounded">МОК</span>
            </div>
          )}
        </div>

        {/* Metrics row */}
        <div className="grid grid-cols-3 gap-px bg-gray-100">
          <div className="bg-white py-2 text-center">
            <div className="text-xs font-bold text-green-600">{litho.scr_м ?? '-'}</div>
            <div className="text-[9px] text-gray-400">SCR, м</div>
          </div>
          <div className="bg-white py-2 text-center">
            <div className="text-xs font-bold text-blue-600">{litho.rqd_м ?? '-'}</div>
            <div className="text-[9px] text-gray-400">RQD, м</div>
          </div>
          <div className="bg-white py-2 text-center">
            <div className="text-xs font-bold text-orange-600">{totalFrac || '-'}</div>
            <div className="text-[9px] text-gray-400">Трещины</div>
          </div>
        </div>

        {/* All properties */}
        <div className="px-3 py-2 space-y-1 text-[11px] border-t">
          {litho.текстура && (
            <div className="flex justify-between">
              <span className="text-gray-400">Текстура</span>
              <span className="text-gray-700 font-medium">{litho.текстура}</span>
            </div>
          )}
          {litho.размер_зерна && (
            <div className="flex justify-between">
              <span className="text-gray-400">Размер зерна</span>
              <span className="text-gray-700 font-medium">{litho.размер_зерна}</span>
            </div>
          )}
          {litho.вторичные_изменения && litho.вторичные_изменения !== 'нет' && (
            <div className="flex justify-between">
              <span className="text-gray-400">Изменения</span>
              <span className="text-orange-600 font-medium">{litho.вторичные_изменения}</span>
            </div>
          )}
          {litho.прожилкование && litho.прожилкование !== 'Не наблюдается' && (
            <div>
              <span className="text-gray-400">Прожилкование</span>
              <p className="text-gray-700 mt-0.5">{litho.прожилкование}</p>
            </div>
          )}
          {hasMiner && (
            <div className="flex justify-between">
              <span className="text-gray-400">Минерализация</span>
              <span className="text-purple-600 font-medium">
                {miner.наличие}{miner.тип && miner.тип !== '-' ? `, ${miner.тип}` : ''}
                {miner.интенсивность_процент > 0 ? ` (${miner.интенсивность_процент}%)` : ''}
              </span>
            </div>
          )}
          {(litho.трещины_0_30 > 0 || litho.трещины_30_60 > 0 || litho.трещины_60_90 > 0) && (
            <div className="flex justify-between">
              <span className="text-gray-400">Углы трещин</span>
              <span className="text-gray-700">0-30°: {litho.трещины_0_30 || 0}, 30-60°: {litho.трещины_30_60 || 0}, 60-90°: {litho.трещины_60_90 || 0}</span>
            </div>
          )}
        </div>

        {/* Description */}
        {litho.описание && (
          <div className="px-3 py-2 border-t bg-gray-50/50">
            <p className="text-[11px] text-gray-600 leading-relaxed">{litho.описание}</p>
          </div>
        )}
      </div>

      {/* Modal */}
      {showModal && (
        <div className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4" onClick={() => setShowModal(false)}>
          <div className="relative max-w-5xl max-h-[90vh]">
            <button className="absolute -top-10 right-0 text-white text-xl hover:text-gray-300" onClick={() => setShowModal(false)}>Закрыть</button>
            <div className="bg-white p-4 rounded-lg">
              <div className="text-center mb-3">
                <div className="text-lg font-bold text-gray-800">#{core.number} | {core.depth_from}-{core.depth_to} м | {litho.порода || ''}</div>
                {hasDry && hasWet && (
                  <div className="flex justify-center gap-2 mt-2">
                    <button className={`text-xs px-3 py-1 rounded ${modalType === 'dry' ? 'bg-amber-500 text-white' : 'bg-gray-200 text-gray-600'}`}
                      onClick={(e) => { e.stopPropagation(); setModalType('dry') }}>СУХОЙ</button>
                    <button className={`text-xs px-3 py-1 rounded ${modalType === 'wet' ? 'bg-cyan-500 text-white' : 'bg-gray-200 text-gray-600'}`}
                      onClick={(e) => { e.stopPropagation(); setModalType('wet') }}>МОКРЫЙ</button>
                  </div>
                )}
              </div>
              <img src={modalType === 'wet' && wetSrc ? wetSrc : drySrc} alt={`Core ${core.number}`}
                className="max-h-[75vh] w-auto mx-auto" onClick={(e) => e.stopPropagation()} />
            </div>
          </div>
        </div>
      )}
    </>
  )
}

export default CoreCard
