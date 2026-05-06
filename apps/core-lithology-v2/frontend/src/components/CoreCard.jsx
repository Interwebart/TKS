import React, { useState } from 'react'

function CoreCard({ core }) {
  const [showModal, setShowModal] = useState(false)
  const [modalType, setModalType] = useState('dry') // 'dry' or 'wet'
  const litho = core.lithology || {}
  const obs = core.observations || {}
  const miner = litho.минерализация || {}
  const rockCls = core.rock_classification || {}

  const hasDry = !!core.image_base64
  const hasWet = !!core.wet_image_base64
  const drySrc = hasDry ? `data:image/jpeg;base64,${core.image_base64}` : null
  const wetSrc = hasWet ? `data:image/jpeg;base64,${core.wet_image_base64}` : null

  const openModal = (type) => {
    setModalType(type)
    setShowModal(true)
  }

  return (
    <>
      <div className="core-card">
        {/* Header with depth */}
        <div className="bg-slate-700 text-white px-3 py-2">
          <div className="flex justify-between items-center">
            <span className="font-semibold">Керн #{core.number}</span>
            <span className="text-sm">{core.depth_from} - {core.depth_to} м</span>
          </div>
        </div>

        {/* Rock type badge */}
        {litho.порода && (
          <div className="bg-gradient-to-r from-emerald-500 to-teal-500 text-white px-3 py-2">
            <div className="flex justify-between items-center">
              <div>
                <span className="text-xs opacity-80">Порода</span>
                <p className="font-bold">{litho.порода}</p>
              </div>
              <div className="text-right text-sm">
                <span className="opacity-80">{litho.цвет || ''}</span>
              </div>
            </div>
          </div>
        )}

        {/* YOLO Rock Classification */}
        {rockCls.rock_type && rockCls.rock_type !== '-' && (
          <div className="bg-violet-50 px-3 py-1.5 border-b">
            <div className="flex justify-between items-center">
              <div className="text-xs">
                <span className="text-violet-500 uppercase font-medium">YOLO Классификация</span>
                <span className="ml-1.5 font-bold text-violet-800">{rockCls.rock_type}</span>
              </div>
              <span className="text-xs font-semibold text-violet-600">{rockCls.confidence}%</span>
            </div>
            {rockCls.top5 && rockCls.top5.length > 1 && (
              <div className="flex gap-1 mt-1 flex-wrap">
                {rockCls.top5.slice(1, 4).map((r, i) => (
                  <span key={i} className="text-[10px] bg-violet-100 text-violet-600 px-1.5 py-0.5 rounded">
                    {r.class} {r.confidence}%
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Paired images: DRY + WET side by side */}
        <div className={`grid ${hasDry && hasWet ? 'grid-cols-2' : 'grid-cols-1'} gap-1 bg-gray-50 p-1`}>
          {/* DRY crop */}
          {hasDry && (
            <div
              className="relative flex flex-col items-center cursor-pointer hover:bg-gray-100 transition p-1"
              onClick={() => openModal('dry')}
            >
              <div className="text-[10px] font-medium text-amber-700 bg-amber-50 px-1.5 py-0.5 rounded mb-1">
                СУХОЙ
              </div>
              <img
                src={drySrc}
                alt={`Dry ${core.number}`}
                className="h-36 w-auto object-contain"
              />
            </div>
          )}
          {/* WET crop */}
          {hasWet && (
            <div
              className="relative flex flex-col items-center cursor-pointer hover:bg-gray-100 transition p-1"
              onClick={() => openModal('wet')}
            >
              <div className="text-[10px] font-medium text-cyan-700 bg-cyan-50 px-1.5 py-0.5 rounded mb-1">
                МОКРЫЙ
              </div>
              <img
                src={wetSrc}
                alt={`Wet ${core.number}`}
                className="h-36 w-auto object-contain"
              />
            </div>
          )}
          {!hasDry && !hasWet && (
            <div className="h-36 flex items-center justify-center text-gray-400 text-xs">
              Нет фото
            </div>
          )}
        </div>

        {/* SCR, RQD, Fractures row */}
        <div className="flex gap-1 p-2 border-b text-center">
          <div className="flex-1 py-1.5 rounded bg-green-100 text-green-800">
            <div className="text-[10px] uppercase font-medium">SCR</div>
            <div className="text-base font-bold">{litho.scr_м ?? '-'}</div>
            <div className="text-[10px]">м</div>
          </div>
          <div className="flex-1 py-1.5 rounded bg-blue-100 text-blue-800">
            <div className="text-[10px] uppercase font-medium">RQD</div>
            <div className="text-base font-bold">{litho.rqd_м ?? '-'}</div>
            <div className="text-[10px]">м</div>
          </div>
          <div className="flex-1 py-1.5 rounded bg-orange-100 text-orange-800">
            <div className="text-[10px] uppercase font-medium">Трещ.</div>
            <div className="text-base font-bold">{litho.трещиноватость || '-'}</div>
          </div>
        </div>

        {/* Fracture angles */}
        {(litho.трещины_0_30 > 0 || litho.трещины_30_60 > 0 || litho.трещины_60_90 > 0) && (
          <div className="flex gap-1 px-2 py-1.5 border-b text-center text-xs">
            <div className="flex-1 bg-gray-50 rounded py-1">
              <div className="text-[10px] text-gray-500">0-30°</div>
              <div className="font-semibold">{litho.трещины_0_30 || 0}</div>
            </div>
            <div className="flex-1 bg-gray-50 rounded py-1">
              <div className="text-[10px] text-gray-500">30-60°</div>
              <div className="font-semibold">{litho.трещины_30_60 || 0}</div>
            </div>
            <div className="flex-1 bg-gray-50 rounded py-1">
              <div className="text-[10px] text-gray-500">60-90°</div>
              <div className="font-semibold">{litho.трещины_60_90 || 0}</div>
            </div>
          </div>
        )}

        {/* Properties grid */}
        <div className="p-3 space-y-2 text-sm">
          {litho.структура && (
            <div className="flex justify-between">
              <span className="text-xs text-gray-500">Структура</span>
              <span className="text-xs font-medium">{litho.структура}</span>
            </div>
          )}
          {litho.размер_зерна && (
            <div className="flex justify-between">
              <span className="text-xs text-gray-500">Размер зерна</span>
              <span className="text-xs font-medium">{litho.размер_зерна}</span>
            </div>
          )}
          {litho.текстура && (
            <div className="flex justify-between">
              <span className="text-xs text-gray-500">Текстура</span>
              <span className="text-xs font-medium">{litho.текстура}</span>
            </div>
          )}
          {litho.вторичные_изменения && litho.вторичные_изменения !== 'нет' && (
            <div>
              <span className="text-xs text-gray-500">Вторичные изменения</span>
              <p className="text-xs font-medium text-orange-700">{litho.вторичные_изменения}</p>
            </div>
          )}
          {litho.прожилкование && litho.прожилкование !== 'Не наблюдается' && (
            <div>
              <span className="text-xs text-gray-500">Прожилкование</span>
              <p className="text-xs font-medium">{litho.прожилкование}</p>
            </div>
          )}

          {/* Mineralization */}
          {miner.наличие && miner.наличие !== 'Не наблюдается' && miner.наличие !== 'Визуально не наблюдается' && (
            <div className="border-t pt-2">
              <span className="text-xs text-gray-500 uppercase">Минерализация</span>
              <div className="mt-1 space-y-0.5">
                <div className="flex justify-between text-xs">
                  <span className="text-gray-400">Наличие:</span>
                  <span className="font-medium text-purple-700">{miner.наличие}</span>
                </div>
                {miner.тип && miner.тип !== '-' && (
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-400">Тип:</span>
                    <span>{miner.тип}</span>
                  </div>
                )}
                {miner.распределение && miner.распределение !== '-' && (
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-400">Распределение:</span>
                    <span>{miner.распределение}</span>
                  </div>
                )}
                {miner.интенсивность_процент > 0 && (
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-400">Интенсивность:</span>
                    <span className="font-bold text-purple-700">{miner.интенсивность_процент}%</span>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Description */}
          {litho.описание && (
            <div className="border-t pt-2">
              <span className="text-xs text-gray-500 uppercase">Описание</span>
              <p className="text-xs text-gray-700 mt-1">{litho.описание}</p>
            </div>
          )}
        </div>
      </div>

      {/* Modal for full-size image - DRY or WET */}
      {showModal && (
        <div
          className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4"
          onClick={() => setShowModal(false)}
        >
          <div className="relative max-w-5xl max-h-[90vh]">
            <button
              className="absolute -top-10 right-0 text-white text-xl hover:text-gray-300"
              onClick={() => setShowModal(false)}
            >
              Закрыть
            </button>
            <div className="bg-white p-4 rounded-lg">
              <div className="text-center mb-3">
                <div className="text-lg font-bold text-gray-800">
                  Керн #{core.number} | {core.depth_from} - {core.depth_to} м
                </div>
                {litho.порода && (
                  <div className="text-emerald-600 font-medium">
                    {litho.порода} | {litho.цвет || ''}
                  </div>
                )}
                {/* Toggle buttons */}
                {hasDry && hasWet && (
                  <div className="flex justify-center gap-2 mt-2">
                    <button
                      className={`text-xs px-3 py-1 rounded ${modalType === 'dry' ? 'bg-amber-500 text-white' : 'bg-gray-200 text-gray-600'}`}
                      onClick={(e) => { e.stopPropagation(); setModalType('dry') }}
                    >
                      СУХОЙ
                    </button>
                    <button
                      className={`text-xs px-3 py-1 rounded ${modalType === 'wet' ? 'bg-cyan-500 text-white' : 'bg-gray-200 text-gray-600'}`}
                      onClick={(e) => { e.stopPropagation(); setModalType('wet') }}
                    >
                      МОКРЫЙ
                    </button>
                  </div>
                )}
              </div>
              <img
                src={modalType === 'wet' && wetSrc ? wetSrc : drySrc}
                alt={`Core ${core.number} ${modalType}`}
                className="max-h-[75vh] w-auto mx-auto"
                onClick={(e) => e.stopPropagation()}
              />
            </div>
          </div>
        </div>
      )}
    </>
  )
}

export default CoreCard
