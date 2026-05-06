import React, { useState, useEffect } from 'react'
import axios from 'axios'
import { supabase } from './lib/supabase'
import CoreCard from './components/CoreCard'
import Summary from './components/Summary'

const API_URL = '/api'

// Attach auth token to all requests
axios.interceptors.request.use(async (config) => {
  const { data: { session } } = await supabase.auth.getSession()
  if (session?.access_token) {
    config.headers.Authorization = `Bearer ${session.access_token}`
  }
  return config
})

function App({ session }) {
  // MinIO browser state
  const [wells, setWells] = useState([])
  const [selectedWell, setSelectedWell] = useState(null)
  const [trays, setTrays] = useState([])
  const [selectedTrayIndex, setSelectedTrayIndex] = useState(null)

  // All trays previews: { [index]: { dry: base64, wet: base64 } }
  const [allPreviews, setAllPreviews] = useState({})
  const [loadingAllPreviews, setLoadingAllPreviews] = useState(false)

  // Image & analysis state
  const [dryPreview, setDryPreview] = useState(null)
  const [wetPreview, setWetPreview] = useState(null)
  const [annotatedImage, setAnnotatedImage] = useState(null)
  const [wetAnnotatedImage, setWetAnnotatedImage] = useState(null)
  const [ocrData, setOcrData] = useState(null)
  const [numDryCores, setNumDryCores] = useState(0)
  const [numWetCores, setNumWetCores] = useState(0)
  const [analysisData, setAnalysisData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [loadingWells, setLoadingWells] = useState(false)
  const [loadingTrays, setLoadingTrays] = useState(false)
  const [step, setStep] = useState('browse') // browse, preview, ocr, analysis
  const [error, setError] = useState(null)

  // Photo zoom modal
  const [zoomImage, setZoomImage] = useState(null)
  const [zoomLabel, setZoomLabel] = useState('')

  // Form fields
  const [depthFrom, setDepthFrom] = useState(0)
  const [depthTo, setDepthTo] = useState(0)
  const [numTrays, setNumTrays] = useState(8)
  const [trayNumber, setTrayNumber] = useState(1)
  const [maxCores, setMaxCores] = useState(10)
  const [confidence, setConfidence] = useState(0.25)

  // Load wells on mount
  useEffect(() => {
    loadWells()
  }, [])

  const loadWells = async () => {
    setLoadingWells(true)
    try {
      const res = await axios.get(`${API_URL}/wells`)
      setWells(res.data.wells)
    } catch (err) {
      setError('MinIO unavailable: ' + (err.message || ''))
    } finally {
      setLoadingWells(false)
    }
  }

  const selectWell = async (wellName) => {
    setSelectedWell(wellName)
    setSelectedTrayIndex(null)
    setDryPreview(null)
    setWetPreview(null)
    setAnnotatedImage(null)
    setWetAnnotatedImage(null)
    setOcrData(null)
    setAnalysisData(null)
    setAllPreviews({})
    setNumDryCores(0)
    setNumWetCores(0)
    setStep('browse')
    setError(null)
    setLoadingTrays(true)
    try {
      const res = await axios.get(`${API_URL}/wells/${wellName}/trays`)
      setTrays(res.data.trays)
      setNumTrays(res.data.total)
    } catch (err) {
      setError('Failed to load trays: ' + (err.message || ''))
    } finally {
      setLoadingTrays(false)
    }
  }

  // Load ALL tray previews (dry+wet pairs)
  const loadAllPreviews = async () => {
    if (!selectedWell || trays.length === 0) return
    setLoadingAllPreviews(true)
    const previews = {}

    // Load in batches of 4 pairs to avoid overwhelming the server
    for (let i = 0; i < trays.length; i += 4) {
      const batch = trays.slice(i, i + 4)
      const promises = batch.map(async (tray, batchIdx) => {
        const idx = i + batchIdx
        const pair = { dry: null, wet: null }
        try {
          const dryRes = await axios.get(`${API_URL}/wells/${selectedWell}/trays/${idx}/preview?photo_type=dry`)
          pair.dry = `data:image/jpeg;base64,${dryRes.data.image}`
        } catch { /* skip */ }
        if (tray.has_wet) {
          try {
            const wetRes = await axios.get(`${API_URL}/wells/${selectedWell}/trays/${idx}/preview?photo_type=wet`)
            pair.wet = `data:image/jpeg;base64,${wetRes.data.image}`
          } catch { /* skip */ }
        }
        return { idx, pair }
      })
      const results = await Promise.all(promises)
      results.forEach(({ idx, pair }) => { previews[idx] = pair })
      // Update state progressively so user sees photos loading
      setAllPreviews(prev => ({ ...prev, ...Object.fromEntries(results.map(r => [r.idx, r.pair])) }))
    }
    setLoadingAllPreviews(false)
  }

  const selectTray = async (index) => {
    setSelectedTrayIndex(index)
    setAnnotatedImage(null)
    setWetAnnotatedImage(null)
    setOcrData(null)
    setAnalysisData(null)
    setNumDryCores(0)
    setNumWetCores(0)
    setStep('preview')
    setError(null)
    setLoading(true)
    setDryPreview(null)
    setWetPreview(null)

    const tray = trays[index]
    setDepthFrom(tray.interval_from)
    setDepthTo(tray.interval_to)
    setTrayNumber(index + 1)

    try {
      // Load dry
      const dryRes = await axios.get(`${API_URL}/wells/${selectedWell}/trays/${index}/preview?photo_type=dry`)
      setDryPreview(`data:image/jpeg;base64,${dryRes.data.image}`)

      // Load wet automatically if available
      if (tray.has_wet) {
        try {
          const wetRes = await axios.get(`${API_URL}/wells/${selectedWell}/trays/${index}/preview?photo_type=wet`)
          setWetPreview(`data:image/jpeg;base64,${wetRes.data.image}`)
        } catch {
          // no wet — ok
        }
      }
    } catch (err) {
      setError('Failed to load preview: ' + (err.message || ''))
    } finally {
      setLoading(false)
    }
  }

  const runOCR = async () => {
    if (selectedTrayIndex === null || !selectedWell) return
    setLoading(true)
    setError(null)

    try {
      const res = await axios.post(
        `${API_URL}/wells/${selectedWell}/trays/${selectedTrayIndex}/ocr?confidence=${confidence}`
      )
      setAnnotatedImage(`data:image/jpeg;base64,${res.data.annotated_image}`)
      if (res.data.wet_annotated_image) {
        setWetAnnotatedImage(`data:image/jpeg;base64,${res.data.wet_annotated_image}`)
      }
      setNumDryCores(res.data.num_dry_cores || 0)
      setNumWetCores(res.data.num_wet_cores || 0)
      setOcrData(res.data.ocr)
      if (res.data.ocr.depth_from) setDepthFrom(res.data.ocr.depth_from)
      if (res.data.ocr.depth_to) setDepthTo(res.data.ocr.depth_to)
      setStep('ocr')
    } catch (err) {
      setError(err.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
    }
  }

  const runAnalysis = async () => {
    if (selectedTrayIndex === null || !selectedWell) return
    setLoading(true)
    setError(null)

    try {
      const params = new URLSearchParams({
        depth_from: depthFrom, depth_to: depthTo,
        num_trays: numTrays, tray_number: trayNumber,
        max_cores: maxCores, confidence: confidence
      })
      const res = await axios.post(
        `${API_URL}/wells/${selectedWell}/trays/${selectedTrayIndex}/analyze?${params}`
      )
      setAnalysisData(res.data)
      setStep('analysis')
    } catch (err) {
      setError(err.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
    }
  }

  const exportReport = async () => {
    setLoading(true)
    setError(null)
    try {
      const params = new URLSearchParams({
        depth_from: depthFrom, depth_to: depthTo,
        num_trays: numTrays, tray_number: trayNumber,
        well: selectedWell || '', site: ocrData?.site || ''
      })
      const res = await axios.post(`${API_URL}/export?${params}`, null, { responseType: 'blob' })
      const url = window.URL.createObjectURL(new Blob([res.data]))
      const link = document.createElement('a')
      link.href = url
      link.setAttribute('download', `lithology_${selectedWell || 'export'}_${trayNumber}.xlsx`)
      document.body.appendChild(link)
      link.click()
      link.remove()
      window.URL.revokeObjectURL(url)
    } catch (err) {
      setError(err.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
    }
  }

  const openZoom = (imgSrc, label) => {
    setZoomImage(imgSrc)
    setZoomLabel(label)
  }

  const currentTray = selectedTrayIndex !== null ? trays[selectedTrayIndex] : null
  const allPreviewsCount = Object.keys(allPreviews).length

  return (
    <div className="min-h-screen bg-gray-100 flex flex-col">
      {/* Header */}
      <header className="text-white shadow-lg" style={{ background: 'linear-gradient(90deg, #1E1E2E 0%, #2E46BD 100%)' }}>
        <div className="px-4 py-3 flex items-center justify-between">
          {/* Left: Logo */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg flex items-center justify-center" style={{ background: '#527CFB' }}>
              <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M20 7l-8-4-8 4m16 0l-8 4m8-4v10l-8 4m0-10L4 7m8 4v10M4 7v10l8 4" />
              </svg>
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight leading-tight">Core AI</h1>
              <p className="text-xs leading-tight" style={{ color: 'rgba(255,255,255,0.5)' }}>BTS Digital</p>
            </div>
          </div>
          {/* Center: Well & Tray badges */}
          <div className="flex items-center gap-2">
            {selectedWell && (
              <span className="px-3 py-1 rounded-full text-xs font-medium" style={{ background: 'rgba(82,124,251,0.3)', border: '1px solid rgba(82,124,251,0.5)' }}>
                {selectedWell}
              </span>
            )}
            {currentTray && (
              <span className="px-3 py-1 rounded-full text-xs font-medium" style={{ background: 'rgba(255,255,255,0.15)' }}>
                {currentTray.interval_from}-{currentTray.interval_to}m
              </span>
            )}
          </div>
          {/* Right: User */}
          <div className="flex items-center gap-3 text-sm">
            <span className="text-xs hidden sm:inline" style={{ color: 'rgba(255,255,255,0.6)' }}>
              {session?.user?.email}
            </span>
            <button
              onClick={() => supabase.auth.signOut()}
              className="text-xs px-3 py-1 rounded-full transition"
              style={{ background: 'rgba(255,255,255,0.1)', border: '1px solid rgba(255,255,255,0.2)' }}
              onMouseEnter={(e) => e.target.style.background = 'rgba(255,255,255,0.2)'}
              onMouseLeave={(e) => e.target.style.background = 'rgba(255,255,255,0.1)'}
            >
              Выйти
            </button>
          </div>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Left Sidebar - MinIO Browser */}
        <aside className="w-72 bg-white border-r overflow-y-auto flex-shrink-0">
          {/* Wells */}
          <div className="p-3 border-b bg-slate-50">
            <h2 className="text-sm font-bold text-slate-700 uppercase tracking-wide">
              Скважины
              {loadingWells && <span className="ml-2 text-xs text-gray-400">...</span>}
            </h2>
          </div>

          <div className="max-h-48 overflow-y-auto border-b">
            {wells.map((w) => (
              <button
                key={w.name}
                onClick={() => selectWell(w.name)}
                className={`w-full text-left px-3 py-2 text-sm border-b border-gray-50 hover:bg-blue-50 transition ${
                  selectedWell === w.name ? 'bg-blue-100 text-blue-800 font-medium' : 'text-gray-700'
                }`}
              >
                <div className="font-medium">{w.name}</div>
                <div className="text-xs text-gray-400">
                  {w.dry_count} dry / {w.wet_count} wet
                </div>
              </button>
            ))}
            {wells.length === 0 && !loadingWells && (
              <div className="p-3 text-sm text-gray-400 text-center">MinIO empty</div>
            )}
          </div>

          {/* Trays + Show All button */}
          {selectedWell && (
            <>
              <div className="p-3 border-b bg-slate-50 flex justify-between items-center">
                <h2 className="text-sm font-bold text-slate-700 uppercase tracking-wide">
                  Ящики ({trays.length})
                  {loadingTrays && <span className="ml-2 text-xs text-gray-400">...</span>}
                </h2>
                <button
                  onClick={loadAllPreviews}
                  disabled={loadingAllPreviews}
                  className="text-xs bg-indigo-500 text-white px-2 py-0.5 rounded hover:bg-indigo-600 disabled:bg-gray-400 transition"
                  title="Загрузить все фото парами: сухой + мокрый"
                >
                  {loadingAllPreviews ? `${allPreviewsCount}/${trays.length}...` : 'Все фото'}
                </button>
              </div>

              <div className="overflow-y-auto">
                {trays.map((tray, i) => (
                  <button
                    key={i}
                    onClick={() => selectTray(i)}
                    className={`w-full text-left px-3 py-2 text-sm border-b border-gray-50 hover:bg-blue-50 transition ${
                      selectedTrayIndex === i ? 'bg-blue-100 text-blue-800' : 'text-gray-700'
                    }`}
                  >
                    <div className="flex justify-between items-center">
                      <span className="font-medium">
                        #{i + 1} &nbsp; {tray.interval_from}-{tray.interval_to}m
                      </span>
                      <div className="flex gap-1">
                        {allPreviews[i] && <span className="text-xs text-green-500">ok</span>}
                        {tray.has_wet && (
                          <span className="text-xs bg-cyan-100 text-cyan-700 px-1.5 py-0.5 rounded">wet</span>
                        )}
                      </div>
                    </div>
                    <div className="text-xs text-gray-400 truncate">{tray.dry_file}</div>
                  </button>
                ))}
              </div>
            </>
          )}
        </aside>

        {/* Main Content */}
        <main className="flex-1 overflow-y-auto p-4">
          {/* Error */}
          {error && (
            <div className="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded mb-4 text-sm">
              <strong>Ошибка:</strong> {error}
              <button onClick={() => setError(null)} className="float-right text-red-700 font-bold">&times;</button>
            </div>
          )}

          {/* No selection */}
          {!selectedWell && (
            <div className="flex items-center justify-center h-full text-gray-400">
              <div className="text-center">
                <svg className="w-16 h-16 mx-auto mb-4 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M20 7l-8-4-8 4m16 0l-8 4m8-4v10l-8 4m0-10L4 7m8 4v10M4 7v10l8 4" />
                </svg>
                <p className="text-lg">Выберите скважину</p>
                <p className="text-sm mt-1">Затем выберите ящик для анализа</p>
              </div>
            </div>
          )}

          {/* All Trays Gallery (when "Все фото" loaded and no tray selected) */}
          {selectedWell && selectedTrayIndex === null && allPreviewsCount > 0 && (
            <div className="space-y-4">
              <h2 className="text-lg font-bold text-slate-700">
                {selectedWell} — все ящики ({allPreviewsCount} из {trays.length})
                {loadingAllPreviews && <span className="text-sm font-normal text-gray-400 ml-2">загрузка...</span>}
              </h2>
              {trays.map((tray, i) => {
                const p = allPreviews[i]
                if (!p) return null
                return (
                  <div
                    key={i}
                    className={`bg-white rounded-lg shadow p-3 cursor-pointer hover:ring-2 hover:ring-blue-400 transition ${
                      selectedTrayIndex === i ? 'ring-2 ring-blue-500' : ''
                    }`}
                    onClick={() => selectTray(i)}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-sm font-semibold text-slate-700">
                        #{i + 1} — {tray.interval_from} - {tray.interval_to} м
                      </h3>
                      <span className="text-xs text-gray-400">{tray.dry_file}</span>
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      {/* DRY */}
                      <div>
                        <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-0.5 rounded text-center mb-1">
                          СУХОЙ
                        </div>
                        {p.dry ? (
                          <img
                            src={p.dry}
                            alt={`Dry #${i+1}`}
                            className="w-full rounded border cursor-pointer hover:brightness-95"
                            onClick={(e) => { e.stopPropagation(); openZoom(p.dry, `СУХОЙ #${i+1} | ${tray.interval_from}-${tray.interval_to} м`) }}
                          />
                        ) : (
                          <div className="h-32 bg-gray-100 rounded flex items-center justify-center text-gray-400 text-xs">Нет фото</div>
                        )}
                      </div>
                      {/* WET */}
                      <div>
                        <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-0.5 rounded text-center mb-1">
                          МОКРЫЙ
                        </div>
                        {p.wet ? (
                          <img
                            src={p.wet}
                            alt={`Wet #${i+1}`}
                            className="w-full rounded border cursor-pointer hover:brightness-95"
                            onClick={(e) => { e.stopPropagation(); openZoom(p.wet, `МОКРЫЙ #${i+1} | ${tray.interval_from}-${tray.interval_to} м`) }}
                          />
                        ) : (
                          <div className="h-32 bg-gray-100 rounded flex items-center justify-center text-gray-400 text-xs">
                            {tray.has_wet ? 'Загрузка...' : 'Нет мокрого'}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {/* Prompt to select or load */}
          {selectedWell && selectedTrayIndex === null && allPreviewsCount === 0 && (
            <div className="flex items-center justify-center h-full text-gray-400">
              <div className="text-center">
                <p className="text-lg">Выберите ящик из списка</p>
                <p className="text-sm mt-2">или нажмите <span className="font-medium text-indigo-500">"Все фото"</span> чтобы загрузить все пары (сухой + мокрый)</p>
              </div>
            </div>
          )}

          {/* Content when tray selected */}
          {currentTray && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              {/* Left: Preview + Controls */}
              <div className="lg:col-span-1 space-y-4">
                {/* Back to gallery button */}
                {allPreviewsCount > 0 && (
                  <button
                    onClick={() => { setSelectedTrayIndex(null); setStep('browse'); setDryPreview(null); setWetPreview(null); setAnnotatedImage(null); setWetAnnotatedImage(null); setAnalysisData(null) }}
                    className="text-xs text-indigo-600 hover:text-indigo-800 flex items-center gap-1"
                  >
                    <span>&larr;</span> Назад ко всем ящикам
                  </button>
                )}

                {/* DRY + WET previews side by side - clickable to zoom */}
                <div className="bg-white rounded-lg shadow p-3">
                  <h3 className="text-sm font-semibold mb-2">
                    #{selectedTrayIndex + 1} — {currentTray.interval_from} - {currentTray.interval_to} м
                  </h3>
                  <div className={`grid ${wetPreview ? 'grid-cols-2' : 'grid-cols-1'} gap-2`}>
                    {/* DRY */}
                    <div>
                      <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-0.5 rounded text-center mb-1">
                        СУХОЙ
                      </div>
                      {dryPreview ? (
                        <div className="relative cursor-pointer group" onClick={() => openZoom(dryPreview, `СУХОЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)}>
                          <img src={dryPreview} alt="Dry" className="w-full rounded border group-hover:brightness-90 transition" />
                          <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition">
                            <span className="bg-black/60 text-white text-xs px-2 py-1 rounded">Увеличить</span>
                          </div>
                        </div>
                      ) : (
                        <div className="h-40 bg-gray-100 rounded flex items-center justify-center text-gray-400 text-xs">
                          {loading ? '...' : 'Нет фото'}
                        </div>
                      )}
                    </div>
                    {/* WET */}
                    {wetPreview && (
                      <div>
                        <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-0.5 rounded text-center mb-1">
                          МОКРЫЙ
                        </div>
                        <div className="relative cursor-pointer group" onClick={() => openZoom(wetPreview, `МОКРЫЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)}>
                          <img src={wetPreview} alt="Wet" className="w-full rounded border group-hover:brightness-90 transition" />
                          <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition">
                            <span className="bg-black/60 text-white text-xs px-2 py-1 rounded">Увеличить</span>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                  {!currentTray.has_wet && (
                    <div className="text-xs text-gray-400 mt-1 text-center">Мокрое фото отсутствует</div>
                  )}
                  {currentTray.has_wet && (
                    <div className="text-xs text-green-600 mt-1 text-center font-medium">
                      Анализ по обоим фото (сухой + мокрый)
                    </div>
                  )}
                </div>

                {/* Settings */}
                <div className="bg-white rounded-lg shadow p-3">
                  <h3 className="text-sm font-semibold mb-2">Параметры</h3>
                  <div className="space-y-2">
                    <div>
                      <label className="block text-xs font-medium text-gray-600">YOLO Confidence</label>
                      <input
                        type="range" min="0.1" max="1" step="0.05"
                        value={confidence}
                        onChange={(e) => setConfidence(parseFloat(e.target.value))}
                        className="w-full"
                      />
                      <span className="text-xs text-gray-500">{confidence}</span>
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Глубина от</label>
                        <input type="number" value={depthFrom}
                          onChange={(e) => setDepthFrom(parseFloat(e.target.value) || 0)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Глубина до</label>
                        <input type="number" value={depthTo}
                          onChange={(e) => setDepthTo(parseFloat(e.target.value) || 0)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border"
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Всего ящиков</label>
                        <input type="number" value={numTrays}
                          onChange={(e) => setNumTrays(parseInt(e.target.value) || 1)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Max кернов</label>
                        <input type="number" value={maxCores}
                          onChange={(e) => setMaxCores(parseInt(e.target.value) || 1)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border"
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Action Buttons */}
                <div className="bg-white rounded-lg shadow p-3 space-y-2">
                  <button
                    onClick={runOCR}
                    disabled={loading}
                    className="w-full bg-blue-600 text-white py-2 px-4 rounded text-sm hover:bg-blue-700 disabled:bg-gray-400 transition"
                  >
                    {loading && step === 'preview' ? 'Обработка...' : '1. OCR + Сегментация'}
                  </button>

                  <button
                    onClick={runAnalysis}
                    disabled={step === 'browse' || step === 'preview' || loading}
                    className="w-full bg-green-600 text-white py-2 px-4 rounded text-sm hover:bg-green-700 disabled:bg-gray-400 transition"
                  >
                    {loading && step === 'ocr' ? 'Анализ...' : '2. Анализ литологии (сухой + мокрый)'}
                  </button>

                  <button
                    onClick={exportReport}
                    disabled={step !== 'analysis' || loading}
                    className="w-full bg-purple-600 text-white py-2 px-4 rounded text-sm hover:bg-purple-700 disabled:bg-gray-400 transition flex items-center justify-center gap-2"
                  >
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    {loading ? 'Экспорт...' : '3. Экспорт по шаблону (.xlsx)'}
                  </button>
                </div>

                {/* OCR Results */}
                {ocrData && (
                  <div className="bg-white rounded-lg shadow p-3">
                    <h3 className="text-sm font-semibold mb-2">Результаты OCR</h3>
                    <div className="space-y-1 text-xs">
                      <p><span className="font-medium">Участок:</span> {ocrData.site || '-'}</p>
                      <p><span className="font-medium">Скважина:</span> {ocrData.well || '-'}</p>
                      <p><span className="font-medium">Дата:</span> {ocrData.date || '-'}</p>
                      <p><span className="font-medium">Интервал:</span> {depthFrom} - {depthTo} м</p>
                    </div>
                  </div>
                )}
              </div>

              {/* Right: Results */}
              <div className="lg:col-span-2 space-y-4">
                {/* Full-size DRY + WET photos side by side */}
                {(dryPreview || wetPreview) && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-3">
                      Фото ящика #{selectedTrayIndex + 1}: {currentTray.interval_from} - {currentTray.interval_to} м
                    </h2>
                    <div className={`grid ${dryPreview && wetPreview ? 'grid-cols-2' : 'grid-cols-1'} gap-3`}>
                      {dryPreview && (
                        <div>
                          <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-2">
                            СУХОЙ
                          </div>
                          <img
                            src={dryPreview}
                            alt="Dry tray"
                            className="w-full rounded border cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(dryPreview, `СУХОЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)}
                          />
                        </div>
                      )}
                      {wetPreview && (
                        <div>
                          <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-2">
                            МОКРЫЙ
                          </div>
                          <img
                            src={wetPreview}
                            alt="Wet tray"
                            className="w-full rounded border cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(wetPreview, `МОКРЫЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)}
                          />
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Annotated Images - DRY + WET side by side */}
                {annotatedImage && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-2">
                      YOLO Сегментация
                      <span className="ml-2 text-xs font-normal text-gray-500">
                        сухой: {numDryCores} кернов{wetAnnotatedImage ? ` / мокрый: ${numWetCores} кернов` : ''}
                        {numDryCores !== numWetCores && wetAnnotatedImage && (
                          <span className="text-orange-500 ml-1">(разное кол-во!)</span>
                        )}
                      </span>
                    </h2>
                    <div className={`grid ${wetAnnotatedImage ? 'grid-cols-2' : 'grid-cols-1'} gap-3`}>
                      <div>
                        <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-1">
                          СУХОЙ ({numDryCores})
                        </div>
                        <img
                          src={annotatedImage}
                          alt="Dry annotated"
                          className="w-full rounded cursor-pointer hover:brightness-95 transition"
                          onClick={() => openZoom(annotatedImage, `YOLO Сухой (${numDryCores} кернов)`)}
                        />
                      </div>
                      {wetAnnotatedImage && (
                        <div>
                          <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-1">
                            МОКРЫЙ ({numWetCores})
                          </div>
                          <img
                            src={wetAnnotatedImage}
                            alt="Wet annotated"
                            className="w-full rounded cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(wetAnnotatedImage, `YOLO Мокрый (${numWetCores} кернов)`)}
                          />
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Summary */}
                {analysisData && (
                  <Summary
                    tray={analysisData.tray}
                    summary={analysisData.summary}
                    ocrData={ocrData}
                  />
                )}

                {/* Cores Grid */}
                {analysisData && analysisData.cores && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-3">Анализ кернов</h2>
                    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                      {analysisData.cores.map((core) => (
                        <CoreCard key={core.number} core={core} />
                      ))}
                    </div>
                  </div>
                )}

                {/* Loading */}
                {loading && (
                  <div className="bg-white rounded-lg shadow p-8 text-center">
                    <div className="animate-spin rounded-full h-10 w-10 border-b-2 border-blue-600 mx-auto"></div>
                    <p className="mt-3 text-gray-600 text-sm">
                      {step === 'preview' ? 'YOLO сегментация обоих ящиков (сухой + мокрый) + OCR...' : 'Анализ литологии попарно (Qwen + API)...'}
                    </p>
                    {step !== 'preview' && currentTray?.has_wet && (
                      <p className="text-xs text-gray-400 mt-1">Каждый керн: сухой crop + мокрый crop = одно описание</p>
                    )}
                  </div>
                )}

                {/* Empty state */}
                {!dryPreview && !annotatedImage && !analysisData && !loading && (
                  <div className="bg-white rounded-lg shadow p-8 text-center text-gray-400">
                    <p>Нажмите "1. OCR + Сегментация" для начала</p>
                  </div>
                )}
              </div>
            </div>
          )}
        </main>
      </div>

      {/* Footer */}
      <footer className="px-4 py-2 border-t border-gray-200 bg-white flex-shrink-0">
        <div className="flex justify-end items-center gap-4 text-xs" style={{ color: '#5A5A6E' }}>
          <span>Core AI v2.0</span>
          <span style={{ color: '#DDDDDD' }}>|</span>
          <span>BTS Digital</span>
          <span style={{ color: '#DDDDDD' }}>|</span>
          <span>&copy; {new Date().getFullYear()}</span>
        </div>
      </footer>

      {/* Zoom Modal */}
      {zoomImage && (
        <div
          className="fixed inset-0 bg-black/85 z-50 flex items-center justify-center p-4"
          onClick={() => setZoomImage(null)}
        >
          <div className="relative max-w-[95vw] max-h-[95vh]">
            <div className="absolute -top-10 left-0 right-0 flex justify-between items-center">
              <span className="text-white font-medium text-sm">{zoomLabel}</span>
              <button
                className="text-white text-xl hover:text-gray-300 px-3"
                onClick={() => setZoomImage(null)}
              >
                Закрыть
              </button>
            </div>
            <img
              src={zoomImage}
              alt="Zoom"
              className="max-w-[95vw] max-h-[90vh] object-contain rounded"
              onClick={(e) => e.stopPropagation()}
            />
          </div>
        </div>
      )}
    </div>
  )
}

export default App
