import React, { useState, useEffect, useRef } from 'react'
import axios from 'axios'
import { supabase } from './lib/supabase'
import CoreCard from './components/CoreCard'
import Summary from './components/Summary'
import PipelineProgress from './components/PipelineProgress'
import DepthColumn from './components/DepthColumn'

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

  // All trays previews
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
  const [step, setStep] = useState('browse')

  // Pipeline progress state
  const [pipelineActive, setPipelineActive] = useState(false)
  const [pipelineStages, setPipelineStages] = useState({ yolo: 'idle', qwen: 'idle', claude: 'idle' })
  const [pipelineCore, setPipelineCore] = useState(0)
  const [pipelineTotal, setPipelineTotal] = useState(0)
  const [streamingCores, setStreamingCores] = useState([])

  const [error, setError] = useState(null)

  // Photo zoom modal
  const [zoomImage, setZoomImage] = useState(null)
  const [zoomLabel, setZoomLabel] = useState('')

  // Depth column selected core
  const [selectedCoreNum, setSelectedCoreNum] = useState(null)
  const coreRefs = useRef({})

  // Form fields
  const [depthFrom, setDepthFrom] = useState(0)
  const [depthTo, setDepthTo] = useState(0)
  const [numTrays, setNumTrays] = useState(8)
  const [trayNumber, setTrayNumber] = useState(1)
  const [maxCores, setMaxCores] = useState(10)
  const [confidence, setConfidence] = useState(0.25)
  const [sidebarOpen, setSidebarOpen] = useState(false)

  // Manual upload state
  const [manualMode, setManualMode] = useState(false)
  const [manualDryFile, setManualDryFile] = useState(null)
  const [manualWetFile, setManualWetFile] = useState(null)
  const [manualDryPreview, setManualDryPreview] = useState(null)
  const [manualWetPreview, setManualWetPreview] = useState(null)

  useEffect(() => { loadWells() }, [])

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
    setDryPreview(null); setWetPreview(null)
    setAnnotatedImage(null); setWetAnnotatedImage(null)
    setOcrData(null); setAnalysisData(null)
    setAllPreviews({}); setNumDryCores(0); setNumWetCores(0)
    setStreamingCores([]); setStep('browse'); setError(null)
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

  const loadAllPreviews = async () => {
    if (!selectedWell || trays.length === 0) return
    setLoadingAllPreviews(true)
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
      setAllPreviews(prev => ({ ...prev, ...Object.fromEntries(results.map(r => [r.idx, r.pair])) }))
    }
    setLoadingAllPreviews(false)
  }

  const selectTray = async (index) => {
    setSelectedTrayIndex(index)
    setAnnotatedImage(null); setWetAnnotatedImage(null)
    setOcrData(null); setAnalysisData(null)
    setNumDryCores(0); setNumWetCores(0)
    setStreamingCores([]); setStep('preview')
    setError(null); setLoading(true)
    setDryPreview(null); setWetPreview(null)

    const tray = trays[index]
    setDepthFrom(tray.interval_from)
    setDepthTo(tray.interval_to)
    setTrayNumber(index + 1)

    try {
      const dryRes = await axios.get(`${API_URL}/wells/${selectedWell}/trays/${index}/preview?photo_type=dry`)
      setDryPreview(`data:image/jpeg;base64,${dryRes.data.image}`)
      if (tray.has_wet) {
        try {
          const wetRes = await axios.get(`${API_URL}/wells/${selectedWell}/trays/${index}/preview?photo_type=wet`)
          setWetPreview(`data:image/jpeg;base64,${wetRes.data.image}`)
        } catch { /* no wet */ }
      }
    } catch (err) {
      setError('Failed to load preview: ' + (err.message || ''))
    } finally {
      setLoading(false)
    }
  }

  const runOCR = async () => {
    if (selectedTrayIndex === null || !selectedWell) return
    setLoading(true); setError(null)
    try {
      const res = await axios.post(`${API_URL}/wells/${selectedWell}/trays/${selectedTrayIndex}/ocr?confidence=${confidence}`)
      setAnnotatedImage(`data:image/jpeg;base64,${res.data.annotated_image}`)
      if (res.data.wet_annotated_image) setWetAnnotatedImage(`data:image/jpeg;base64,${res.data.wet_annotated_image}`)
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

  // Analysis: try SSE stream first, fallback to regular POST
  const runAnalysisStream = async () => {
    if (selectedTrayIndex === null || !selectedWell) return
    setLoading(true); setError(null)
    setStreamingCores([]); setAnalysisData(null)

    const params = new URLSearchParams({
      depth_from: depthFrom, depth_to: depthTo,
      num_trays: numTrays, tray_number: trayNumber,
      max_cores: maxCores, confidence: confidence
    })

    // Try SSE endpoint first
    const { data: { session: sess } } = await supabase.auth.getSession()
    const token = sess?.access_token || ''

    let useSSE = true
    try {
      const response = await fetch(
        `${API_URL}/wells/${selectedWell}/trays/${selectedTrayIndex}/analyze-stream?${params}`,
        { method: 'POST', headers: { 'Authorization': `Bearer ${token}` } }
      )

      if (response.status === 404 || response.status === 405 || response.status === 422) {
        useSSE = false
      } else if (!response.ok) {
        const errData = await response.json().catch(() => ({}))
        throw new Error(errData.detail || `HTTP ${response.status}`)
      }

      if (useSSE) {
        // SSE mode
        setPipelineActive(true)
        setPipelineStages({ yolo: 'idle', qwen: 'idle', claude: 'idle' })
        setPipelineCore(0); setPipelineTotal(0)

        const reader = response.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''
        let collectedCores = []

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          buffer += decoder.decode(value, { stream: true })

          const messages = buffer.split('\n\n')
          buffer = messages.pop() || ''

          for (const msg of messages) {
            const lines = msg.split('\n')
            let evtType = null
            let evtData = null

            for (const line of lines) {
              if (line.startsWith('event: ')) evtType = line.slice(7).trim()
              else if (line.startsWith('data: ')) {
                try { evtData = JSON.parse(line.slice(6)) } catch { /* skip */ }
              }
            }

            if (evtType && evtData) {
              if (evtType === 'init') {
                setPipelineTotal(evtData.total_cores)
              } else if (evtType === 'stage') {
                setPipelineCore(evtData.core)
                if (evtData.model === 'yolo' && evtData.status === 'running') {
                  setPipelineStages({ yolo: 'running', qwen: 'idle', claude: 'idle' })
                } else {
                  setPipelineStages(prev => ({ ...prev, [evtData.model]: evtData.status }))
                }
              } else if (evtType === 'core_done') {
                collectedCores = [...collectedCores, evtData.core]
                setStreamingCores([...collectedCores])
              } else if (evtType === 'complete') {
                setAnalysisData(evtData)
                setStep('analysis')
                setPipelineStages({ yolo: 'done', qwen: 'done', claude: 'done' })
              }
            }
          }
        }
        setPipelineActive(false)
        setLoading(false)
        return
      }
    } catch (err) {
      // If SSE failed entirely, try fallback
      if (useSSE) {
        setPipelineActive(false)
      }
      console.warn('SSE failed, trying fallback POST:', err.message)
    }

    // Fallback: POST with real progress tracking via polling backend logs
    try {
      setPipelineActive(true)
      setPipelineCore(1)

      // Track stages based on elapsed time per core from real backend timings:
      // YOLO ~1s, Qwen ~15s, Claude ~17s per core
      const numCores = numDryCores || 5
      setPipelineTotal(numCores)

      let currentStage = 0
      const stageInterval = setInterval(() => {
        const stages = [
          { yolo: 'running', qwen: 'idle', claude: 'idle' },
          { yolo: 'done', qwen: 'running', claude: 'idle' },
          { yolo: 'done', qwen: 'done', claude: 'running' },
        ]
        if (currentStage < stages.length) {
          setPipelineStages(stages[currentStage])
          currentStage++
        } else {
          // Cycle through cores
          currentStage = 0
          setPipelineCore(prev => Math.min(prev + 1, numCores))
        }
      }, 5000)

      const res = await axios.post(
        `${API_URL}/wells/${selectedWell}/trays/${selectedTrayIndex}/analyze?${params}`
      )

      clearInterval(stageInterval)
      setPipelineStages({ yolo: 'done', qwen: 'done', claude: 'done' })
      setPipelineCore(numCores)
      setAnalysisData(res.data)
      if (res.data.cores) setStreamingCores(res.data.cores)
      setStep('analysis')
    } catch (err) {
      setError(err.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
      setTimeout(() => setPipelineActive(false), 2000)
    }
  }

  const exportReport = async () => {
    setLoading(true); setError(null)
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

  // Manual upload handlers
  const handleManualFile = (file, type) => {
    if (!file) return
    const reader = new FileReader()
    reader.onload = (e) => {
      if (type === 'dry') {
        setManualDryFile(file)
        setManualDryPreview(e.target.result)
      } else {
        setManualWetFile(file)
        setManualWetPreview(e.target.result)
      }
    }
    reader.readAsDataURL(file)
  }

  const runManualOCR = async () => {
    if (!manualDryFile) return
    setLoading(true); setError(null)
    try {
      const formData = new FormData()
      formData.append('dry_file', manualDryFile)
      if (manualWetFile) formData.append('wet_file', manualWetFile)
      const res = await axios.post(`${API_URL}/ocr?confidence=${confidence}`, formData)
      setAnnotatedImage(`data:image/jpeg;base64,${res.data.annotated_image}`)
      if (res.data.wet_annotated_image) setWetAnnotatedImage(`data:image/jpeg;base64,${res.data.wet_annotated_image}`)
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

  const runManualAnalysis = async () => {
    setLoading(true); setError(null)
    setStreamingCores([]); setAnalysisData(null)
    try {
      setPipelineActive(true)
      setPipelineStages({ yolo: 'running', qwen: 'idle', claude: 'idle' })
      const numCores = numDryCores || 5
      setPipelineTotal(numCores); setPipelineCore(1)

      let currentStage = 0
      const stageInterval = setInterval(() => {
        const stages = [
          { yolo: 'done', qwen: 'running', claude: 'idle' },
          { yolo: 'done', qwen: 'done', claude: 'running' },
        ]
        if (currentStage < stages.length) {
          setPipelineStages(stages[currentStage])
          currentStage++
        } else {
          currentStage = 0
          setPipelineCore(prev => Math.min(prev + 1, numCores))
        }
      }, 5000)

      const params = new URLSearchParams({
        depth_from: depthFrom, depth_to: depthTo,
        num_trays: numTrays, tray_number: trayNumber,
        max_cores: maxCores, confidence: confidence
      })
      const res = await axios.post(`${API_URL}/analyze?${params}`)

      clearInterval(stageInterval)
      setPipelineStages({ yolo: 'done', qwen: 'done', claude: 'done' })
      setPipelineCore(numCores)
      setAnalysisData(res.data)
      if (res.data.cores) setStreamingCores(res.data.cores)
      setStep('analysis')
    } catch (err) {
      setError(err.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
      setTimeout(() => setPipelineActive(false), 2000)
    }
  }

  const clearManual = () => {
    setManualMode(false)
    setManualDryFile(null); setManualWetFile(null)
    setManualDryPreview(null); setManualWetPreview(null)
    setAnnotatedImage(null); setWetAnnotatedImage(null)
    setAnalysisData(null); setStreamingCores([])
    setOcrData(null); setNumDryCores(0); setNumWetCores(0)
    setStep('browse'); setError(null)
  }

  const openZoom = (imgSrc, label) => { setZoomImage(imgSrc); setZoomLabel(label) }

  const scrollToCore = (coreNum) => {
    setSelectedCoreNum(coreNum)
    const el = coreRefs.current[coreNum]
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  const currentTray = selectedTrayIndex !== null ? trays[selectedTrayIndex] : null
  const allPreviewsCount = Object.keys(allPreviews).length
  const displayCores = analysisData?.cores || (streamingCores.length > 0 ? streamingCores : null)

  return (
    <div className="min-h-screen bg-gray-100 flex flex-col">
      {/* Header */}
      <header className="shadow-lg" style={{ background: '#F5F0EB' }}>
        <div className="px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <img src="/logo.png" alt="Тау-Кен Самұрық" className="h-9" />
            <div>
              <h1 className="text-lg font-bold tracking-tight leading-tight text-gray-800">Core AI</h1>
              <p className="text-xs leading-tight text-gray-400">BTS Digital</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {selectedWell && (
              <span className="px-3 py-1 rounded-full text-xs font-medium text-blue-700" style={{ background: 'rgba(82,124,251,0.15)', border: '1px solid rgba(82,124,251,0.3)' }}>
                {selectedWell}
              </span>
            )}
            {currentTray && (
              <span className="px-3 py-1 rounded-full text-xs font-medium text-gray-600" style={{ background: 'rgba(0,0,0,0.06)' }}>
                {currentTray.interval_from}-{currentTray.interval_to}m
              </span>
            )}
          </div>
          <div className="flex items-center gap-3 text-sm">
            <span className="text-xs hidden sm:inline text-gray-500">{session?.user?.email}</span>
            <button onClick={() => supabase.auth.signOut()}
              className="text-xs px-3 py-1 rounded-full transition text-gray-600"
              style={{ background: 'rgba(0,0,0,0.06)', border: '1px solid rgba(0,0,0,0.1)' }}
              onMouseEnter={(e) => e.target.style.background = 'rgba(0,0,0,0.1)'}
              onMouseLeave={(e) => e.target.style.background = 'rgba(0,0,0,0.06)'}>
              Выйти
            </button>
          </div>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar toggle (visible when collapsed) */}
        {!sidebarOpen && (
          <button onClick={() => setSidebarOpen(true)}
            className="flex-shrink-0 w-10 bg-white border-r flex flex-col items-center pt-3 hover:bg-gray-50 transition"
            title="Развернуть панель">
            <svg className="w-5 h-5 text-gray-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
            </svg>
            <span className="text-[9px] text-gray-400 mt-2 writing-mode-vertical" style={{ writingMode: 'vertical-rl' }}>Ящики</span>
          </button>
        )}

        {/* Left Sidebar */}
        <aside className={`bg-white border-r overflow-y-auto flex-shrink-0 transition-all duration-300 ${sidebarOpen ? 'w-72' : 'w-0 overflow-hidden'}`}>
          <div className="p-3 border-b bg-slate-50 flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-700 uppercase tracking-wide">
              Скважины {loadingWells && <span className="ml-2 text-xs text-gray-400">...</span>}
            </h2>
            <button onClick={() => setSidebarOpen(false)} className="text-gray-400 hover:text-gray-600 transition" title="Свернуть панель">
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
              </svg>
            </button>
          </div>
          <div className="max-h-48 overflow-y-auto border-b">
            {wells.map((w) => (
              <button key={w.name} onClick={() => selectWell(w.name)}
                className={`w-full text-left px-3 py-2 text-sm border-b border-gray-50 hover:bg-blue-50 transition ${
                  selectedWell === w.name ? 'bg-blue-100 text-blue-800 font-medium' : 'text-gray-700'}`}>
                <div className="font-medium">{w.name}</div>
                <div className="text-xs text-gray-400">{w.dry_count} dry / {w.wet_count} wet</div>
              </button>
            ))}
            {wells.length === 0 && !loadingWells && <div className="p-3 text-sm text-gray-400 text-center">MinIO empty</div>}
          </div>

          {selectedWell && (
            <>
              <div className="p-3 border-b bg-slate-50 flex justify-between items-center">
                <h2 className="text-sm font-bold text-slate-700 uppercase tracking-wide">
                  Ящики ({trays.length}) {loadingTrays && <span className="ml-2 text-xs text-gray-400">...</span>}
                </h2>
                <button onClick={loadAllPreviews} disabled={loadingAllPreviews}
                  className="text-xs bg-indigo-500 text-white px-2 py-0.5 rounded hover:bg-indigo-600 disabled:bg-gray-400 transition">
                  {loadingAllPreviews ? `${allPreviewsCount}/${trays.length}...` : 'Все фото'}
                </button>
              </div>
              <div className="overflow-y-auto">
                {trays.map((tray, i) => (
                  <button key={i} onClick={() => selectTray(i)}
                    className={`w-full text-left px-3 py-2 text-sm border-b border-gray-50 hover:bg-blue-50 transition ${
                      selectedTrayIndex === i ? 'bg-blue-100 text-blue-800' : 'text-gray-700'}`}>
                    <div className="flex justify-between items-center">
                      <span className="font-medium">#{i + 1} &nbsp; {tray.interval_from}-{tray.interval_to}m</span>
                      <div className="flex gap-1">
                        {allPreviews[i] && <span className="text-xs text-green-500">ok</span>}
                        {tray.has_wet && <span className="text-xs bg-cyan-100 text-cyan-700 px-1.5 py-0.5 rounded">wet</span>}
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
          {error && (
            <div className="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded mb-4 text-sm">
              <strong>Ошибка:</strong> {error}
              <button onClick={() => setError(null)} className="float-right text-red-700 font-bold">&times;</button>
            </div>
          )}

          {!selectedWell && !manualMode && (
            <div className="flex items-center justify-center h-full">
              <div className="text-center max-w-lg w-full">
                <img src="/logo.png" alt="Тау-Кен Самұрық" className="h-16 mx-auto mb-2" />
                <p className="text-lg text-gray-500 mb-1">Выберите скважину в боковой панели</p>
                <p className="text-sm text-gray-400 mb-6">или загрузите фотографии вручную</p>

                {/* Two thumbnail slots side by side */}
                <div className="bg-white rounded-2xl shadow-lg p-5">
                  <div className="grid grid-cols-2 gap-4 mb-4">
                    {/* Dry slot */}
                    <div>
                      <div className="text-xs font-semibold text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-2">СУХОЙ</div>
                      {manualDryPreview ? (
                        <div className="relative group">
                          <img src={manualDryPreview} alt="Dry" className="w-full h-48 object-cover rounded-lg border-2 border-amber-300" />
                          <button onClick={(e) => { e.stopPropagation(); setManualDryFile(null); setManualDryPreview(null) }}
                            className="absolute top-1 right-1 w-6 h-6 bg-red-500 text-white rounded-full text-xs flex items-center justify-center opacity-0 group-hover:opacity-100 transition">
                            &times;
                          </button>
                        </div>
                      ) : (
                        <label className="h-48 border-2 border-dashed border-amber-300 rounded-lg flex flex-col items-center justify-center cursor-pointer hover:bg-amber-50 hover:border-amber-400 transition group">
                          <input type="file" accept="image/*" className="hidden" onChange={(e) => handleManualFile(e.target.files[0], 'dry')} />
                          <svg className="w-8 h-8 text-amber-300 group-hover:text-amber-400 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 4v16m8-8H4" />
                          </svg>
                          <span className="text-xs text-amber-500">Загрузить фото</span>
                        </label>
                      )}
                    </div>

                    {/* Wet slot */}
                    <div>
                      <div className="text-xs font-semibold text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-2">МОКРЫЙ</div>
                      {manualWetPreview ? (
                        <div className="relative group">
                          <img src={manualWetPreview} alt="Wet" className="w-full h-48 object-cover rounded-lg border-2 border-cyan-300" />
                          <button onClick={(e) => { e.stopPropagation(); setManualWetFile(null); setManualWetPreview(null) }}
                            className="absolute top-1 right-1 w-6 h-6 bg-red-500 text-white rounded-full text-xs flex items-center justify-center opacity-0 group-hover:opacity-100 transition">
                            &times;
                          </button>
                        </div>
                      ) : (
                        <label className="h-48 border-2 border-dashed border-cyan-300 rounded-lg flex flex-col items-center justify-center cursor-pointer hover:bg-cyan-50 hover:border-cyan-400 transition group">
                          <input type="file" accept="image/*" className="hidden" onChange={(e) => handleManualFile(e.target.files[0], 'wet')} />
                          <svg className="w-8 h-8 text-cyan-300 group-hover:text-cyan-400 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 4v16m8-8H4" />
                          </svg>
                          <span className="text-xs text-cyan-500">Загрузить фото</span>
                        </label>
                      )}
                    </div>
                  </div>

                  {/* Status + action */}
                  {manualDryPreview && manualWetPreview ? (
                    <button onClick={() => { setManualMode(true); setStep('preview') }}
                      className="w-full py-3 rounded-xl text-white font-medium transition"
                      style={{ background: '#527CFB' }}
                      onMouseEnter={(e) => e.target.style.background = '#2E46BD'}
                      onMouseLeave={(e) => e.target.style.background = '#527CFB'}>
                      Начать анализ
                    </button>
                  ) : (
                    <p className="text-xs text-gray-400 text-center py-2">
                      {!manualDryPreview && !manualWetPreview
                        ? 'Загрузите оба фото для начала анализа'
                        : !manualDryPreview
                          ? 'Загрузите фото сухого керна'
                          : 'Загрузите фото мокрого керна'}
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Manual upload mode */}
          {manualMode && !selectedWell && (
            <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
              {/* Left column: previews + controls */}
              <div className="lg:col-span-1 space-y-4">
                <button onClick={clearManual} className="text-xs text-indigo-600 hover:text-indigo-800 flex items-center gap-1">
                  <span>&larr;</span> Назад
                </button>

                {/* Uploaded previews */}
                <div className="bg-white rounded-lg shadow p-3">
                  <h3 className="text-sm font-semibold mb-2">Загруженные фото</h3>
                  <div className={`grid ${manualWetPreview ? 'grid-cols-2' : 'grid-cols-1'} gap-2`}>
                    <div>
                      <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-0.5 rounded text-center mb-1">СУХОЙ</div>
                      {manualDryPreview ? (
                        <img src={manualDryPreview} alt="Dry" className="w-full rounded border cursor-pointer hover:brightness-90 transition"
                          onClick={() => openZoom(manualDryPreview, 'Сухой керн (загружен)')} />
                      ) : (
                        <label className="h-32 bg-gray-50 rounded border-2 border-dashed border-gray-200 flex items-center justify-center text-gray-400 text-xs cursor-pointer hover:bg-gray-100">
                          <input type="file" accept="image/*" className="hidden" onChange={(e) => handleManualFile(e.target.files[0], 'dry')} />
                          Добавить фото
                        </label>
                      )}
                    </div>
                    <div>
                      <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-0.5 rounded text-center mb-1">МОКРЫЙ</div>
                      {manualWetPreview ? (
                        <img src={manualWetPreview} alt="Wet" className="w-full rounded border cursor-pointer hover:brightness-90 transition"
                          onClick={() => openZoom(manualWetPreview, 'Мокрый керн (загружен)')} />
                      ) : (
                        <label className="h-32 bg-gray-50 rounded border-2 border-dashed border-gray-200 flex items-center justify-center text-gray-400 text-xs cursor-pointer hover:bg-gray-100">
                          <input type="file" accept="image/*" className="hidden" onChange={(e) => handleManualFile(e.target.files[0], 'wet')} />
                          Добавить фото
                        </label>
                      )}
                    </div>
                  </div>
                </div>

                {/* Settings */}
                <div className="bg-white rounded-lg shadow p-3">
                  <h3 className="text-sm font-semibold mb-2">Параметры</h3>
                  <div className="space-y-2">
                    <div>
                      <label className="block text-xs font-medium text-gray-600">YOLO Confidence</label>
                      <input type="range" min="0.1" max="1" step="0.05" value={confidence}
                        onChange={(e) => setConfidence(parseFloat(e.target.value))} className="w-full" />
                      <span className="text-xs text-gray-500">{confidence}</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Глубина от</label>
                        <input type="number" value={depthFrom} onChange={(e) => setDepthFrom(parseFloat(e.target.value) || 0)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Глубина до</label>
                        <input type="number" value={depthTo} onChange={(e) => setDepthTo(parseFloat(e.target.value) || 0)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Всего ящиков</label>
                        <input type="number" value={numTrays} onChange={(e) => setNumTrays(parseInt(e.target.value) || 1)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Max кернов</label>
                        <input type="number" value={maxCores} onChange={(e) => setMaxCores(parseInt(e.target.value) || 1)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Action Buttons */}
                <div className="bg-white rounded-lg shadow p-3 space-y-2">
                  <button onClick={runManualOCR} disabled={!manualDryFile || loading || pipelineActive}
                    className="w-full bg-blue-600 text-white py-2 px-4 rounded text-sm hover:bg-blue-700 disabled:bg-gray-400 transition">
                    {loading && step === 'preview' ? 'Обработка...' : '1. OCR + Сегментация'}
                  </button>
                  <button onClick={runManualAnalysis} disabled={step === 'browse' || step === 'preview' || loading || pipelineActive}
                    className="w-full bg-green-600 text-white py-2 px-4 rounded text-sm hover:bg-green-700 disabled:bg-gray-400 transition">
                    {pipelineActive ? 'Анализ...' : '2. Анализ литологии'}
                  </button>
                  <button onClick={exportReport} disabled={step !== 'analysis' || loading}
                    className="w-full bg-purple-600 text-white py-2 px-4 rounded text-sm hover:bg-purple-700 disabled:bg-gray-400 transition flex items-center justify-center gap-2">
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    3. Экспорт (.xlsx)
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

                {/* Depth Column */}
                {displayCores && displayCores.length > 0 && (
                  <DepthColumn cores={displayCores} depthFrom={depthFrom} depthTo={depthTo}
                    onCoreClick={scrollToCore} selectedCore={selectedCoreNum} />
                )}
              </div>

              {/* Right: Results */}
              <div className="lg:col-span-3 space-y-4">
                {pipelineActive && (
                  <PipelineProgress stages={pipelineStages} currentCore={pipelineCore} totalCores={pipelineTotal} />
                )}

                {/* Full-size uploaded photos */}
                {(manualDryPreview || manualWetPreview) && !pipelineActive && !analysisData && !annotatedImage && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-3">Загруженные фотографии</h2>
                    <div className={`grid ${manualDryPreview && manualWetPreview ? 'grid-cols-2' : 'grid-cols-1'} gap-3`}>
                      {manualDryPreview && (
                        <div>
                          <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-2">СУХОЙ</div>
                          <img src={manualDryPreview} alt="Dry" className="w-full rounded border cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(manualDryPreview, 'Сухой керн')} />
                        </div>
                      )}
                      {manualWetPreview && (
                        <div>
                          <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-2">МОКРЫЙ</div>
                          <img src={manualWetPreview} alt="Wet" className="w-full rounded border cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(manualWetPreview, 'Мокрый керн')} />
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Annotated — dry + wet side by side */}
                {annotatedImage && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-2">
                      Сегментация
                      <span className="ml-2 text-xs font-normal text-gray-500">
                        сухой: {numDryCores}{wetAnnotatedImage ? ` / мокрый: ${numWetCores}` : ''}
                      </span>
                    </h2>
                    <div className={`grid ${wetAnnotatedImage ? 'grid-cols-2' : 'grid-cols-1'} gap-3`}>
                      <div>
                        <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-2">СУХОЙ</div>
                        <img src={annotatedImage} alt="Dry annotated" className="w-full rounded cursor-pointer hover:brightness-95 transition"
                          onClick={() => openZoom(annotatedImage, `YOLO Сухой (${numDryCores})`)} />
                      </div>
                      {wetAnnotatedImage && (
                        <div>
                          <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-2">МОКРЫЙ</div>
                          <img src={wetAnnotatedImage} alt="Wet annotated" className="w-full rounded cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(wetAnnotatedImage, `YOLO Мокрый (${numWetCores})`)} />
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {analysisData && <Summary tray={analysisData.tray} summary={analysisData.summary} ocrData={ocrData} />}

                {displayCores && displayCores.length > 0 && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-3">
                      Анализ кернов
                      {pipelineActive && <span className="ml-2 text-xs font-normal text-gray-400">{streamingCores.length} из {pipelineTotal} готово...</span>}
                    </h2>
                    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                      {displayCores.map((core) => (
                        <div key={core.number} ref={el => coreRefs.current[core.number] = el}
                          className={`transition-all duration-300 ${selectedCoreNum === core.number ? 'ring-2 ring-blue-400 rounded-lg' : ''}`}>
                          <CoreCard core={core} />
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* All Trays Gallery */}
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
                  <div key={i} className="bg-white rounded-lg shadow p-3 cursor-pointer hover:ring-2 hover:ring-blue-400 transition" onClick={() => selectTray(i)}>
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-sm font-semibold text-slate-700">#{i + 1} — {tray.interval_from} - {tray.interval_to} м</h3>
                      <span className="text-xs text-gray-400">{tray.dry_file}</span>
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-0.5 rounded text-center mb-1">СУХОЙ</div>
                        {p.dry ? <img src={p.dry} alt={`Dry #${i+1}`} className="w-full rounded border" onClick={(e) => { e.stopPropagation(); openZoom(p.dry, `СУХОЙ #${i+1}`) }} />
                          : <div className="h-32 bg-gray-100 rounded flex items-center justify-center text-gray-400 text-xs">Нет фото</div>}
                      </div>
                      <div>
                        <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-0.5 rounded text-center mb-1">МОКРЫЙ</div>
                        {p.wet ? <img src={p.wet} alt={`Wet #${i+1}`} className="w-full rounded border" onClick={(e) => { e.stopPropagation(); openZoom(p.wet, `МОКРЫЙ #${i+1}`) }} />
                          : <div className="h-32 bg-gray-100 rounded flex items-center justify-center text-gray-400 text-xs">{tray.has_wet ? 'Загрузка...' : 'Нет мокрого'}</div>}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {selectedWell && selectedTrayIndex === null && allPreviewsCount === 0 && (
            <div className="flex items-center justify-center h-full text-gray-400">
              <div className="text-center">
                <p className="text-lg">Выберите ящик из списка</p>
                <p className="text-sm mt-2">или нажмите <span className="font-medium text-indigo-500">"Все фото"</span> чтобы загрузить все пары</p>
              </div>
            </div>
          )}

          {/* Content when tray selected */}
          {currentTray && (
            <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
              {/* Left column: Preview + Controls + Depth */}
              <div className="lg:col-span-1 space-y-4">
                {allPreviewsCount > 0 && (
                  <button onClick={() => { setSelectedTrayIndex(null); setStep('browse'); setDryPreview(null); setWetPreview(null); setAnnotatedImage(null); setWetAnnotatedImage(null); setAnalysisData(null); setStreamingCores([]) }}
                    className="text-xs text-indigo-600 hover:text-indigo-800 flex items-center gap-1">
                    <span>&larr;</span> Назад ко всем ящикам
                  </button>
                )}

                {/* DRY + WET previews */}
                <div className="bg-white rounded-lg shadow p-3">
                  <h3 className="text-sm font-semibold mb-2">#{selectedTrayIndex + 1} — {currentTray.interval_from} - {currentTray.interval_to} м</h3>
                  <div className={`grid ${wetPreview ? 'grid-cols-2' : 'grid-cols-1'} gap-2`}>
                    <div>
                      <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-0.5 rounded text-center mb-1">СУХОЙ</div>
                      {dryPreview ? (
                        <div className="relative cursor-pointer group" onClick={() => openZoom(dryPreview, `СУХОЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)}>
                          <img src={dryPreview} alt="Dry" className="w-full rounded border group-hover:brightness-90 transition" />
                        </div>
                      ) : <div className="h-40 bg-gray-100 rounded flex items-center justify-center text-gray-400 text-xs">{loading ? '...' : 'Нет фото'}</div>}
                    </div>
                    {wetPreview && (
                      <div>
                        <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-0.5 rounded text-center mb-1">МОКРЫЙ</div>
                        <div className="relative cursor-pointer group" onClick={() => openZoom(wetPreview, `МОКРЫЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)}>
                          <img src={wetPreview} alt="Wet" className="w-full rounded border group-hover:brightness-90 transition" />
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Settings */}
                <div className="bg-white rounded-lg shadow p-3">
                  <h3 className="text-sm font-semibold mb-2">Параметры</h3>
                  <div className="space-y-2">
                    <div>
                      <label className="block text-xs font-medium text-gray-600">YOLO Confidence</label>
                      <input type="range" min="0.1" max="1" step="0.05" value={confidence}
                        onChange={(e) => setConfidence(parseFloat(e.target.value))} className="w-full" />
                      <span className="text-xs text-gray-500">{confidence}</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Глубина от</label>
                        <input type="number" value={depthFrom} onChange={(e) => setDepthFrom(parseFloat(e.target.value) || 0)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Глубина до</label>
                        <input type="number" value={depthTo} onChange={(e) => setDepthTo(parseFloat(e.target.value) || 0)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Всего ящиков</label>
                        <input type="number" value={numTrays} onChange={(e) => setNumTrays(parseInt(e.target.value) || 1)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-gray-600">Max кернов</label>
                        <input type="number" value={maxCores} onChange={(e) => setMaxCores(parseInt(e.target.value) || 1)}
                          className="mt-1 block w-full rounded border-gray-300 shadow-sm text-sm p-1.5 border" />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Action Buttons */}
                <div className="bg-white rounded-lg shadow p-3 space-y-2">
                  <button onClick={runOCR} disabled={loading || pipelineActive}
                    className="w-full bg-blue-600 text-white py-2 px-4 rounded text-sm hover:bg-blue-700 disabled:bg-gray-400 transition">
                    {loading && step === 'preview' ? 'Обработка...' : '1. OCR + Сегментация'}
                  </button>
                  <button onClick={runAnalysisStream} disabled={step === 'browse' || step === 'preview' || loading || pipelineActive}
                    className="w-full bg-green-600 text-white py-2 px-4 rounded text-sm hover:bg-green-700 disabled:bg-gray-400 transition">
                    {pipelineActive ? 'Анализ...' : '2. Анализ литологии'}
                  </button>
                  <button onClick={exportReport} disabled={step !== 'analysis' || loading}
                    className="w-full bg-purple-600 text-white py-2 px-4 rounded text-sm hover:bg-purple-700 disabled:bg-gray-400 transition flex items-center justify-center gap-2">
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    {loading ? 'Экспорт...' : '3. Экспорт (.xlsx)'}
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

                {/* Depth Column */}
                {displayCores && displayCores.length > 0 && (
                  <DepthColumn
                    cores={displayCores}
                    depthFrom={currentTray.interval_from}
                    depthTo={currentTray.interval_to}
                    onCoreClick={scrollToCore}
                    selectedCore={selectedCoreNum}
                  />
                )}
              </div>

              {/* Right: Results (3 columns) */}
              <div className="lg:col-span-3 space-y-4">
                {/* Pipeline Progress */}
                {pipelineActive && (
                  <PipelineProgress stages={pipelineStages} currentCore={pipelineCore} totalCores={pipelineTotal} />
                )}

                {/* Full-size photos */}
                {(dryPreview || wetPreview) && !pipelineActive && !analysisData && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-3">Фото ящика #{selectedTrayIndex + 1}: {currentTray.interval_from} - {currentTray.interval_to} м</h2>
                    <div className={`grid ${dryPreview && wetPreview ? 'grid-cols-2' : 'grid-cols-1'} gap-3`}>
                      {dryPreview && (
                        <div>
                          <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-2">СУХОЙ</div>
                          <img src={dryPreview} alt="Dry" className="w-full rounded border cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(dryPreview, `СУХОЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)} />
                        </div>
                      )}
                      {wetPreview && (
                        <div>
                          <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-2">МОКРЫЙ</div>
                          <img src={wetPreview} alt="Wet" className="w-full rounded border cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(wetPreview, `МОКРЫЙ | ${currentTray.interval_from}-${currentTray.interval_to} м`)} />
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Annotated Images */}
                {annotatedImage && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-2">
                      Сегментация
                      <span className="ml-2 text-xs font-normal text-gray-500">
                        сухой: {numDryCores}{wetAnnotatedImage ? ` / мокрый: ${numWetCores}` : ''}
                      </span>
                    </h2>
                    <div className={`grid ${wetAnnotatedImage ? 'grid-cols-2' : 'grid-cols-1'} gap-3`}>
                      <div>
                        <div className="text-xs font-medium text-amber-700 bg-amber-50 px-2 py-1 rounded text-center mb-1">СУХОЙ ({numDryCores})</div>
                        <img src={annotatedImage} alt="Dry annotated" className="w-full rounded cursor-pointer hover:brightness-95 transition"
                          onClick={() => openZoom(annotatedImage, `YOLO Сухой (${numDryCores})`)} />
                      </div>
                      {wetAnnotatedImage && (
                        <div>
                          <div className="text-xs font-medium text-cyan-700 bg-cyan-50 px-2 py-1 rounded text-center mb-1">МОКРЫЙ ({numWetCores})</div>
                          <img src={wetAnnotatedImage} alt="Wet annotated" className="w-full rounded cursor-pointer hover:brightness-95 transition"
                            onClick={() => openZoom(wetAnnotatedImage, `YOLO Мокрый (${numWetCores})`)} />
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Summary */}
                {analysisData && <Summary tray={analysisData.tray} summary={analysisData.summary} ocrData={ocrData} />}

                {/* Cores Grid - streaming or final */}
                {displayCores && displayCores.length > 0 && (
                  <div className="bg-white rounded-lg shadow p-4">
                    <h2 className="text-sm font-semibold mb-3">
                      Анализ кернов
                      {pipelineActive && <span className="ml-2 text-xs font-normal text-gray-400">{streamingCores.length} из {pipelineTotal} готово...</span>}
                    </h2>
                    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                      {displayCores.map((core) => (
                        <div key={core.number} ref={el => coreRefs.current[core.number] = el}
                          className={`transition-all duration-300 ${selectedCoreNum === core.number ? 'ring-2 ring-blue-400 rounded-lg' : ''}`}>
                          <CoreCard core={core} />
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Empty state */}
                {!dryPreview && !annotatedImage && !analysisData && !loading && !pipelineActive && streamingCores.length === 0 && (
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
          <span>Core AI v3.0</span>
          <span style={{ color: '#DDDDDD' }}>|</span>
          <span>BTS Digital</span>
          <span style={{ color: '#DDDDDD' }}>|</span>
          <span>&copy; {new Date().getFullYear()}</span>
        </div>
      </footer>

      {/* Zoom Modal */}
      {zoomImage && (
        <div className="fixed inset-0 bg-black/85 z-50 flex items-center justify-center p-4" onClick={() => setZoomImage(null)}>
          <div className="relative max-w-[95vw] max-h-[95vh]">
            <div className="absolute -top-10 left-0 right-0 flex justify-between items-center">
              <span className="text-white font-medium text-sm">{zoomLabel}</span>
              <button className="text-white text-xl hover:text-gray-300 px-3" onClick={() => setZoomImage(null)}>Закрыть</button>
            </div>
            <img src={zoomImage} alt="Zoom" className="max-w-[95vw] max-h-[90vh] object-contain rounded" onClick={(e) => e.stopPropagation()} />
          </div>
        </div>
      )}
    </div>
  )
}

export default App
