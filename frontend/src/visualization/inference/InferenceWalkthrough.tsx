import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import {
  BLOCK_COUNT,
  evaluation,
  EXAMPLE_PROMPT,
  HEADS,
  MODEL_WIDTH,
  parameterCount,
  traceInference,
  VOCABULARY,
  type ChannelTensor,
} from '../../engine/inference/tinyRecall'
import { getWalkthroughSteps, type WalkthroughStep } from '../../engine/semantic/tensorScene'
import type { DetailPreset, DiagramLayout, SemanticNode } from '../../engine/semantic/types'
import type { ArchSpec } from '../../engine/spec'
import { fmtNum, fmtParams } from '../../shared/model-metadata/types'
import {
  DEFAULT_FLOW_PROMPT,
  buildFlowTimeline,
  buildVisionPatches,
  findFlowStageIndexForNode,
  tokenizeEffectivePrompt,
  type FlowStage,
} from '../../engine/semantic/flowSimulation'
import { narrateStage } from '../diagram/scene3dNarration'
import TensorVolume from './TensorVolume'
import './inference.css'

const Scene3DCanvas = lazy(() => import('../diagram/Scene3DCanvas'))

interface TourChapter {
  title: string
  items: Array<{ index: number; stage: FlowStage; headline: string }>
}

function Tour3D({
  spec,
  layout,
  timeline,
  chapters,
  index,
  playing,
  speed,
  focusTick,
  selectedLayer,
  selectedVisionLayer,
  onSelect,
}: {
  spec: ArchSpec
  layout: DiagramLayout
  timeline: FlowStage[]
  chapters: TourChapter[]
  index: number
  playing: boolean
  speed: number
  focusTick: number
  selectedLayer: number
  selectedVisionLayer: number
  onSelect: (index: number) => void
}) {
  const tokens = useMemo(() => tokenizeEffectivePrompt(DEFAULT_FLOW_PROMPT, spec), [spec])
  const grid = useMemo(() => (spec.vision ? buildVisionPatches(spec) : null), [spec])
  const activeRef = useRef<HTMLButtonElement | null>(null)
  useEffect(() => {
    const el = activeRef.current
    if (el && typeof el.scrollIntoView === 'function') el.scrollIntoView({ block: 'nearest' })
  }, [index])
  return (
    <div className="tour3d">
      <nav className="tour3d-chapters" aria-label="Forward pass steps">
        {chapters.map(ch => (
          <div key={`${ch.title}-${ch.items[0]?.index}`} className="tour3d-chapter">
            <div className="tour3d-chapter-title">{ch.title}</div>
            {ch.items.map(item => (
              <button
                type="button"
                key={item.index}
                ref={item.index === index ? activeRef : undefined}
                aria-current={item.index === index ? 'step' : undefined}
                className={item.index < index ? 'is-done' : undefined}
                onClick={() => onSelect(item.index)}
              >
                <span>{item.index + 1}</span>
                <div>
                  <strong>{item.headline}</strong>
                  <small>{item.stage.title}</small>
                </div>
              </button>
            ))}
          </div>
        ))}
      </nav>
      <div className="tour3d-stage">
        <Suspense
          fallback={
            <div className="loading" role="status">
              <div className="spinner" />
              <p>Loading 3D tensor scene...</p>
            </div>
          }
        >
          <Scene3DCanvas
            layout={layout}
            spec={spec}
            preset={3}
            selectedLayer={selectedLayer}
            selectedVisionLayer={selectedVisionLayer}
            selectedNodeId={null}
            onSelectNode={id => {
              const i = findFlowStageIndexForNode(timeline, id)
              if (i >= 0) onSelect(i)
            }}
            flowTimeline={timeline}
            flowTokens={tokens}
            visionGrid={grid}
            activeStageIndex={index}
            isPlaying={playing}
            followCamera
            playbackSpeed={speed}
            focusTrigger={focusTick}
          />
        </Suspense>
      </div>
    </div>
  )
}

export interface InferenceWalkthroughProps {
  onClose: () => void
  spec?: ArchSpec | null
  tree?: SemanticNode | null
  layout?: DiagramLayout | null
  preset?: DetailPreset
  selectedLayer?: number
  selectedVisionLayer?: number
  initialTab?: 'tour' | 'live'
}

function TensorTable({ tensor, position }: { tensor: ChannelTensor; position: number }) {
  const { values, rowLabels, columnLabels, probability } = tensor
  if (!values || values.length === 0 || !values[0] || values[0].length === 0) {
    return <p className="inference-volume-empty">No tensor values available.</p>
  }
  const max = Math.max(1e-9, ...values.flat().filter(Number.isFinite).map(Math.abs))
  const columns = values[0].map((_, i) => columnLabels?.[i] ?? String(i))
  return (
    <div className="inference-matrix-scroll" tabIndex={0} aria-label="Scrollable tensor values">
      <table className="inference-matrix">
        <caption>
          {tensor.name} · {values.length} × {columns.length}
        </caption>
        <thead>
          <tr>
            <th scope="col">Position</th>
            {columns.map(column => (
              <th key={column} scope="col">
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((row, i) => (
            <tr key={i} className={i === position ? 'inference-selected-row' : ''}>
              <th scope="row">{rowLabels?.[i] ?? i}</th>
              {row.map((n, j) => {
                const intensity = Math.abs(n) / (probability ? 1 : max)
                const finite = Number.isFinite(n)
                const color = n < 0 ? '171, 86, 43' : '25, 112, 135'
                return (
                  <td
                    key={j}
                    className={finite ? undefined : 'inference-masked-cell'}
                    title={finite ? String(n) : 'Masked: negative infinity'}
                    style={finite ? { backgroundColor: `rgba(${color}, ${intensity * 0.28})` } : undefined}
                  >
                    {!finite ? '−∞' : tensor.name === 'IDs' ? n : n.toFixed(3)}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function TourTab({
  spec,
  steps,
  tourIndex,
  onSelectStep,
  animateSlice,
  onToggleAnimateSlice,
}: {
  spec: ArchSpec | null | undefined
  steps: WalkthroughStep[]
  tourIndex: number
  onSelectStep: (index: number) => void
  animateSlice: boolean
  onToggleAnimateSlice: (next: boolean) => void
}) {
  if (!spec || steps.length === 0) {
    return (
      <div className="tour-empty-state">
        <h3>No Hugging Face model loaded</h3>
        <p>
          Open any LLM, Vision encoder, or VLM in the main Diagram Workspace to walk through its exact layer-by-layer
          tensor shapes, formulas, attention masks, and verified SafeTensors weights.
        </p>
      </div>
    )
  }

  const safeIndex = Math.min(tourIndex, steps.length - 1)
  const step = steps[safeIndex]

  return (
    <div className="inference-workbench">
      <nav aria-label="Architecture tour steps" className="inference-steps">
        {steps.map((item, i) => (
          <button
            type="button"
            key={item.id}
            aria-current={i === safeIndex ? 'step' : undefined}
            onClick={() => onSelectStep(i)}
          >
            <span>{i + 1}</span>
            <div>
              <strong>{item.title}</strong>
              <small className="tour-step-phase">{item.phase}</small>
            </div>
          </button>
        ))}
      </nav>

      <section className="inference-stage" aria-labelledby="tour-step-title">
        <div className="inference-step-heading">
          <div>
            <span className="tour-phase-eyebrow">{step.phase}</span>
            <h3 id="tour-step-title">{step.title}</h3>
            <p>{step.summary}</p>
          </div>
        </div>

        <div className="tour-pill-row" aria-label="Tensor and dimension tokens">
          {step.pills.map((pill, idx) => (
            <span key={`${pill.label}-${idx}`} className={`tour-pill role-${pill.role}`}>
              {pill.label}
            </span>
          ))}
        </div>

        <div className="tour-formula-card">
          <div className="tour-shape-flow">
            <span>
              <strong>Input:</strong> <code>{step.inputShape}</code>
            </span>
            <span className="tour-flow-arrow" aria-hidden="true">
              →
            </span>
            <span>
              <strong>Output:</strong> <code>{step.outputShape}</code>
            </span>
          </div>
          <div className="tour-formula-line">
            <strong>Exact equation:</strong> <code>{step.formula}</code>
          </div>
        </div>

        <div className="tour-metrics-grid">
          <div className="tour-metric-chip">
            <small>Compute / token</small>
            <strong>{step.flopsPerToken != null ? `${fmtParams(step.flopsPerToken)} FLOPs` : '—'}</strong>
          </div>
          <div className="tour-metric-chip">
            <small>KV cache / token</small>
            <strong>
              {step.kvCacheBytesPerToken != null && step.kvCacheBytesPerToken > 0
                ? `${fmtNum(step.kvCacheBytesPerToken)} B`
                : '0 B'}
            </strong>
          </div>
          <div className="tour-metric-chip">
            <small>Metadata provenance</small>
            <strong>
              {spec.param_source === 'safetensors'
                ? 'SafeTensors Verified'
                : spec.param_source === 'partial'
                  ? 'Partial Shards'
                  : 'Config Derived'}
            </strong>
          </div>
        </div>

        {step.tensors.length > 0 && (
          <div className="tour-evidence-block">
            <h4>Checkpoint Tensor Shapes [out, in]</h4>
            <div className="tour-evidence-table-wrap">
              <table className="tour-evidence-table">
                <thead>
                  <tr>
                    <th scope="col">Tensor Key</th>
                    <th scope="col">Stored Shape</th>
                    <th scope="col">Dtype</th>
                    <th scope="col">Params</th>
                    <th scope="col">Source</th>
                  </tr>
                </thead>
                <tbody>
                  {step.tensors.map(t => (
                    <tr key={t.name}>
                      <td>
                        <code>{t.name}</code>
                      </td>
                      <td>
                        <code>{t.shape ? `[${t.shape.join(', ')}]` : '—'}</code>
                      </td>
                      <td>{t.dtype ?? '—'}</td>
                      <td>{t.numel != null ? fmtParams(t.numel) : '—'}</td>
                      <td>
                        <span className={`tour-source-badge ${t.verified ? 'is-verified' : 'is-derived'}`}>
                          {t.verified ? 'Verified' : 'Derived'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {step.previewMatrix && (
          <div className="tour-preview-wrap">
            <div className="tour-preview-caption">
              <strong>Schematic Tensor Slice · {step.previewMatrix.name}</strong>
              <span>Illustrative values structured with {spec.name.split('/').pop()}’s exact mask &amp; dims</span>
            </div>
            <TensorVolume
              tensor={step.previewMatrix}
              position={0}
              formula={step.previewMatrix.formula}
              animated={animateSlice}
              onToggleAnimated={onToggleAnimateSlice}
            />
          </div>
        )}
      </section>
    </div>
  )
}

export default function InferenceWalkthrough({
  onClose,
  spec = null,
  tree = null,
  layout = null,
  preset = 2,
  selectedLayer = 0,
  selectedVisionLayer = 0,
  initialTab,
}: InferenceWalkthroughProps) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [activeTab, setActiveTab] = useState<'tour' | 'live'>(() => initialTab ?? (spec ? 'tour' : 'live'))
  const [tourIndex, setTourIndex] = useState(0)
  const [animateSlice, setAnimateSlice] = useState(true)
  const [tourView, setTourView] = useState<'3d' | 'cards'>('3d')
  const [flowIdx, setFlowIdx] = useState(0)
  const [flowPlaying, setFlowPlaying] = useState(false)
  const [flowSpeed, setFlowSpeed] = useState(1)
  const [focusTick, setFocusTick] = useState(0)

  const [prompt, setPrompt] = useState(EXAMPLE_PROMPT)
  const [trace, setTrace] = useState(() => traceInference(EXAMPLE_PROMPT))
  const [error, setError] = useState('')
  const [stepIndex, setStepIndex] = useState(0)
  const [tensorIndex, setTensorIndex] = useState(0)
  const [showVolume, setShowVolume] = useState(false)
  const [position, setPosition] = useState(trace.tokens.length - 1)
  const step = trace.steps[stepIndex]
  const tensor = step.tensors[tensorIndex]
  const finalStep = stepIndex === trace.steps.length - 1

  const tourSteps = useMemo(() => {
    if (!spec) return []
    return getWalkthroughSteps(spec, tree, layout, preset, selectedLayer, selectedVisionLayer)
  }, [spec, tree, layout, preset, selectedLayer, selectedVisionLayer])

  useEffect(() => {
    setTourIndex(0)
  }, [spec?.name, tourSteps.length])

  const flowTimeline = useMemo(() => {
    if (!spec || !layout) return []
    try {
      return buildFlowTimeline(spec, tree, layout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 3,
        selectedLayer,
        selectedVisionLayer,
      })
    } catch {
      return []
    }
  }, [spec, tree, layout, selectedLayer, selectedVisionLayer])

  const chapters = useMemo<TourChapter[]>(() => {
    if (!spec) return []
    const tokens = tokenizeEffectivePrompt(DEFAULT_FLOW_PROMPT, spec).map(tk => tk.text)
    const out: TourChapter[] = []
    flowTimeline.forEach((stage, index) => {
      const n = narrateStage(stage, { spec, tokens, grid: null, layer: selectedLayer, visionLayer: selectedVisionLayer })
      const last = out[out.length - 1]
      if (last && last.title === n.chapter) last.items.push({ index, stage, headline: n.headline })
      else out.push({ title: n.chapter, items: [{ index, stage, headline: n.headline }] })
    })
    return out
  }, [flowTimeline, spec, selectedLayer, selectedVisionLayer])

  const has3dTour = Boolean(spec && layout && flowTimeline.length > 0)
  const show3d = has3dTour && tourView === '3d'

  useEffect(() => {
    setFlowIdx(0)
    setFlowPlaying(false)
  }, [flowTimeline.length, spec?.name])

  useEffect(() => {
    if (!show3d || !flowPlaying || flowTimeline.length <= 1) return
    const id = window.setInterval(() => {
      setFlowIdx(prev => {
        if (prev >= flowTimeline.length - 1) {
          setFlowPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, Math.max(600, Math.round(2400 / flowSpeed)))
    return () => window.clearInterval(id)
  }, [show3d, flowPlaying, flowSpeed, flowTimeline.length])

  const selectFlow = useCallback(
    (i: number) => {
      setFlowIdx(Math.max(0, Math.min(flowTimeline.length - 1, i)))
      setFocusTick(n => n + 1)
    },
    [flowTimeline.length],
  )

  useEffect(() => {
    const modal = dialog.current
    if (modal && !modal.open) modal.showModal()
  }, [])

  useEffect(() => {
    if (!initialTab && spec) {
      setActiveTab('tour')
    }
  }, [spec, initialTab])

  const goTo = (index: number) => {
    setStepIndex(index)
    setTensorIndex(0)
  }

  const run = (event: FormEvent) => {
    event.preventDefault()
    try {
      const next = traceInference(prompt)
      setTrace(next)
      setPosition(next.tokens.length - 1)
      setError('')
      goTo(0)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not run inference.')
    }
  }

  const safeTourIndex = tourSteps.length > 0 ? Math.min(tourIndex, tourSteps.length - 1) : 0
  const isTourActive = activeTab === 'tour'
  const navTotal = isTourActive ? (show3d ? flowTimeline.length : spec ? tourSteps.length : 0) : trace.steps.length
  const navIndex = isTourActive ? (show3d ? flowIdx : safeTourIndex) : stepIndex
  const navStepTitle = isTourActive ? (show3d ? flowTimeline[flowIdx]?.title : tourSteps[safeTourIndex]?.title) : step.title

  const handleNavPrev = () => {
    if (isTourActive && show3d) {
      setFlowPlaying(false)
      selectFlow(flowIdx - 1)
    } else if (isTourActive) {
      setTourIndex(Math.max(0, safeTourIndex - 1))
    } else {
      goTo(Math.max(0, stepIndex - 1))
    }
  }

  const handleNavNext = () => {
    if (isTourActive && show3d) {
      setFlowPlaying(false)
      selectFlow(flowIdx + 1)
    } else if (isTourActive) {
      setTourIndex(Math.min(tourSteps.length - 1, safeTourIndex + 1))
    } else {
      goTo(Math.min(trace.steps.length - 1, stepIndex + 1))
    }
  }

  return (
    <dialog
      className={`inference-dialog${show3d && isTourActive ? ' is-3d-tour' : ''}`}
      ref={dialog}
      onClose={onClose}
      onKeyDown={event => {
        const target = event.target as HTMLElement
        if (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA') return
        if (event.key === 'ArrowRight') {
          event.preventDefault()
          handleNavNext()
        } else if (event.key === 'ArrowLeft') {
          event.preventDefault()
          handleNavPrev()
        } else if (event.key === ' ' && isTourActive && show3d) {
          event.preventDefault()
          setFlowPlaying(v => !v)
        }
      }}
      onClick={event => {
        if (event.target === dialog.current) dialog.current?.close()
      }}
      aria-labelledby="inference-title"
    >
      <div className="inference-top-zone">
        <header className="inference-header">
          <div>
            <h2 id="inference-title">
              {activeTab === 'tour' && spec ? `Architecture Tour · ${spec.name}` : 'Live inference'}
            </h2>
            <p>
              {activeTab === 'tour' && spec
                ? `${spec.modality.toUpperCase()} · ${fmtParams(spec.total_params)} params · ${spec.num_layers} layers · H=${spec.hidden_size}`
                : `Tiny Recall · ${parameterCount.toLocaleString()} learned parameters · ${BLOCK_COUNT} decoder blocks · ${HEADS} heads · ${MODEL_WIDTH} channels`}
            </p>
          </div>
          <div className="inference-header-actions">
            <div className="inference-tabs" role="tablist" aria-label="Walkthrough mode">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'tour'}
                className={activeTab === 'tour' ? 'is-active' : ''}
                onClick={() => setActiveTab('tour')}
              >
                Model Architecture Tour
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'live'}
                className={activeTab === 'live' ? 'is-active' : ''}
                onClick={() => setActiveTab('live')}
              >
                Live Tensor Execution (Tiny Recall)
              </button>
            </div>
            <button
              type="button"
              className="toolbar-btn"
              onClick={() => dialog.current?.close()}
              aria-label="Close live inference"
            >
              Close
            </button>
          </div>
        </header>

        {navTotal > 0 && (
          <div className="inference-nav-bar" role="region" aria-label="Walkthrough step navigation">
            <div className="inference-nav-meta">
              <span className="inference-step-counter">
                Step {navIndex + 1} of {navTotal}
              </span>
              {navStepTitle && <strong className="inference-nav-title">{navStepTitle}</strong>}
            </div>
            <div className="inference-step-buttons">
              {isTourActive && has3dTour && (
                <div className="inference-tabs tour-view-switch" role="group" aria-label="Tour view">
                  <button type="button" className={tourView === '3d' ? 'is-active' : ''} aria-pressed={tourView === '3d'} onClick={() => setTourView('3d')}>
                    3D walkthrough
                  </button>
                  <button type="button" className={tourView === 'cards' ? 'is-active' : ''} aria-pressed={tourView === 'cards'} onClick={() => setTourView('cards')}>
                    Summary cards
                  </button>
                </div>
              )}
              {isTourActive && show3d ? (
                <>
                  <button
                    type="button"
                    className={`toolbar-btn inference-animate-toggle ${flowPlaying ? 'is-active' : ''}`}
                    aria-pressed={flowPlaying}
                    onClick={() => {
                      if (!flowPlaying && flowIdx >= flowTimeline.length - 1) selectFlow(0)
                      setFlowPlaying(v => !v)
                    }}
                  >
                    {flowPlaying ? 'Pause' : flowIdx >= flowTimeline.length - 1 ? 'Replay' : 'Play tour'}
                  </button>
                  <div className="inference-tabs tour-speed" role="group" aria-label="Tour speed">
                    {[0.5, 1, 2].map(s => (
                      <button key={s} type="button" className={flowSpeed === s ? 'is-active' : ''} aria-pressed={flowSpeed === s} onClick={() => setFlowSpeed(s)}>
                        {s}x
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <button
                  type="button"
                  className={`toolbar-btn inference-animate-toggle ${animateSlice ? 'is-active' : ''}`}
                  aria-pressed={animateSlice}
                  onClick={() => setAnimateSlice(prev => !prev)}
                >
                  {animateSlice ? 'Pause Slice' : 'Animate Slice'}
                </button>
              )}
              <button
                type="button"
                className="toolbar-btn"
                disabled={navIndex === 0}
                onClick={handleNavPrev}
              >
                Previous
              </button>
              <button
                type="button"
                className="toolbar-btn"
                disabled={navIndex >= navTotal - 1}
                onClick={handleNavNext}
              >
                Next
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="inference-body">
        {activeTab === 'tour' && show3d && spec && layout ? (
          <Tour3D
            spec={spec}
            layout={layout}
            timeline={flowTimeline}
            chapters={chapters}
            index={flowIdx}
            playing={flowPlaying}
            speed={flowSpeed}
            focusTick={focusTick}
            selectedLayer={selectedLayer}
            selectedVisionLayer={selectedVisionLayer}
            onSelect={i => {
              setFlowPlaying(false)
              selectFlow(i)
            }}
          />
        ) : activeTab === 'tour' ? (
          <TourTab
            spec={spec}
            steps={tourSteps}
            tourIndex={safeTourIndex}
            onSelectStep={setTourIndex}
            animateSlice={animateSlice}
            onToggleAnimateSlice={setAnimateSlice}
          />
        ) : (
          <>
            <div className="inference-micro-banner" role="note">
              <strong>Live Numerical Micro-Model (Tiny Recall)</strong>
              <span>
                Independent 2-layer, 16-channel, 2-head ReLU decoder (<code>C=16, L=2, H=2, V=7</code>) verified against
                PyTorch — runs exact live forward-pass arithmetic in your browser.
              </span>
            </div>
            <form className="inference-prompt" onSubmit={run}>
              <label htmlFor="inference-prompt">Recall prompt</label>
              <div className="inference-input-row">
                <input
                  id="inference-prompt"
                  aria-describedby="inference-prompt-hint"
                  aria-invalid={Boolean(error)}
                  value={prompt}
                  onChange={event => setPrompt(event.target.value)}
                  maxLength={60}
                  autoComplete="off"
                  spellCheck={false}
                />
                <button type="submit" className="inference-primary">
                  Run inference
                </button>
              </div>
              <p id="inference-prompt-hint">
                Set a value from 1–3 for each of A, B, and C, then ask for one key. Example · {EXAMPLE_PROMPT}
              </p>
              {error && (
                <p className="inference-error" role="alert">
                  {error}
                </p>
              )}
            </form>
            <div className="inference-token-strip" role="group" aria-label="Token positions">
              {trace.tokens.map((token, i) => (
                <button
                  type="button"
                  key={i}
                  aria-pressed={i === position}
                  onClick={() => setPosition(i)}
                  aria-label={`Position ${i}, token ${token}, ID ${trace.ids[i]}`}
                >
                  <strong>{token}</strong>
                  <small>{trace.ids[i]}</small>
                </button>
              ))}
              <span className="inference-token-caption">Token IDs</span>
            </div>

            <div className="inference-workbench">
              <nav aria-label="Inference steps" className="inference-steps">
                {trace.steps.map((item, i) => (
                  <button
                    type="button"
                    key={item.title}
                    aria-current={i === stepIndex ? 'step' : undefined}
                    onClick={() => goTo(i)}
                  >
                    <span>{i + 1}</span>
                    {item.title}
                  </button>
                ))}
              </nav>
              <section className="inference-stage" aria-labelledby="inference-step-title">
                <div className="inference-step-heading">
                  <div>
                    <h3 id="inference-step-title">{step.title}</h3>
                    <p>{step.description}</p>
                  </div>
                </div>
                <div className="inference-tensor-controls">
                  {step.tensors.length > 1 && (
                    <div className="inference-tensor-select">
                      <label htmlFor="inference-tensor">Tensor</label>
                      <select
                        id="inference-tensor"
                        value={tensorIndex}
                        onChange={event => setTensorIndex(Number(event.target.value))}
                      >
                        {step.tensors.map((item, i) => (
                          <option key={item.name} value={i}>
                            {item.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                  <div className="inference-mode" role="group" aria-label="Tensor display">
                    <button type="button" aria-pressed={!showVolume} onClick={() => setShowVolume(false)}>
                      Values
                    </button>
                    <button type="button" aria-pressed={showVolume} onClick={() => setShowVolume(true)}>
                      3D tensor
                    </button>
                  </div>
                </div>
                {showVolume ? (
                  <TensorVolume
                    tensor={tensor}
                    position={position}
                    formula={step.formula}
                    animated={animateSlice}
                    onToggleAnimated={setAnimateSlice}
                  />
                ) : (
                  <TensorTable tensor={tensor} position={position} />
                )}
                {finalStep && (
                  <section className="inference-prediction" aria-label="Next-token distribution">
                    <h4>
                      Predicted next token <output>{trace.prediction}</output>
                    </h4>
                    <div className="inference-distribution">
                      {VOCABULARY.map((token, i) => ({ token, p: trace.finalProbabilities[i] }))
                        .sort((a, b) => b.p - a.p)
                        .map(({ token, p }) => (
                          <div key={token}>
                            <code>{token}</code>
                            <meter min={0} max={1} value={p} aria-label={`Probability of ${token}`} />
                            <span>{(p * 100).toFixed(2)}%</span>
                          </div>
                        ))}
                    </div>
                  </section>
                )}
              </section>
            </div>
          </>
        )}
      </div>
      <footer className="inference-footer">
        {activeTab === 'tour' && spec
          ? [
              spec.name,
              spec.modality === 'vision'
                ? `Bidirectional (${spec.vision?.attention.kind ?? 'MHA'})`
                : (spec.attention?.kind ?? 'mixer'),
              `${spec.norm_type} (${spec.norm_mode})`,
              spec.kv_cache_note,
            ]
              .filter(Boolean)
              .join(' · ')
          : `Tiny Recall is trained on a synthetic recall task and runs locally. Held-out accuracy · ${evaluation.correct}/${evaluation.total} prompts.`}
      </footer>
    </dialog>
  )
}
