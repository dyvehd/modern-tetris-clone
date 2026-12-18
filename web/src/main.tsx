import { useEffect, useLayoutEffect, useReducer, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowLeft,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Layers3,
  Pause,
  Play,
  Settings2,
  SkipForward,
  SlidersHorizontal,
} from 'lucide-react'
import '@fontsource/barlow-condensed/latin-700.css'
import '@fontsource-variable/inter/wght.css'
import './style.css'
import { Session, commandFor, keyName, maxPlayback } from './session'
import { bots, gradeLabels } from './search'
import { Board, Mini } from './Board'
import { Changelog } from './Changelog'
import { SettingsDialog, Switch, useLibrary } from './Settings'
import type { Sheet } from './skins'

const s = new Session()
const coachOptions = Object.entries(bots)
const racePresets = [10, 18, 100]
const maxRaceLines = 1_000_000
function RetryOn({ cfg }: { cfg: Session['settings'] }) {
  const [open, setOpen] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!cfg.grades) setOpen(false)
  }, [cfg.grades])
  useEffect(() => {
    if (!open) return
    function outside(e: PointerEvent) {
      if (!root.current?.contains(e.target as Node)) setOpen(false)
    }
    function escape(e: KeyboardEvent) {
      if (e.key !== 'Escape') return
      setOpen(false)
      toggle.current?.focus()
    }
    window.addEventListener('pointerdown', outside)
    window.addEventListener('keydown', escape)
    return () => {
      window.removeEventListener('pointerdown', outside)
      window.removeEventListener('keydown', escape)
    }
  }, [open])
  const selected = gradeLabels.filter((label) => cfg.retryOn.includes(label))
  const summary =
    selected.length === gradeLabels.length ? 'All' : selected.length ? selected.join(', ') : 'None'
  function toggleLabel(label: (typeof gradeLabels)[number], checked: boolean) {
    const next = checked ? [...cfg.retryOn, label] : cfg.retryOn.filter((x) => x !== label)
    s.configure({ retryOn: gradeLabels.filter((x) => next.includes(x)) })
  }
  return (
    <div className="retry-on" ref={root}>
      <button
        ref={toggle}
        className="row"
        aria-expanded={open}
        aria-controls="retry-on-menu"
        disabled={!cfg.grades}
        onClick={() => setOpen(!open)}
      >
        <span>Retry on...</span>
        <span className="retry-summary" title={selected.length ? selected.join(', ') : 'None'}>
          <span>{summary}</span>
          <ChevronDown />
        </span>
      </button>
      {open && cfg.grades && (
        <div className="retry-menu" id="retry-on-menu" role="group" aria-label="Retry on...">
          {gradeLabels.map((label) => (
            <label key={label}>
              <input
                type="checkbox"
                checked={cfg.retryOn.includes(label)}
                onChange={(e) => toggleLabel(label, e.currentTarget.checked)}
              />
              <span className={label}>{label}</span>
            </label>
          ))}
        </div>
      )}
    </div>
  )
}
function listen(render: () => void) {
  // A fast coach can lock several pieces between paints. Keep all the
  // turns in history but draw only the latest state on the next frame.
  let pending = false
  function change() {
    pending = s.liveMax
    if (!pending) render()
  }
  let last = performance.now(),
    frame = 0
  function loop(now: number) {
    // Never discard time from a live Survival run after a slow frame.
    if (!s.game.survival || s.frozen) last = Math.max(last, now - 250)
    while (now - last >= 1000 / 60) {
      s.tick()
      last += 1000 / 60
      if (s.game.survival && s.game.over && s.review < 0) {
        last = now
        break
      }
    }
    if (pending) {
      pending = false
      render()
    }
    frame = requestAnimationFrame(loop)
  }
  function down(e: KeyboardEvent) {
    if (
      s.modal ||
      e.metaKey ||
      e.altKey ||
      (e.ctrlKey && e.code !== 'KeyZ' && e.code !== 'KeyY') ||
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement
    )
      return
    if (e.target instanceof HTMLButtonElement && e.code === 'Space' && e.target.matches(':focus-visible'))
      return
    const cmd = commandFor(s.settings.keys, keyName(e))
    if (!cmd) return
    e.preventDefault()
    if (e.repeat) return
    s.audio.unlock()
    s.press(e.code, cmd)
  }
  function up(e: KeyboardEvent) {
    s.lift(e.code)
  }
  function blur() {
    s.release()
  }
  frame = requestAnimationFrame(loop)
  window.addEventListener('trainer-change', change)
  window.addEventListener('keydown', down)
  window.addEventListener('keyup', up)
  window.addEventListener('blur', blur)
  return () => {
    cancelAnimationFrame(frame)
    window.removeEventListener('trainer-change', change)
    window.removeEventListener('keydown', down)
    window.removeEventListener('keyup', up)
    window.removeEventListener('blur', blur)
  }
}

const moveRowHeight = 36
const moveOverscan = 2

function Moves({ skin }: { skin?: Sheet }) {
  const scroll = useRef<HTMLDivElement>(null)
  const [top, setTop] = useState(0)
  const [height, setHeight] = useState(0)
  const { history, review } = s
  const count = history.length
  const total = count * moveRowHeight
  const offset = Math.min(top, Math.max(0, total - height))
  const first = Math.max(0, Math.floor(offset / moveRowHeight) - moveOverscan)
  const end = Math.min(count, Math.ceil((offset + height) / moveRowHeight) + moveOverscan)

  useLayoutEffect(() => {
    const el = scroll.current!
    const resize = () => setHeight(el.clientHeight)
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    resize()
    return () => observer.disconnect()
  }, [])
  useLayoutEffect(() => {
    const el = scroll.current!
    if (review >= 0) {
      const y = (count - 1 - review) * moveRowHeight
      if (y < el.scrollTop) el.scrollTop = y
      else if (y + moveRowHeight > el.scrollTop + height)
        el.scrollTop = y + moveRowHeight - height
    }
    setTop(el.scrollTop)
  }, [review, count, height])

  return (
    <section className="panel card history">
      <div className="row">
        <h3><Layers3 /> Moves</h3>
        <span>{count}</span>
      </div>
      <div className="scroll" aria-label="Move history" role="region" tabIndex={0}
        ref={scroll} onScroll={(e) => setTop(e.currentTarget.scrollTop)}>
        {!count && <p>Lock your first piece to begin.</p>}
        <div style={{ paddingTop: first * moveRowHeight, paddingBottom: (count - end) * moveRowHeight }}>
          {Array.from({ length: end - first }, (_, i) => {
            const pos = count - 1 - first - i
            const m = history[pos]
            const grade = s.settings.grades ? m.grade : undefined
            return (
              <button key={pos} className={pos === review ? 'selected' : ''}
                aria-current={pos === review} onClick={() => s.seek(pos)} title={grade?.detail}
                style={{ height: moveRowHeight }}>
                <span>{pos + 1}</span>
                {skin && <Mini id={m.played.piece} skin={skin} />}
                <b className={grade?.label}>{grade?.label ?? (m.auto ? bots[m.bot] : 'Played')}</b>
                <span>{m.digs ? `+${m.digs} dig` : m.played.swap ? 'Hold' : ''}</span>
              </button>
            )
          })}
        </div>
      </div>
    </section>
  )
}

function App() {
  const [, render] = useReducer((v) => v + 1, 0)
  const [modal, setModal] = useState('')
  const [customMode, setCustomMode] = useState(false)
  const [customLines, setCustomLines] = useState(() =>
    Number.isFinite(s.game.goal) ? String(s.game.goal) : '100',
  )
  const library = useLibrary(s)
  useEffect(() => listen(render), [])
  function settings(tab: string) {
    s.release()
    s.modal = !!tab
    setModal(tab)
  }
  const cfg = s.settings,
    n = s.history.length,
    turn = s.history[s.review]
  const running = turn ? s.replaying : s.auto
  const customGoal = Number.isFinite(s.game.goal) && !racePresets.includes(s.game.goal)
  const survival = s.game.survival
  const customRace = !survival && (customMode || customGoal)
  const raceLength = survival ? 'survival' : !Number.isFinite(s.game.goal)
    ? 'infinite'
    : customRace
      ? 'custom'
      : String(s.game.goal)
  function chooseRace(value: string) {
    if (value === 'custom') {
      setCustomMode(true)
      if (Number.isFinite(s.game.goal)) setCustomLines(String(s.game.goal))
      else {
        const draft = Number(customLines)
        const goal = Number.isInteger(draft) && draft >= 1 && draft <= maxRaceLines ? draft : 100
        setCustomLines(String(goal))
        s.restart(goal)
      }
    } else {
      setCustomMode(false)
      s.restart(value === 'survival' ? 'survival' : value === 'infinite' ? Infinity : +value)
    }
  }
  function commitCustomLines(input: HTMLInputElement) {
    const value = input.valueAsNumber
    if (Number.isInteger(value) && value >= 1 && value <= maxRaceLines) {
      setCustomLines(String(value))
      if (s.game.goal !== value) s.restart(value)
    } else {
      const current = s.game.goal
      setCustomLines(String(Number.isFinite(current) ? current : 100))
    }
  }
  function toggleRun() {
    if (turn) {
      if (s.review === n - 1) s.seek(0)
      s.replaying = !s.replaying
    } else {
      s.release()
      s.auto = !s.auto
      s.paused = false
    }
    render()
  }
  return (
    <div
      className={cfg.focusMode ? 'app focus' : 'app'}
      onPointerDown={() => s.audio.unlock()}
      onClick={(event) => {
        if (event.detail > 0 && document.activeElement instanceof HTMLButtonElement)
          document.activeElement.blur()
      }}
    >
      {library.background && (
        <img className="wallpaper" src={library.background} alt=""
          style={{ opacity: cfg.visibility / 100, filter: `blur(${cfg.blur}px)` }} />
      )}
      <button className="floating-settings" aria-label="Settings" title="Settings"
        onClick={() => settings('Display')}>
        <Settings2 />
      </button>
      <Changelog session={s} />
      <main>
        <div className="stage">
          {library.skin ? (
            <Board session={s} skin={library.skin} />
          ) : (
            <p>{library.error || 'Loading skin…'}</p>
          )}
          {turn && !cfg.focusMode && (
              <div className="transport">
                <button onClick={() => s.seek(-1)}>
                  <ArrowLeft />
                  Live
                </button>
                <button
                  aria-label="Previous move"
                  disabled={s.review === 0}
                  onClick={() => s.seek(s.review - 1)}
                >
                  <ChevronLeft />
                </button>
                <input
                  aria-label="Replay position"
                  type="range"
                  min={0}
                  max={n - 1}
                  value={s.review}
                  onChange={(e) => s.seek(+e.target.value)}
                />
                <button
                  aria-label="Next move"
                  disabled={s.review === n - 1}
                  onClick={() => s.seek(s.review + 1)}
                >
                  <ChevronRight />
                </button>
                <span>
                  {s.review + 1} / {n}
                </span>
              </div>
          )}
        </div>
        {cfg.sidePanel && !cfg.focusMode && (
        <>
          <section className="panel coach">
          <div className="mode row">
            <div>
              <small>{survival ? 'Survival' : 'Cheese race'}</small>
              <h2>{turn ? 'Review' : 'Trainer'}</h2>
            </div>
            <select
              aria-label="Game mode"
              disabled={!!turn}
              value={raceLength}
              onChange={(e) => {
                chooseRace(e.target.value)
                e.target.blur()
              }}
            >
              {racePresets.map((n) => (
                <option key={n} value={n}>
                  {n}L
                </option>
              ))}
              <option value="custom">Custom…</option>
              <option value="infinite">Infinite</option>
              <option value="survival">Survival</option>
            </select>
          </div>
          {customRace && (
            <label className="race-custom row">
              <span>Custom lines</span>
              <input
                type="number"
                min={1}
                max={maxRaceLines}
                step={1}
                value={customLines}
                disabled={!!turn}
                onChange={(e) => setCustomLines(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') e.currentTarget.blur()
                }}
                onBlur={(e) => commitCustomLines(e.currentTarget)}
              />
            </label>
          )}
          {survival && (
            <label className="race-custom row">
              <span>Cheese interval (s)</span>
              <input
                type="number"
                aria-label="Cheese interval"
                min="0.1"
                step="0.1"
                defaultValue={cfg.cheeseInterval}
                disabled={!!turn}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') e.currentTarget.blur()
                }}
                onBlur={({ currentTarget: input }) => {
                  if (input.validity.valid && Number.isFinite(input.valueAsNumber))
                    s.configure({ cheeseInterval: input.valueAsNumber })
                  else input.value = String(cfg.cheeseInterval)
                }}
              />
            </label>
          )}
          <div className="card">
            {turn ? (
              <>
                <h3>
                  Move {s.review + 1} · {bots[turn.bot]}
                </h3>
                <div className="tabs">
                  <button
                    className={!s.alternative ? 'active' : ''}
                    onClick={() => {
                      s.alternative = false
                      render()
                    }}
                  >
                    Played
                  </button>
                  <button
                    disabled={!turn.best}
                    className={s.alternative ? 'active' : ''}
                    onClick={() => {
                      s.alternative = true
                      render()
                    }}
                  >
                    Coach
                  </button>
                </div>
                <p>{turn.grade?.detail ?? 'This move was not graded.'}</p>
              </>
            ) : (
              <>
                <div className="row">
                  <h3>
                    <SlidersHorizontal />
                    Coach
                  </h3>
                  <select
                    aria-label="Coach"
                    value={cfg.bot}
                    onChange={(e) => {
                      s.configure({ bot: +e.target.value })
                      e.target.blur()
                    }}
                  >
                    {coachOptions.map(([i, b]) => (
                      <option key={b} value={i}>
                        {b}
                      </option>
                    ))}
                  </select>
                </div>
                <Switch
                  label="Placement hints"
                  on={cfg.hint}
                  change={() => s.configure({ hint: !cfg.hint })}
                />
                <Switch label="Idle placement hint" on={cfg.idleHint}
                  change={() => s.configure({ idleHint: !cfg.idleHint })} />
                {cfg.idleHint && (
                  <label className="row idle-delay">
                    <span>Hint delay (seconds)</span>
                    <input type="number" min="0.1" step="any" defaultValue={cfg.idleHintSeconds}
                      onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
                      onBlur={(e) => {
                        const input = e.currentTarget
                        if (input.validity.valid && Number.isFinite(input.valueAsNumber))
                          s.configure({ idleHintSeconds: input.valueAsNumber })
                        else input.value = String(cfg.idleHintSeconds)
                      }} />
                  </label>
                )}
                <Switch
                  label="On-board grade"
                  on={cfg.flash}
                  change={() => s.configure({ flash: !cfg.flash })}
                />
                <Switch
                  label="Move ratings"
                  on={cfg.grades}
                  change={() => s.configure({ grades: !cfg.grades, retry: false })}
                />
                <Switch
                  label="Retry mistakes"
                  disabled={!cfg.grades}
                  on={cfg.retry}
                  change={() => s.configure({ retry: !cfg.retry })}
                />
                <RetryOn cfg={cfg} />
              </>
            )}
            <div className="speed">
              <label htmlFor="rate">Playback</label>
              <input
                id="rate"
                type="range"
                min="0.5"
                max="20.5"
                step="0.5"
                value={Math.min(cfg.pps, 20.5)}
                onChange={(e) => s.configure({ pps: +e.target.value > 20 ? maxPlayback : +e.target.value })}
                onPointerUp={(e) => e.currentTarget.blur()}
              />
              <b>{cfg.pps > 20 ? 'Max' : `${cfg.pps.toFixed(1)} PPS`}</b>
            </div>
            <div className="pair">
              <button
                className="primary"
                onClick={toggleRun}
                disabled={!turn && (s.game.over || !!s.error)}
              >
                {running ? (
                  <>
                    <Pause />
                    Stop
                  </>
                ) : (
                  <>
                    <Play />
                    {turn ? 'Play moves' : 'Auto play'}
                  </>
                )}
              </button>
              <button
                disabled={turn ? s.review >= n - 1 : s.game.over || !!s.error}
                onClick={() => (turn ? s.seek(s.review + 1) : s.stepBot())}
              >
                <SkipForward />
                Step
              </button>
            </div>
          </div>
          {s.waitingForCheese && !s.paused && (
            <div className="survival-rule">
              Waiting for cheese
            </div>
          )}
          {(s.error || s.message || library.error) && (
            <div role="status" className="status">
              {s.error || s.message || library.error}
            </div>
          )}
          </section>
          <Moves skin={library.skin} />
        </>
        )}
      </main>
      {modal && <SettingsDialog session={s} library={library} section={modal} close={() => settings('')} />}
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
