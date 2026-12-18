import { useLayoutEffect, useRef } from 'react'
import { cells, landing, spawn, type Pose } from './engine'
import { tile, type Sheet } from './skins'
import type { Session } from './session'

const colors = ['#51e6ed', '#648aff', '#ff975c', '#ffe95c', '#84ec7c', '#d695ff', '#ff637d']
const edges = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
]
function piece(ctx: CanvasRenderingContext2D, skin: Sheet, p: Pose, u: number) {
  const blocks = cells(p)
  for (const [x, y] of blocks) {
    let mask = 0
    for (const [dx, dy] of edges)
      mask = mask * 2 + Number(blocks.some(([a, b]) => a === x + dx && b === y + dy))
    tile(ctx, skin, p.piece, mask, (x + p.x) * u, (y + p.y) * u, u)
  }
}
export function Mini({ id, skin }: { id: number; skin: Sheet }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useLayoutEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    ctx.clearRect(0, 0, 192, 96)
    if (id >= 0)
      piece(ctx, skin, { ...spawn(id), x: id === 0 ? 0 : id === 3 ? 1 : 0.5, y: id === 0 ? -0.5 : 0 }, 48)
  }, [skin, id])
  return <canvas ref={ref} width={192} height={96} className="mini" />
}
function outline(ctx: CanvasRenderingContext2D, p: Pose, unit: number, hint: boolean, neutral = false) {
  ctx.save()
  ctx.strokeStyle = neutral ? '#898989' : hint ? '#8dfbdc' : colors[p.piece]
  ctx.fillStyle = hint ? '#57fbd731' : colors[p.piece] + '35'
  ctx.lineWidth = neutral ? 8 : hint ? 4 : 2
  if (hint) ctx.setLineDash([13, 7])
  for (const [x, y] of cells(p)) {
    const a = (x + p.x) * unit,
      b = (y + p.y) * unit
    if (!neutral) ctx.fillRect(a, b, unit, unit)
    const inset = neutral ? 4 : 2
    ctx.strokeRect(a + inset, b + inset, unit - 2 * inset, unit - 2 * inset)
  }
  ctx.restore()
}
function outlineCells(
  ctx: CanvasRenderingContext2D,
  cells: number[],
  unit: number,
  alpha: number,
  width: number,
) {
  ctx.save()
  ctx.strokeStyle = `rgba(121, 241, 209, ${alpha})`
  ctx.fillStyle = `rgba(121, 241, 209, ${alpha * 0.12})`
  ctx.lineWidth = width
  ctx.setLineDash([10, 6])
  for (const id of cells) {
    const x = id % 10,
      y = Math.floor(id / 10)
    const a = x * unit,
      b = y * unit
    ctx.fillRect(a, b, unit, unit)
    ctx.strokeRect(a + 3, b + 3, unit - 6, unit - 6)
  }
  ctx.restore()
}
export function Board({ session: s, skin }: { session: Session; skin: Sheet }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const turn = s.history[s.review],
    g = turn?.before ?? s.game
  const visible = turn && s.alternative && turn.best ? turn.best : turn?.played
  const hint = !turn && (s.settings.hint || s.showIdleHint) && !g.over ? s.advice : undefined
  const manual = !turn && (!s.auto || s.waitingForCheese) && s.manualPlan.length > 0
  const guide = manual ? s.manualPlan[0] : hint
  const feedback = s.feedback
  const saved = visible?.swap ? g.piece.piece : g.hold
  const previews = visible?.swap && g.hold < 0 ? g.queue.slice(1) : g.queue
  const holdAvailable = g.canHold || (turn ? !!turn.undoBefore : s.settings.infiniteHold)
  const { grid, ghost } = s.settings
  const unit = 64
  useLayoutEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    let frame = 0
    const draw = (now: number) => {
      ctx.setTransform(1, 0, 0, 1, 0, -18 * unit)
      ctx.clearRect(0, 18 * unit, 640, 1408)
      if (grid) {
        ctx.strokeStyle = `rgba(173,162,224,${grid / 100})`
        ctx.lineWidth = 1.6
        ctx.beginPath()
        for (let i = 1; i < 10; i++) {
          ctx.moveTo(i * unit, 20 * unit)
          ctx.lineTo(i * unit, 40 * unit)
        }
        for (let i = 20; i < 40; i++) {
          ctx.moveTo(0, i * unit)
          ctx.lineTo(640, i * unit)
        }
        ctx.stroke()
      }
      for (let y = 18; y < 40; y++)
        for (let x = 0; x < 10; x++) {
          const i = y * 10 + x,
            id = g.tiles[i]
          if (!id) continue
          let mask = 0
          if (id === 8 && skin.format === 'Rim' && g.tiles[i - 10] === id) mask = 8
          else if (id !== 8)
            for (const [dx, dy] of edges) {
              mask = mask * 2 + Number(x + dx >= 0 && x + dx < 10 && g.tiles[i + dy * 10 + dx] === id)
            }
          tile(ctx, skin, (id - 1) % 8, mask, x * unit, y * unit, unit)
        }
      if (visible) piece(ctx, skin, visible, unit)
      else if (!g.over) {
        if (ghost) {
          ctx.globalAlpha = ghost / 100
          outline(ctx, { ...g.piece, y: landing(g.rows, g.piece) }, unit, false, skin.format === 'Rim')
          ctx.globalAlpha = 1
        }
        if (manual) {
          const fade = Math.min(1, (s.manualUntil - now) / 700)
          s.manualPlan.forEach((step, i) => {
            const alpha = fade * (i === 0 ? 1 : Math.max(0.35, 0.9 - i * 0.15))
            outlineCells(ctx, step.cells, unit, alpha, i === 0 ? 4 : 3)
          })
        } else if (hint) outline(ctx, hint, unit, true)
        if (skin.format === 'Rim') ctx.filter = 'brightness(1.23)'
        piece(ctx, skin, g.piece, unit)
        ctx.filter = 'none'
      }
      if (manual && now < s.manualUntil) frame = requestAnimationFrame(draw)
    }
    draw(performance.now())
    return () => cancelAnimationFrame(frame)
  }, [
    g,
    g.placed,
    g.cheese,
    g.piece,
    g.over,
    grid,
    ghost,
    hint,
    visible,
    skin,
    manual,
    s.manualPlan,
    s.manualUntil,
    s.settings.hint,
  ])
  const infinite = !Number.isFinite(g.goal)
  const count = g.placed,
    dug = g.dug,
    elapsed = (turn?.tick ?? s.ticks) / 60
  const duration = `${Math.floor(elapsed / 60)}:${String(Math.floor(elapsed % 60)).padStart(2, '0')}.${Math.floor(elapsed * 10) % 10}`
  return (
    <div className="arena" style={{ zoom: Math.min(1, s.settings.zoom / 100), '--scale': Math.max(1, s.settings.zoom / 100) } as React.CSSProperties}>
      <aside className="left-side">
        <div className="cap">Hold</div>
        <div className={`hold tray ${holdAvailable ? '' : 'spent'}`}>
          <Mini id={saved} skin={skin} />
        </div>
        <div className="stats">
          <div>
            <small>{g.survival ? 'Survived' : infinite ? 'Dug' : 'Remaining'}</small>
            {g.survival ? <strong className="duration">{duration}</strong> : infinite ? (
              <>
                <strong>{dug}</strong>
                <em> / ∞</em>
              </>
            ) : (
              <>
                <strong>{g.left}</strong>
                <em> / {g.goal}</em>
              </>
            )}
          </div>
          <div>
            <small>Pieces</small>
            <strong>{count}</strong>
          </div>
          <div>
            <small>Pieces / dig</small>
            <strong>{dug ? (count / dug).toFixed(2) : '—'}</strong>
          </div>
          <div>
            <small>{g.survival ? 'Dug' : 'Time'}</small>
            <strong>{g.survival ? dug : duration}</strong>
          </div>
          <div>
            <small>PPS</small>
            <strong>{elapsed ? (count / elapsed).toFixed(2) : '0.00'}</strong>
          </div>
        </div>
      </aside>
      <div className="field" style={{ backgroundColor: `rgba(0,0,0,${s.settings.board / 100})` }}>
        {!infinite && (
          <div className="progress">
            <i style={{ height: `${(100 * dug) / g.goal}%` }} />
          </div>
        )}
        <canvas width={640} height={1408} ref={ref} aria-label="Cheese playfield" />
        {feedback && (
          <div
            key={feedback.id}
            className={`drop-grade ${feedback.label}`}
            onAnimationEnd={() => {
              if (s.feedback === feedback) {
                s.feedback = undefined
                s.update()
              }
            }}
          >
            {feedback.label}
          </div>
        )}
        {!turn && (g.over || s.paused) && (
          <div className="curtain">
            <b>{g.over ? (g.left <= 0 ? 'Cleared!' : 'Top out') : 'Paused'}</b>
            {g.survival && g.over && <span>Survived {duration} · {dug} dug</span>}
            <button className="primary" onClick={() => s.press('ui', g.over ? 'restart' : 'pause')}>
              {g.over ? 'Play again' : 'Resume'}
            </button>
          </div>
        )}
      </div>
      <aside className="right-side">
        <div className="cap">Next</div>
        <div className="queue tray">
          {previews.map((piece, i) => (
            <Mini key={i} id={piece} skin={skin} />
          ))}
        </div>
        {guide && (
          <div className="hint-tag">
            <small>{manual ? `Hint · ${s.manualPlan.length}` : 'Coach'}</small>
            {guide.swap ? 'Hold · ' : ''}
            {'IJLOSTZ'[guide.piece]}
          </div>
        )}
      </aside>
    </div>
  )
}
