import cfg from './generated.json' with { type: 'json' }
import models from './models.json' with { type: 'json' }
import { cells as pieceCells, fits, key, placements, spawn, type Move, type Observation } from './engine.ts'

// Numeric IDs are persisted in preferences and recordings.
export const flint = 2
const intuitive = 5
export const bots: Record<number, string> = { [flint]: 'Flint', [intuitive]: 'Intuitive' }
type Native = WebAssembly.Exports & {
  memory: WebAssembly.Memory
  _initialize(): void
  malloc(n: number): number
  bore_search_basalt(...args: number[]): number
  intuition_line(...args: number[]): number
  intuition_choices(...args: number[]): number
}
export type Grade = { label: string; detail: string }
export type PlanStep = { piece: number; swap: boolean; cells: number[] }
export type Job = {
  id: number
  state: Observation
  bot: number
  played?: Move
  best?: Move
}
export type Reply = { id: number; best?: Move; grade?: Grade; error?: string }
const pose = (m: Move) => [+m.swap, m.r, m.x, m.y]
const capacity = 256
const stride = models.fast.length + 4

// A worker owns one reactor and reuses fixed I/O buffers. Vector growth in C++
// can invalidate JS views, so read the current memory.buffer after each search.
export async function createSearch(bytes: ArrayBuffer) {
  const badDescriptor = () => 8 // WASI EBADF: no file descriptors in the worker
  const { instance } = await WebAssembly.instantiate(bytes, {
    wasi_snapshot_preview1: {
      fd_close: badDescriptor,
      fd_seek: badDescriptor,
      fd_write: badDescriptor,
    },
  })
  const api = instance.exports as Native
  api._initialize()
  const alloc = (size: number) => api.malloc(size)
  const geometry = alloc(cfg.geometry.length),
    board = alloc(80),
    queue = alloc(8),
    moves = alloc(capacity * 4)
  const weights = alloc(cfg.finish.length * 4),
    costs = alloc(capacity * 4),
    choices = alloc(capacity * stride * 4)
  const line = alloc(6 * 40)
  const bytesAt = (ptr: number, size: number) => new Int8Array(api.memory.buffer, ptr, size)
  bytesAt(geometry, cfg.geometry.length).set(cfg.geometry)

  function intuition(s: Observation) {
    const count = api.intuition_choices(
      geometry, board, s.cheese, s.left, s.hold, queue, +s.canHold, weights, choices, capacity,
    )
    if (count > capacity) throw Error('Too many intuition candidates')
    const values = new Float32Array(api.memory.buffer, choices, count * stride)
    const ids = new Map<string, number>()
    const logits = (w: number[]) =>
      Array.from({ length: count }, (_, i) => {
        let score = values[i * stride] * w[0]
        for (let j = 1; j < w.length; j++) score += values[i * stride + j + 4] * w[j]
        return score
      })
    for (let i = 0; i < count; i++)
      ids.set(`${values[i * stride]}:${values.subarray(i * stride + 1, i * stride + 5)}`, i)
    return { values, ids, logits, fast: logits(models.fast) }
  }

  function advise(s: Observation, bot: number, visible: number[]) {
    const roots = placements(s.rows, s.active, false)
    if (s.canHold && (s.hold >= 0 || s.queue.length))
      roots.push(...placements(s.rows, s.hold < 0 ? s.queue[0] : s.hold, true))
    if (!roots.length || roots.length > capacity) throw Error('Invalid placement count')
    if (bot === intuitive) {
      const { ids, fast } = intuition(s)
      // Native rests can include tucks the player cannot reach. Rank only
      // engine-legal poses, breaking ties in the model's candidate order.
      let best = roots[0]
      let index = -1
      for (const move of roots) {
        const i = ids.get(key(move))
        if (i === undefined) continue
        if (index < 0 || fast[i] > fast[index] || (fast[i] === fast[index] && i < index)) {
          index = i
          best = move
        }
      }
      return best
    }
    const packed = bytesAt(moves, roots.length * 4)
    roots.forEach((m, i) => packed.set(pose(m), 4 * i))
    const used = (s.placed + Number(s.hold >= 0) + visible.length) % 7
    let mask = 127
    if (used && used <= visible.length && !s.holdUsed)
      for (const piece of visible.slice(-used)) mask &= ~(1 << piece)
    let count = visible.length
    if (!(mask & (mask - 1))) {
      bytesAt(queue, 8)[count++] = Math.log2(mask)
      mask = 127
    }
    const chosen = api.bore_search_basalt(
      geometry,
      board,
      queue,
      count,
      s.hold,
      1,
      s.cheese,
      s.left,
      9,
      0,
      moves,
      roots.length,
      384,
      weights,
      costs,
      mask,
      1,
      0,
      0,
      1,
      flint,
    )
    if (chosen === -2) throw Error('Bot ran out of memory')
    return roots[Math.max(chosen, 0)]
  }

  function frontier(s: Observation, m: Move) {
    bytesAt(moves, 4).set(pose(m))
    const n = api.intuition_line(
      geometry,
      board,
      s.cheese,
      s.left,
      s.hold,
      queue,
      moves,
      weights,
      384,
      line,
    )
    if (n < 6 - Number(s.hold < 0)) return null
    const result = new DataView(api.memory.buffer, line, n * 40)
    return Array.from({ length: n }, (_, i) => ({
      cost: result.getFloat32(i * 40, true),
      digs: result.getInt32(i * 40 + 4, true),
      buried: result.getInt32(i * 40 + 8, true),
    }))
  }

  function grade(s: Observation, played: Move, best: Move): Grade {
    const match = key(played) === key(best)
    const agreed = { label: 'Best', detail: 'Matches the coach’s choice.' }
    const incomplete = { label: 'Unrated', detail: 'No comparable visible continuation.' }
    if (s.left <= 6) return match ? agreed : incomplete
    const a = frontier(s, played)
    if (!a) return match ? agreed : incomplete
    let gap = 0
    if (!match) {
      const b = frontier(s, best)
      if (!b) return incomplete
      gap = Math.max(0, a.at(-1)!.cost - b.at(-1)!.cost)
    }
    // Heuristic cost, not expected pieces lost. Reserve distinctions for
    // competitive moves; the human model alone cannot recognize a blunder.
    const detail = `${gap.toFixed(2)} visible cost behind the coach at depth ${a.length}.`
    if (gap > 0.25)
      return {
        label: gap >= 4 ? 'Blunder' : gap >= 2 ? 'Mistake' : gap >= 1 ? 'Inaccuracy' : 'Good',
        detail,
      }
    const regular = match ? agreed : { label: 'Excellent', detail }
    const { values, ids, logits, fast } = intuition(s)
    const index = ids.get(key(played))
    if (index === undefined) return regular
    const natural = fast.indexOf(Math.max(...fast))
    const surprise = (fast[natural] - fast[index]) / Math.LN2
    if (surprise < models.thresholds.surprise_bits) return regular
    const visual = logits(models.visual),
      loss = (visual[natural] - visual[index]) / Math.LN2
    const swap = !!values[natural * stride]
    const alt = placements(s.rows, swap ? (s.hold < 0 ? s.queue[0] : s.hold) : s.active, swap).find(
      (m) => ids.get(key(m)) === natural,
    )
    if (!alt) return regular
    const b = frontier(s, alt)
    if (!b) return regular
    const advantage = a.map((p, i) => b[i].cost - p.cost)
    const end = advantage.at(-1)!
    if (end <= 0) return regular
    const depth = advantage[0] < 0 ? advantage.findLastIndex((v) => v <= 0) + 2 : 0
    const delta = (j: number) => values[index * stride + 4 + j] - values[natural * stride + 4 + j]
    const sacrifice =
      loss > 0 &&
      [delta(5), delta(8), delta(2), delta(26) + delta(2), delta(3), delta(30)].some((v) => v > 0)
    const probability = 1 / fast.reduce((sum, v) => sum + Math.exp(v - fast[index]), 0)
    const features = [
      +(sacrifice && !!depth),
      +!sacrifice,
      0,
      +(sacrifice && !depth),
      surprise,
      loss,
      Math.log1p(1 + fast.filter((v) => v > fast[index]).length),
      Math.log(Math.max(probability, 1e-6)),
      advantage[0],
      end,
      +!!depth,
      depth,
      a.at(-1)!.digs - b.at(-1)!.digs,
      b.at(-1)!.buried - a.at(-1)!.buried,
      +sacrifice,
    ]
    const { labels, bias, mean, std, weights: w } = models.classifier
    const scores = bias.map((v, k) =>
      features.reduce((sum, x, j) => sum + ((x - mean[j]) / std[j]) * w[j][k], v),
    )
    const label = labels[scores.indexOf(Math.max(...scores))]
    if (label !== 'Great' && label !== 'Brilliant') return regular
    return {
      label:
        label === 'Brilliant' && sacrifice && loss >= models.thresholds.visual_loss_bits ? label : 'Great',
      detail: `${surprise.toFixed(1)} bits of surprise · ${end.toFixed(2)} visible advantage over the intuitive move.`,
    }
  }

  function loadPosition(s: Observation) {
    const visible = [s.active, ...s.queue]
    bytesAt(queue, 8).set(visible)
    new Uint16Array(api.memory.buffer, board, 40).set(s.rows)
    new Float32Array(api.memory.buffer, weights, cfg.finish.length).set(
      s.left <= 18 ? cfg.finish : cfg.cruise,
    )
    return visible
  }

  return (job: Job): Reply => {
    const { id, state: s, bot, played } = job
    const visible = loadPosition(s)
    const best = job.best ?? advise(s, bot, visible)
    return { id, best, grade: played ? grade(s, played, best) : undefined }
  }
}

function nextState(state: Observation, move: Move, sourceRows: number[]): Observation | null {
  if (pieceCells(move).every(([, y]) => move.y + y < 20)) return null
  const rows = state.rows.slice() as Uint16Array
  const queue = state.queue.slice()
  const hold = move.swap ? state.active : state.hold
  if (move.swap && state.hold < 0) queue.shift()
  for (const [dx, dy] of pieceCells(move)) rows[move.y + dy] |= 1 << (move.x + dx)
  let cleared = 0
  let digs = 0
  for (let y = 0; y < 40; y++) {
    if (rows[y] !== 1023) continue
    cleared++
    if (y >= 40 - state.cheese) digs++
  }
  const cheese = state.cheese - digs
  const left = state.left - digs
  if (left <= 0) return null
  let write = 39
  // Project later hints back onto the rows visible before the first lock.
  for (let y = 39; y >= 0; y--) {
    if (rows[y] === 1023) continue
    rows[write] = rows[y]
    sourceRows[write--] = sourceRows[y]
  }
  rows.fill(0, 0, write + 1)
  // The next spawn refills the stack. Those hidden holes are not in the
  // public observation, so never invent them while extending a plan.
  if (cheese < Math.min(left, cleared ? 3 : 9) || !queue.length) return null
  const active = queue.shift()!
  if (!fits(rows, spawn(active))) return null
  return {
    rows,
    active,
    hold,
    canHold: true,
    holdUsed: false,
    queue,
    cheese,
    left,
    placed: state.placed + 1,
  }
}

// Keep the projected board and row mapping between worker searches.
export class HintPlan {
  readonly steps: PlanStep[] = []
  private sourceRows = Array.from({ length: 40 }, (_, i) => i)

  append(state: Observation, move: Move, bot: number) {
    this.steps.push({
      piece: move.piece,
      swap: move.swap,
      cells: pieceCells(move).map(([x, y]) => this.sourceRows[move.y + y] * 10 + move.x + x),
    })
    const next = nextState(state, move, this.sourceRows)
    // Intuitive needs the following piece, even after an empty hold.
    if (next && bot === intuitive && next.queue.length < 1 + Number(next.hold < 0)) return null
    return next
  }
}
