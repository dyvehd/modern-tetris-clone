import config from './generated.json' with { type: 'json' }

export const names = 'IJLOSTZ'
export type Point = [number, number]
export type Pose = { piece: number; r: number; x: number; y: number }
export type Move = Pose & { swap: boolean }
export type Motion = 'left' | 'right' | 'rotate_cw' | 'rotate_ccw' | 'rotate_180' | 'soft_drop' | 'step'
export type Observation = {
  rows: Uint16Array
  active: number
  hold: number
  canHold: boolean
  holdUsed: boolean
  queue: number[]
  cheese: number
  survival?: boolean
  left: number
  placed: number
}

// Decode the same packed geometry used by the C++ search. Kicks already use +Y down.
const data = config.geometry
let offset = 1
const points = (n: number) => Array.from({ length: n }, (): Point => [data[offset++], data[offset++]])
export const shapes = Array.from(names, () => {
  const spawn = data[offset++],
    turns = data[offset++]
  const rotations = Array.from({ length: 4 }, () => ({
    cells: points(4),
    kicks: Array.from({ length: turns }, (_, i) => points(i === 2 ? 6 : 5)),
  }))
  return { spawn, rotations }
})
export const spawn = (piece: number): Pose => ({ piece, r: 0, x: shapes[piece].spawn, y: data[0] })
export const cells = (p: Pose) => shapes[p.piece].rotations[p.r].cells
export const key = (p: Move) =>
  `${+p.swap}:${cells(p)
    .map(([x, y]) => (p.y + y) * 10 + p.x + x)
    .sort((a, b) => a - b)}`

export function fits(rows: Uint16Array, p: Pose, x = p.x, y = p.y) {
  for (const [dx, dy] of cells(p)) {
    if (x + dx < 0 || x + dx >= 10 || y + dy < 0 || y + dy >= 40 || rows[y + dy] & (1 << (x + dx)))
      return false
  }
  return true
}
export function landing(rows: Uint16Array, p: Pose) {
  let y = p.y
  while (fits(rows, p, p.x, y + 1)) y++
  return y
}
const turns: Motion[] = ['rotate_cw', 'rotate_ccw', 'rotate_180']
export function move(rows: Uint16Array, p: Pose, action: Motion): Pose | null {
  const turn = turns.indexOf(action)
  if (turn >= 0) {
    if (p.piece === 3) return null
    const next = { ...p, r: (p.r + [1, 3, 2][turn]) % 4 }
    for (const [dx, dy] of shapes[p.piece].rotations[p.r].kicks[turn]) {
      if (fits(rows, next, p.x + dx, p.y + dy)) return { ...next, x: p.x + dx, y: p.y + dy }
    }
    return null
  }
  const x = p.x + Number(action === 'right') - Number(action === 'left')
  const y = action === 'soft_drop' ? landing(rows, p) : p.y + Number(action === 'step')
  if (x === p.x && y === p.y) return null
  return fits(rows, p, x, y) ? { ...p, x, y } : null
}

// Keep the Python root order, including translated rotations that share occupied cells.
const actions: Motion[] = ['left', 'right', 'soft_drop', 'step', ...turns]
export function placements(rows: Uint16Array, piece: number, swap: boolean): Move[] {
  const start = spawn(piece)
  if (!fits(rows, start)) return []
  const top = rows.findIndex(Boolean)
  start.y = Math.max(start.y, (top < 0 ? 40 : top) - 4)
  const visited = new Set<number>()
  const queue: Pose[] = []
  const add = (p: Pose) => {
    const id = (p.y * 16 + p.x) * 4 + p.r
    if (!visited.has(id)) {
      visited.add(id)
      queue.push(p)
    }
  }
  add(start)
  const rests: Move[] = []
  for (const p of queue) {
    if (!fits(rows, p, p.x, p.y + 1)) rests.push({ ...p, swap })
    for (const action of actions) {
      const next = move(rows, p, action)
      if (next) add(next)
    }
  }
  const unique = new Map<string, Move>()
  for (const p of rests.sort((a, b) => a.r - b.r || a.x - b.x || a.y - b.y)) {
    const id = key(p)
    if (!unique.has(id)) unique.set(id, p)
  }
  return [...unique.values()].sort((a, b) => a.y - b.y || a.x - b.x || a.r - b.r)
}

export type Game = {
  rows: Uint16Array
  tiles: Uint32Array
  piece: Pose
  hold: number
  canHold: boolean
  queue: number[]
  bag: number[]
  piecesSeed: number
  garbageSeed: number
  hole: number
  placed: number
  cheese: number
  survival: boolean
  left: number
  goal: number
  dug: number
  over: boolean
}
// WASM search expects a finite remaining count; endless races report a distant goal.
const endlessSearchLeft = 1_000_000
// Separate PRNG streams so holds and refill timing never influence each other.
function roll(g: Game, source: 'piecesSeed' | 'garbageSeed', limit: number) {
  let z = (g[source] = (g[source] + 0x6d2b79f5) | 0)
  z = Math.imul(z ^ (z >>> 15), z | 1)
  z ^= z + Math.imul(z ^ (z >>> 7), z | 61)
  return Math.floor((((z ^ (z >>> 14)) >>> 0) / 4294967296) * limit)
}
function deal(g: Game) {
  while (g.queue.length < 6) {
    if (!g.bag.length) g.bag = [0, 1, 2, 3, 4, 5, 6]
    g.queue.push(g.bag.splice(roll(g, 'piecesSeed', g.bag.length), 1)[0])
  }
  return g.queue.shift()!
}
function addCheese(g: Game) {
  if (g.rows[0]) g.over = true
  let hole = roll(g, 'garbageSeed', g.hole < 0 ? 10 : 9)
  if (g.hole >= 0 && hole >= g.hole) hole++
  g.hole = hole
  g.rows.copyWithin(0, 1)
  g.rows[39] = 1023 ^ (1 << hole)
  g.tiles.copyWithin(0, 10)
  g.tiles.fill(8, 390)
  g.tiles[390 + hole] = 0
  g.cheese++
}
function refill(g: Game, clear: boolean) {
  if (g.survival) return
  while (g.cheese < Math.min(g.left, clear ? 3 : 9)) addCheese(g)
}

// A timed rise moves the stack, not a piece floating above it. Lift a
// touching piece with its support, without resetting its lock delay.
export function rise(g: Game) {
  addCheese(g)
  if (!fits(g.rows, g.piece)) g.piece = { ...g.piece, y: g.piece.y - 1 }
  if (g.rows[19] || !fits(g.rows, g.piece)) g.over = true
}

export function createGame(mode: number | 'survival' = 100, seed = crypto.getRandomValues(new Uint32Array(1))[0]) {
  const goal = mode === 'survival' ? Infinity : mode
  const g: Game = {
    rows: new Uint16Array(40),
    tiles: new Uint32Array(400),
    piece: spawn(0),
    hold: -1,
    canHold: true,
    queue: [],
    bag: [],
    piecesSeed: seed,
    garbageSeed: seed ^ 0x137a628b,
    hole: -1,
    placed: 0,
    cheese: 0,
    survival: mode === 'survival',
    left: goal,
    goal,
    dug: 0,
    over: false,
  }
  refill(g, false)
  g.piece = spawn(deal(g))
  return g
}
export function observe(g: Game, infiniteHold = false): Observation {
  return {
    rows: g.rows,
    active: g.piece.piece,
    hold: g.hold,
    canHold: g.canHold || infiniteHold,
    holdUsed: !g.canHold,
    queue: g.queue,
    cheese: g.cheese,
    survival: g.survival,
    left: Number.isFinite(g.left) ? g.left : endlessSearchLeft,
    placed: g.placed,
  }
}
export function hold(g: Game, infiniteHold = false) {
  if (g.over || (!g.canHold && !infiniteHold)) return false
  const held = g.hold
  g.hold = g.piece.piece
  g.canHold = false
  g.piece = spawn(held < 0 ? deal(g) : held)
  g.over = !fits(g.rows, g.piece)
  return true
}
// Called only with a resting pose (player hard drop or reachable bot root).
export function lock(g: Game) {
  g.placed++
  let out = true
  for (const [dx, dy] of cells(g.piece)) {
    const x = g.piece.x + dx,
      y = g.piece.y + dy
    if (y >= 20) out = false
    g.rows[y] |= 1 << x
    // Placement ID keeps connected skins from joining distinct pieces of one color.
    g.tiles[y * 10 + x] = g.placed * 8 + g.piece.piece + 1
  }
  let lines = 0,
    digs = 0
  for (let y = 0; y < 40; y++) {
    if (g.rows[y] !== 1023) continue
    if (y >= 40 - g.cheese) digs++
    g.rows.copyWithin(1, 0, y)
    g.rows[0] = 0
    g.tiles.copyWithin(10, 0, y * 10)
    g.tiles.fill(0, 0, 10)
    lines++
  }
  g.left -= digs
  g.cheese -= digs
  g.dug += digs
  g.over = out || g.left <= 0
  if (!g.over) {
    refill(g, lines > 0)
    g.canHold = true
    g.piece = spawn(deal(g))
    if (!fits(g.rows, g.piece)) g.over = true
  }
  return { lines, digs }
}
