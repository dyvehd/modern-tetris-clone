import config from './generated.json' with { type: 'json' }
import {
  createGame,
  fits,
  hold,
  landing,
  lock,
  move,
  observe,
  rise,
  type Game,
  type Move,
  type Motion,
} from './engine'
import { bots, flint, gradeLabels, HintPlan, type Grade, type Job, type PlanStep, type Reply } from './search'
import { AudioBank, builtins } from './skins'

export const commands = {
  left: 'Left',
  right: 'Right',
  soft_drop: 'Soft drop',
  hard_drop: 'Hard drop',
  rotate_cw: 'Rotate CW',
  rotate_ccw: 'Rotate CCW',
  rotate_180: 'Rotate 180°',
  hold: 'Hold',
  hint: 'Temporary hint',
  step: 'Down one',
  undo: 'Undo',
  redo: 'Redo',
  pause: 'Pause',
  restart: 'Restart',
}
export type Command = keyof typeof commands
export type Keys = Record<Command, string>
export const bindings: Keys = {
  ...config.keys,
  hint: 'backquote',
  step: 'period',
  undo: 'ctrl+z',
  redo: 'ctrl+y',
}
const names: Record<string, string> = {
  ArrowLeft: 'left',
  ArrowRight: 'right',
  ArrowDown: 'down',
  ArrowUp: 'up',
  ShiftLeft: 'lshift',
  ShiftRight: 'rshift',
  ControlLeft: 'lctrl',
  ControlRight: 'rctrl',
  AltLeft: 'lalt',
  AltRight: 'ralt',
  Period: 'period',
  Comma: 'comma',
  Enter: 'return',
  Slash: 'slash',
  Backquote: 'backquote',
  BracketLeft: 'leftbracket',
  BracketRight: 'rightbracket',
  Quote: 'quote',
  Equal: 'equals',
  NumpadEnter: 'kp_enter',
  NumpadDecimal: 'kp_period',
}
export function keyName(e: KeyboardEvent) {
  if (e.ctrlKey && e.code === 'KeyZ') return 'ctrl+z'
  if (e.ctrlKey && e.code === 'KeyY') return 'ctrl+y'
  return (
    names[e.code] ??
    e.code
      .replace(/^(Key|Digit)/, '')
      .replace(/^Numpad/, 'kp')
      .toLowerCase()
  )
}
export function commandFor(keys: Keys, name: string) {
  return (Object.keys(commands) as Command[]).find((cmd) =>
    keys[cmd]
      .split(',')
      .some((k) => k === name || (['ctrl', 'shift', 'alt'].includes(k) && name.slice(1) === k)),
  )
}
export const instantSdf = 41
// Max is event-driven in live play. In review it advances one move per tick.
export const maxPlayback = 60
export const initial = {
  keys: bindings,
  das: config.das,
  arr: config.arr,
  sdf: config.sdf || instantSdf,
  infiniteHold: false,
  bot: flint,
  pps: 2,
  cheeseInterval: 1,
  hint: true,
  idleHint: false,
  idleHintSeconds: 5,
  flash: true,
  grades: true,
  retry: false,
  retryOn: ['Mistake', 'Blunder'] as string[],
  skin: builtins[0],
  sound: 'Interface',
  volume: 0.42,
  grid: 11,
  board: 100,
  ghost: 100,
  zoom: 100,
  focusMode: false,
  sidePanel: true,
  visibility: 100,
  blur: 0,
}
export type Settings = typeof initial
export type Turn = {
  before: Game
  undoBefore?: Game
  after: Game
  played: Move
  lines: number
  digs: number
  tick: number
  bot: number
  best?: Move
  grade?: Grade
  auto: boolean
}
type Feedback = { id: number; label: string }

const preferences = JSON.parse(localStorage.getItem('controls') ?? '{}')
if (preferences.skin === 'GDlike · Dusk') delete preferences.skin
if (!Object.hasOwn(bots, preferences.bot)) preferences.bot = flint
for (const k of ['grid', 'ghost'] as const)
  if (typeof preferences[k] === 'boolean') preferences[k] = preferences[k] ? initial[k] : 0
if (Array.isArray(preferences.retryOn))
  preferences.retryOn = gradeLabels.filter((label: string) => preferences.retryOn.includes(label))
else delete preferences.retryOn

export class Session {
  settings: Settings = { ...initial, ...preferences, keys: { ...bindings, ...preferences.keys } }
  audio = new AudioBank()
  game = createGame()
  start = structuredClone(this.game)
  private opening = this.start
  private intervalStart = 0
  history: Turn[] = []
  private sessions: Turn[][] = [this.history]
  private sessionIndex = 0
  private redoStack: { turn: Turn; session: number }[] = []
  review = -1
  alternative = false
  replaying = false
  paused = false
  auto = false
  modal = false
  ticks = 0
  message = ''
  error = ''
  advice?: Move
  original?: Move
  private repeatHold?: { before: Game; best?: Move }
  feedback?: Feedback
  private feedbackTurn?: Turn
  manualPlan: PlanStep[] = []
  manualDepth = 0
  manualUntil = 0
  private idleTicks = 0
  private hintPlan?: HintPlan
  private hintRequest?: number
  private clock = 0
  private request = 0
  private worker = new Worker(new URL('./coach.worker.ts', import.meta.url), { type: 'module' })
  private pending = new Map<number, (r: Reply) => void>()
  private current = 0
  private queuedStep = false
  private grounded = false
  private resets = 0
  private timer = 0
  private lowest = this.game.piece.y
  private charge = 0
  private dropCharge = 0
  private held = new Map<string, Command>()
  private inputs: Command[] = []
  update = () => {
    window.dispatchEvent(new Event('trainer-change'))
  }

  constructor() {
    this.audio.volume = this.settings.volume
    this.worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      const apply = this.pending.get(data.id)
      if (!apply) return
      this.pending.delete(data.id)
      if (data.error) {
        this.error = data.error
        this.auto = this.queuedStep = false
      } else apply(data)
      // Only the current piece's answer can advance play. A grade or
      // projected hint may arrive while the next decision is pending.
      if (data.id === this.current && this.liveMax && this.ticks && this.advice) {
        this.clock = 0
        this.finish(this.advice)
        return
      }
      this.update()
    }
    this.worker.onerror = () => {
      this.error = 'Analysis worker failed'
      this.auto = false
      this.update()
    }
    this.ask()
  }
  private submit(job: Omit<Job, 'id'>, apply: (reply: Reply) => void) {
    const id = ++this.request
    this.pending.set(id, apply)
    this.worker.postMessage({ ...job, id })
    return id
  }
  private ask(refresh = false) {
    const g = this.game
    this.advice = undefined
    if (refresh && !g.over) this.manualPlan = []
    else this.clearManualHint()
    if (this.hintRequest) this.pending.delete(this.hintRequest)
    this.hintRequest = undefined
    this.hintPlan = undefined
    if (g.canHold) this.original = undefined
    this.pending.delete(this.current)
    if (g.over) return
    const id = this.submit({ state: observe(g, this.settings.infiniteHold), bot: this.settings.bot }, ({ best }) => {
      if (id !== this.current) return
      this.advice = best
      if (g.canHold) this.original = best
      if (best && this.manualDepth) this.showHint(best)
    })
    this.current = id
  }
  private clearManualHint() {
    this.manualPlan = []
    this.manualDepth = 0
    this.manualUntil = 0
  }
  private triggerHint() {
    if (this.frozen || (this.auto && !this.waitingForCheese) || this.queuedStep) return
    const now = performance.now()
    if (this.manualUntil && now >= this.manualUntil) this.clearManualHint()
    this.manualDepth = Math.min(1 + this.game.queue.length, this.manualDepth + 1)
    this.manualUntil = now + 4500
    if (this.advice) this.showHint(this.advice)
    this.update()
  }
  private showHint(best: Move) {
    if (!this.hintPlan) {
      const plan = (this.hintPlan = new HintPlan())
      const bot = this.settings.bot
      // Queue one search at a time so a new piece can cancel the rest.
      const extend = (state: Job['state'], move: Move) => {
        const next = plan.append(state, move, bot)
        if (!next) return
        this.hintRequest = this.submit({ state: next, bot }, ({ best }) => {
          this.hintRequest = undefined
          if (!best) return
          extend(next, best)
          if (this.manualDepth > this.manualPlan.length && performance.now() < this.manualUntil)
            this.revealHints()
        })
      }
      extend(observe(this.game, this.settings.infiniteHold), best)
      if (!this.manualUntil) this.manualUntil = performance.now() + 4500
    }
    this.revealHints()
  }
  private revealHints() {
    const steps = this.hintPlan!.steps
    const count = Math.min(this.manualDepth, steps.length)
    if (count !== this.manualPlan.length) this.manualPlan = steps.slice(0, count)
  }
  configure(patch: Partial<Settings>) {
    const { bot, infiniteHold, cheeseInterval } = this.settings
    this.settings = { ...this.settings, ...patch }
    if (this.settings.cheeseInterval !== cheeseInterval) this.intervalStart = this.ticks
    localStorage.setItem('controls', JSON.stringify(this.settings))
    this.audio.volume = this.settings.volume
    if (!this.settings.flash) this.feedback = this.feedbackTurn = undefined
    if (this.settings.bot !== bot) {
      this.original = undefined
      if (this.repeatHold) this.repeatHold.best = undefined
      this.ask()
    } else if (!this.game.canHold && this.settings.infiniteHold !== infiniteHold) {
      this.ask()
    }
    this.update()
  }
  private resetPiece(afterHold = false) {
    if (!afterHold) {
      this.repeatHold = undefined
      this.idleTicks = 0
    }
    this.dropCharge = 0
    this.grounded = false
    this.resets = this.timer = 0
    this.lowest = this.game.piece.y
    const best = this.advice
    if (afterHold && best?.swap && !this.game.over) {
      // The swap is done, but the landing and the pre-Hold grading baseline stay the same.
      this.advice = { ...best, swap: false }
      if (this.hintPlan) this.hintPlan.steps[0].swap = false
    } else this.ask()
  }
  restart(goal: number | 'survival' = this.game.survival ? 'survival' : this.game.goal) {
    this.redoStack.length = 0
    this.sessions.length = this.sessionIndex + 1
    // Survival history belongs to one run and one garbage sequence.
    if (this.game.survival || goal === 'survival') {
      this.history = []
      this.sessions = [this.history]
      this.sessionIndex = 0
    } else if (this.history.length) {
      this.sessions.push([])
      this.sessionIndex = this.sessions.length - 1
      this.history = this.sessions[this.sessionIndex]
    }
    this.game = createGame(goal)
    this.start = structuredClone(this.game)
    this.opening = this.start
    this.intervalStart = this.ticks = this.clock = 0
    this.review = -1
    this.message = this.error = ''
    this.auto = this.queuedStep = this.paused = this.replaying = false
    this.release()
    this.pending.clear()
    this.feedback = this.feedbackTurn = undefined
    this.resetPiece()
    this.update()
  }
  seek(i: number) {
    this.release()
    this.queuedStep = this.auto = this.replaying = false
    this.clock = 0
    this.alternative = false
    this.review = i
    this.feedback = this.feedbackTurn = undefined
    this.clearManualHint()
    this.update()
  }
  undo() {
    while (!this.history.length && this.sessionIndex > 0) {
      this.sessionIndex--
      this.history = this.sessions[this.sessionIndex]
    }
    const previous = this.history.pop()
    if (!previous) return
    this.redoStack.push({ turn: previous, session: this.sessionIndex })
    // Survival's pre-move grading board includes rises since the last
    // lock. Restore the last lock itself, including both random streams.
    this.start = previous.before.survival
      ? this.history.at(-1)?.after ?? this.opening
      : previous.undoBefore ?? previous.before
    this.game = structuredClone(this.start)
    if (!this.game.survival) this.ticks = this.history.at(-1)?.tick ?? 0
    this.paused = false
    this.seek(-1)
    this.message = ''
    this.audio.play('undo')
    this.resetPiece()
    this.update()
  }
  redo() {
    const entry = this.redoStack.pop()
    if (!entry) return
    this.sessionIndex = entry.session
    this.history = this.sessions[this.sessionIndex]
    this.history.push(entry.turn)
    this.start = entry.turn.after
    this.game = structuredClone(entry.turn.after)
    if (!this.game.survival) this.ticks = entry.turn.tick
    this.paused = false
    this.seek(-1)
    this.message = ''
    this.audio.play(entry.turn.lines ? 'clear' : 'drop')
    this.resetPiece()
    this.update()
  }
  private rate(turn: Turn, retry: boolean) {
    this.submit(
      { state: observe(turn.before, !!turn.undoBefore), played: turn.played, bot: turn.bot, best: turn.best },
      (reply) => {
        turn.best = reply.best
        turn.grade = reply.grade
        if (this.history.at(-1) !== turn) return
        const showFeedback = this.feedbackTurn === turn
        if (
          retry &&
          this.settings.retry &&
          !turn.auto &&
          this.review === -1 &&
          this.settings.retryOn.includes(turn.grade!.label)
        ) {
          this.undo()
          this.message = `${turn.grade!.label} · Try again`
        }
        if (showFeedback && turn.grade) {
          this.feedback = { id: reply.id, label: turn.grade.label }
          this.feedbackTurn = undefined
        }
      },
    )
  }
  private swap() {
    const g = this.game
    const { infiniteHold } = this.settings
    if (infiniteHold && !g.canHold && !g.over) {
      // A repeat swaps the current pair, not the pair from the start of the turn.
      this.repeatHold = { before: structuredClone(g), best: this.advice }
    }
    return hold(g, infiniteHold)
  }
  private finish(botMove?: Move) {
    const g = this.game
    if (botMove) {
      if (botMove.swap) this.swap()
      g.piece = botMove
    }
    const played: Move = { ...g.piece, y: landing(g.rows, g.piece), swap: !g.canHold }
    g.piece = played
    const locked = lock(g)
    const after = structuredClone(g)
    const turn: Turn = {
      before: this.repeatHold?.before ?? this.start,
      undoBefore: this.repeatHold ? this.start : undefined,
      after,
      played,
      tick: this.ticks,
      auto: !!botMove,
      best: this.repeatHold ? this.repeatHold.best : this.original,
      bot: this.settings.bot,
      ...locked,
    }
    this.redoStack.length = 0
    this.sessions.length = this.sessionIndex + 1
    this.history.push(turn)
    this.audio.play(g.over ? (g.left ? 'lose' : 'win') : turn.lines ? 'clear' : 'drop')
    this.message = ''
    this.feedback = undefined
    this.feedbackTurn = this.settings.flash && !turn.auto ? turn : undefined
    if (this.settings.grades || this.feedbackTurn) this.rate(turn, this.settings.retry)
    this.start = after
    this.resetPiece()
    if (g.over) this.auto = false
    this.update()
  }
  get frozen() {
    return this.modal || this.review >= 0 || this.paused || this.game.over
  }
  get waitingForCheese() {
    return this.auto && this.game.survival && !this.game.cheese
  }
  get liveMax() {
    return this.auto && !this.queuedStep && this.settings.pps === maxPlayback
      && !this.waitingForCheese && !this.frozen && !document.hidden
  }
  get showIdleHint() {
    return this.settings.idleHint && !this.frozen && !this.auto && !this.queuedStep
      && this.idleTicks >= Math.ceil(this.settings.idleHintSeconds * 60)
  }
  release() {
    this.held.clear()
    this.inputs = []
    this.charge = 0
    this.dropCharge = 0
  }
  private direction() {
    let dir: Command | undefined
    for (const cmd of this.held.values()) if (cmd === 'left' || cmd === 'right') dir = cmd
    return dir
  }
  press(code: string, cmd: Command) {
    if (this.modal || this.held.has(code)) return
    if (cmd === 'restart') {
      this.restart()
      return
    }
    if (cmd === 'pause') {
      if (this.review >= 0) this.seek(-1)
      else {
        this.paused = !this.paused
        this.release()
        this.update()
      }
      return
    }
    if (cmd === 'undo') {
      this.undo()
      return
    }
    if (cmd === 'redo') {
      this.redo()
      return
    }
    if (cmd === 'hint') {
      this.triggerHint()
      return
    }
    if (this.frozen || this.auto || this.queuedStep) return
    const already = [...this.held.values()].includes(cmd)
    this.held.set(code, cmd)
    if (!already) this.inputs.push(cmd)
  }
  lift(code: string) {
    const prior = this.direction()
    if (this.held.get(code) === 'soft_drop') this.dropCharge = 0
    this.held.delete(code)
    const dir = this.direction()
    if (dir && dir !== prior) this.inputs.push(dir)
  }
  stepBot() {
    this.seek(-1)
    this.paused = false
    this.queuedStep = true
  }
  private apply(action: Motion) {
    const g = this.game,
      p = move(g.rows, g.piece, action)
    if (!p) return false
    if (action !== 'soft_drop' && action !== 'step' && this.grounded && this.resets < 15) {
      this.timer = 0
      this.resets++
    }
    if (p.y > this.lowest) {
      this.lowest = p.y
      this.timer = this.resets = 0
    }
    g.piece = p
    this.grounded = !fits(g.rows, p, p.x, p.y + 1)
    return true
  }
  private survivalRise() {
    const g = this.game
    const y = g.piece.y
    rise(g)
    this.lowest += g.piece.y - y
    this.grounded = !fits(g.rows, g.piece, g.piece.x, g.piece.y + 1)
    // Grade against the new board, retaining the original pre-hold queue.
    // Never mutate an earlier turn's saved afterstate.
    this.start = structuredClone(this.start)
    rise(this.start)
    if (this.repeatHold) {
      rise(this.repeatHold.before)
      this.repeatHold.best = undefined
    }
    this.original = undefined
    if (g.over) {
      this.auto = this.queuedStep = false
      this.audio.play('lose')
    }
    this.ask(true)
    this.update()
  }
  private playbackDue(ready: boolean) {
    // Keep fractional progress without banking missed pieces while waiting.
    this.clock += this.settings.pps
    if (!ready) {
      this.clock = Math.min(60 - this.settings.pps, this.clock)
      return false
    }
    if (this.clock < 60) return false
    this.clock -= 60
    return true
  }
  tick() {
    if (this.modal) return
    if (this.manualUntil && performance.now() >= this.manualUntil) {
      this.clearManualHint()
      this.update()
    }
    if (this.replaying && this.review >= 0) {
      if (this.playbackDue(true)) {
        if (this.review + 1 < this.history.length) this.review++
        else this.replaying = false
        this.update()
      }
      return
    }
    if (this.frozen) return
    if (this.game.survival || this.ticks || this.inputs.length || this.auto || this.queuedStep)
      this.ticks++
    if (this.game.survival && (this.ticks - this.intervalStart) % Math.round(this.settings.cheeseInterval * 60) === 0) {
      this.survivalRise()
      if (this.game.over) return
    }
    if (this.auto || this.queuedStep) {
      // Keep elapsed time on the simulation clock. This path also consumes
      // advice already available when starting or resuming Max playback.
      if (this.game.survival && this.ticks % 6 === 0) this.update()
      if (this.waitingForCheese) {
        this.clock = 0
        return
      }
      if ((this.queuedStep || this.playbackDue(!!this.advice)) && this.advice) {
        if (this.queuedStep) this.clock = 0
        this.queuedStep = false
        this.finish(this.advice)
      }
      return
    }
    const dir = this.direction(),
      das = Math.max(1, Math.round(this.settings.das * 0.06)),
      arr = Math.round(this.settings.arr * 0.06)
    let shifted = false,
      changed = false,
      sound = false
    const keys = this.inputs
    if (keys.length) this.inputs = []
    let tappedDrop = false
    for (const cmd of keys) {
      if (cmd === 'hard_drop') {
        this.finish()
        return
      }
      if (cmd === 'hold') {
        if (this.swap()) {
          this.audio.play('hold')
          this.resetPiece(true)
          changed = true
        }
      } else {
        if (cmd === 'soft_drop') {
          tappedDrop = true
          this.dropCharge = 0
          if (this.apply(this.settings.sdf === instantSdf ? 'soft_drop' : 'step')) changed = true
          continue
        }
        if (cmd === 'left' || cmd === 'right') {
          this.charge = 0
          shifted = true
        }
        if (this.apply(cmd as Motion)) {
          if (cmd.startsWith('rotate')) this.audio.play('rotate')
          else sound = true
          changed = true
        }
      }
    }
    if (dir && !shifted && ++this.charge >= das && (!arr || (this.charge - das) % arr === 0)) {
      for (let i = 0; i < (arr ? 1 : 10); i++) {
        if (!this.apply(dir as Motion)) break
        sound = changed = true
      }
    }
    if (sound) this.audio.play('move')
    if (!tappedDrop) {
      for (const cmd of this.held.values()) {
        if (cmd !== 'soft_drop') continue
        if (this.settings.sdf === instantSdf) {
          if (this.apply('soft_drop')) changed = true
        } else {
          this.dropCharge += this.settings.sdf
          if (this.dropCharge >= 60) {
            this.dropCharge -= 60
            if (this.apply('step')) changed = true
          }
        }
        break
      }
    }
    if (!this.game.over && this.grounded && ++this.timer >= 30) {
      this.finish()
      return
    }
    this.idleTicks++
    if (this.settings.idleHint && this.idleTicks === Math.ceil(this.settings.idleHintSeconds * 60))
      changed = true
    if (changed || (this.ticks && this.ticks % 6 === 0)) this.update()
  }
}
