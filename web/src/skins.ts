import { unzipSync } from 'fflate'

export const builtins = ['Flat', 'GDlike', 'Mars HD']
export type Format = 'Auto' | 'Connected' | 'Atlas' | 'Strip' | 'Jstris' | 'Jstris connected'
export const formats: Format[] = ['Auto', 'Connected', 'Atlas', 'Strip', 'Jstris', 'Jstris connected']
export type Pack = { name: string; image?: Blob; format?: Format; sounds?: Partial<Record<Cue, Blob>> }
const db = Promise.withResolvers<IDBDatabase>()
const req = indexedDB.open('obsidian', 1)
req.onupgradeneeded = () => req.result.createObjectStore('packs', { keyPath: 'name' })
req.onsuccess = () => db.resolve(req.result)
req.onerror = () => db.reject(req.error)
export async function packs(change?: Pack | string) {
  const store = (await db.promise).transaction('packs', 'readwrite').objectStore('packs')
  if (typeof change === 'string') store.delete(change)
  else if (change) store.put(change)
  const all = store.getAll(IDBKeyRange.lowerBound(''))
  const { promise, resolve, reject } = Promise.withResolvers<Pack[]>()
  store.transaction.oncomplete = () => resolve(all.result)
  store.transaction.onabort = () => reject(store.transaction.error)
  return promise
}

// Pack names are strings. Reserve a numeric key for the single background.
export async function backgroundImage(change?: File | null): Promise<File | undefined> {
  const store = (await db.promise)
    .transaction('packs', change === undefined ? 'readonly' : 'readwrite')
    .objectStore('packs')
  const read = change === undefined ? store.get(0) : undefined
  if (change === null) store.delete(0)
  else if (change) store.put({ name: 0, file: change })
  return new Promise((resolve, reject) => {
    store.transaction.oncomplete = () => resolve(read ? read.result?.file : change ?? undefined)
    store.transaction.onabort = () => reject(store.transaction.error)
  })
}

// Tile codes: Z L O S I J T, disabled hold, garbage. Edges: N E S W.
const order = [4, 5, 1, 2, 3, 6, 0, 8]
const connected = [12, 15, 0, 3, 13, 14, 1, 2, 8, 11, 4, 7, 9, 10, 5, 6]
const corners: Record<number, number> = { 6: 16, 3: 17, 13: 18, 14: 19, 12: 20, 9: 21, 7: 22, 11: 23 }
export type Sheet = { image: ImageBitmap; format: Format | 'Rim' }
export async function loadSheet(name: string, list: Pack[]): Promise<Sheet> {
  const pack = list.find((p) => p.name === name)
  if (name === 'Flat') {
    // I J L O S T Z, garbage. Lower row continues the fill under a connected cell.
    const fills = ['#3ba4db', '#1158aa', '#f37d23', '#f6ca35', '#46b042', '#8b3399', '#e8455a', '#7b7b7b']
    const rims = ['#62e6fb', '#368aea', '#fdb151', '#fcfd71', '#7ef573', '#d251e1', '#fb7671', '#d6d8d7']
    const canvas = new OffscreenCanvas(fills.length * 48, 96)
    const ctx = canvas.getContext('2d')!
    fills.forEach((color, i) => {
      ctx.fillStyle = color
      ctx.fillRect(i * 48, 0, 48, 96)
      ctx.fillStyle = rims[i]
      ctx.fillRect(i * 48, 0, 48, 7)
    })
    return { image: canvas.transferToImageBitmap(), format: 'Rim' }
  }
  const file = name === 'Mars HD' ? 'mars' : 'gdlike'
  const blob = pack?.image ?? (await (await fetch(`./skins/${file}.png`)).blob())
  const image = await createImageBitmap(blob)
  const { width: w, height: h } = image
  let format = pack?.format ?? 'Auto'
  if (format === 'Auto') {
    if (w === 9 * h) format = 'Jstris'
    else if (w * 20 === 9 * h) format = 'Jstris connected'
    else if (w === h) format = w >= 1024 || /connected/i.test(name) ? 'Connected' : 'Atlas'
    else if (w / h >= 12 && w / h <= 12.5) format = 'Strip'
  }
  if (format === 'Auto' || w * h > 16777216) {
    image.close()
    throw Error('Choose a static 9- or 12-tile strip or square atlas (up to 16 MP).')
  }
  return { image, format }
}
export function tile(
  ctx: CanvasRenderingContext2D,
  sheet: Sheet,
  piece: number,
  mask: number,
  x: number,
  y: number,
  size: number,
) {
  const { image, format } = sheet,
    w = image.width,
    i = order[piece]
  let sx = 0,
    sy = 0,
    span = image.height
  switch (format) {
    case 'Rim':
      span = 48
      sx = piece * span
      sy = mask & 8 ? span : 0
      break
    case 'Jstris':
      sx = (piece === 7 ? 0 : i + 2) * span
      break
    case 'Jstris connected':
      span = w / 9
      sx = (piece === 7 ? 0 : i + 2) * span
      sy = ((mask >> 3) | (mask & 2) | ((mask & 1) << 2) | ((mask & 4) << 1)) * span
      break
    case 'Strip':
      sx = (i * w) / 12
      break
    case 'Atlas':
      span = (w * 3) / 16
      sx = (i % 5) * span
      sy = Math.floor(i / 5) * span
      break
    case 'Connected': {
      span = (w * 3) / 64
      const frame = (piece === 3 || piece === 7 ? undefined : corners[mask]) ?? connected[mask]
      sx = ((piece === 7 ? 4 : i % 4) * 4 + (frame % 4)) * span
      sy = ((i >= 4 && i < 8 ? 6 : 0) + Math.floor(frame / 4)) * span
      break
    }
  }
  ctx.drawImage(image, sx, sy, span, span, x, y, size, size)
}

const effects = {
  move: 'click_003',
  rotate: 'click_001',
  hold: null,
  drop: 'drop_002',
  clear: 'glass_003',
  win: 'confirmation_002',
  lose: 'error_002',
  undo: null,
}
export type Cue = keyof typeof effects
export const cues = Object.keys(effects) as Cue[]
const aliases: Record<string, Cue> = {
  harddrop: 'drop',
  lock: 'drop',
  shift: 'move',
  rotatecw: 'rotate',
  rotateccw: 'rotate',
  clearline: 'clear',
  lineclear: 'clear',
  clear1: 'clear',
  single: 'clear',
  victory: 'win',
  topout: 'lose',
  gameover: 'lose',
}

// Some embedded WebKit builds have Web Audio but no system WAV decoder.
// Read PCM16 directly for the bundled cues; delegate other codecs to Web Audio.
function decode(context: AudioContext, bytes: ArrayBuffer) {
  const view = new DataView(bytes)
  if (
    bytes.byteLength >= 44 &&
    view.getUint32(0) === 0x52494646 &&
    view.getUint32(8) === 0x57415645 &&
    view.getUint32(12) === 0x666d7420 &&
    view.getUint16(20, true) === 1 &&
    view.getUint16(34, true) === 16
  ) {
    const channels = view.getUint16(22, true),
      rate = view.getUint32(24, true)
    for (let i = 12; i + 8 <= bytes.byteLength; ) {
      const size = view.getUint32(i + 4, true)
      if (
        view.getUint32(i) === 0x64617461 &&
        i + 8 + size <= bytes.byteLength &&
        (channels === 1 || channels === 2)
      ) {
        const buffer = context.createBuffer(channels, Math.floor(size / (2 * channels)), rate)
        for (let ch = 0; ch < channels; ch++) {
          const samples = buffer.getChannelData(ch)
          for (let j = 0; j < samples.length; j++)
            samples[j] = view.getInt16(i + 8 + 2 * (j * channels + ch), true) / 32768
        }
        return buffer
      }
      i += 8 + size + (size % 2)
    }
  }
  return context.decodeAudioData(bytes)
}
export class AudioBank {
  context?: AudioContext
  buffers = new Map<Cue, AudioBuffer>()
  volume = 0.42
  unlock() {
    this.context ??= new AudioContext()
    if (this.context.state === 'suspended') void this.context.resume()
    return this.context
  }
  async load(pack?: Pack) {
    const context = (this.context ??= new AudioContext())
    const buffers = new Map<Cue, AudioBuffer>()
    await Promise.all(
      cues.map(async (cue) => {
        const custom = pack?.sounds?.[cue]
        const bundled = effects[cue]
        if (!custom && !bundled) return
        const file = custom ?? (await fetch(`./audio/${bundled}.wav`))
        buffers.set(cue, await decode(context, await file.arrayBuffer()))
      }),
    )
    return buffers
  }
  play(cue: Cue) {
    const c = this.context,
      buffer = this.buffers.get(cue)
    if (!this.volume || !buffer || !c || c.state !== 'running') return
    const source = c.createBufferSource(),
      gain = c.createGain()
    source.buffer = buffer
    gain.gain.value = this.volume * (cue === 'move' ? 0.25 : 0.72)
    source.connect(gain).connect(c.destination)
    source.start()
  }
}

// Packs contain data, never scripts. Extract only supported files within the size cap.
export async function importPack(files: File[], format: Format, assign?: Cue) {
  const pack: Pack = { name: files[0].name, format }
  const sounds: Partial<Record<Cue, Blob>> = {}
  let total = 0
  function accept(path: string, blob: Blob) {
    const file = path.split('/').at(-1)!
    if (file.startsWith('.') || path.includes('__MACOSX')) return
    if (/\.(png|webp|jpe?g)$/i.test(file) && !/ghost|preview/i.test(file)) {
      if (!pack.image || /mino/i.test(file)) pack.image = blob
    } else if (/\.(mp3|wav|ogg|m4a|flac)$/i.test(file)) {
      const id = file
        .replace(/\.[^.]+$/, '')
        .toLowerCase()
        .replace(/[^a-z0-9]/g, '')
      const cue = assign ?? cues.find((c) => c === id) ?? aliases[id]
      if (cues.includes(cue)) sounds[cue] = blob
    }
  }
  for (const file of files) {
    total += file.size
    if (total > 64 * 1024 * 1024) throw Error('Pack exceeds 64 MB.')
    if (!/\.zip$/i.test(file.name)) {
      accept(file.name, file)
      continue
    }
    const entries = unzipSync(new Uint8Array(await file.arrayBuffer()), {
      filter: (entry) => {
        if (!/\.(png|webp|jpe?g|mp3|wav|ogg|m4a|flac)$/i.test(entry.name)) return false
        total += entry.originalSize
        if (total > 64 * 1024 * 1024) throw Error('Expanded pack exceeds 64 MB.')
        return true
      },
    })
    for (const [path, bytes] of Object.entries(entries))
      accept(path, new Blob([bytes as Uint8Array<ArrayBuffer>]))
  }
  if (Object.keys(sounds).length) pack.sounds = sounds
  if (!pack.image && !pack.sounds)
    throw Error('No recognized sheet or sound names. Assign an individual sound below.')
  return pack
}
