import { createSearch, flint, type Dispatch, type Job, type Partition } from './search.ts'

// Validate a tiny module returning a v128 before fetching the larger engine.
const simd = WebAssembly.validate(new Uint8Array([
  0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,8,1,6,0,65,0,253,15,11,
]))
const file = simd ? '../flint-simd.wasm' : '../flint.wasm'
const ready = fetch(new URL(file, self.location.href)).then(async (response) => {
  if (!response.ok) throw Error('Cannot load the WASM engine')
  const bytes = await response.arrayBuffer()
  return { bytes, search: await createSearch(bytes) }
})

type Helper = Dispatch & { rate(job: Job): boolean }

async function startWorker(bytes: ArrayBuffer): Promise<Helper | null> {
  const worker = new Worker(new URL('./forecast.worker.ts', import.meta.url), { type: 'module' })
  const started = Promise.withResolvers<boolean>()
  worker.onerror = () => started.resolve(false)
  worker.onmessage = ({ data }) => started.resolve(data)
  worker.postMessage(bytes)
  let active = await started.promise
  if (!active) {
    worker.terminate()
    return null
  }
  // One rating can overlap the next visible search. Send any subsequent
  // partition immediately, before its view into WASM memory can detach.
  let rating: Job | undefined
  let partition: ((data: Uint8Array | null) => void) | undefined
  worker.onmessage = ({ data }) => {
    if (data instanceof Uint8Array) {
      partition!(data)
      partition = undefined
    } else {
      rating = undefined
      self.postMessage(data)
    }
  }
  worker.onerror = () => {
    active = false
    worker.terminate()
    partition?.(null)
    if (rating) enqueue(rating)
  }
  const dispatch = async (part: Partition) => {
    if (!active) return null
    const result = Promise.withResolvers<Uint8Array | null>()
    partition = result.resolve
    // Cloning a subarray would copy the reactor's entire linear memory.
    const batch = part.batch.slice()
    worker.postMessage({ ...part, batch }, [batch.buffer])
    return result.promise
  }
  return Object.assign(dispatch, {
    rate(job: Job) {
      if (!active || rating) return false
      rating = job
      worker.postMessage(job)
      return true
    },
  })
}

// One coordinator reactor owns the current board until every partition returns.
// Leave CPU capacity for rendering and avoid spawning helpers for Intuitive.
const helpers = Math.min(3, Math.max(0, (navigator.hardwareConcurrency || 1) - 2))
let pool: Helper[] | undefined
let tail = Promise.resolve()
function enqueue(data: Job) {
  tail = tail.then(async () => {
    try {
      const { search, bytes } = await ready
      if (data.bot === flint && !pool) {
        const results = await Promise.allSettled(Array.from({ length: helpers }, () => startWorker(bytes)))
        pool = results.flatMap((r) => r.status === 'fulfilled' && r.value ? [r.value] : [])
      }
      self.postMessage(await search.solve(data, pool ?? []))
    } catch (error) {
      self.postMessage({ id: data.id, error: String(error) })
    }
  })
}

self.onmessage = ({ data }: MessageEvent<Job>) => {
  // Without a known best move the grader needs the full coach search.
  if (data.played && data.best && pool?.some((helper) => helper.rate(data))) return
  enqueue(data)
}
