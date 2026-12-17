import { createSearch, type Job } from './search.ts'

const ready = fetch(new URL('../flint.wasm', self.location.href)).then(async (response) => {
  if (!response.ok) throw Error('Cannot load the WASM engine')
  return createSearch(await response.arrayBuffer())
})
self.onmessage = async ({ data }: MessageEvent<Job>) => {
  try {
    const search = await ready
    self.postMessage(search(data))
  } catch (error) {
    self.postMessage({ id: data.id, error: String(error) })
  }
}
