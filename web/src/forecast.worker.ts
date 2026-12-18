import { createSearch, type Job, type Partition } from './search.ts'

self.onmessage = async ({ data }: MessageEvent<ArrayBuffer>) => {
  const search = await createSearch(data).catch(() => null)
  if (!search) return self.postMessage(false)
  self.onmessage = ({ data }: MessageEvent<Partition | Job>) => {
    if ('batch' in data) {
      const result = search.run(data).slice()
      self.postMessage(result, { transfer: [result.buffer] })
    } else self.postMessage(search(data))
  }
  self.postMessage(true)
}
