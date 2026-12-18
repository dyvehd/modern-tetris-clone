import { useEffect, useRef, useState } from 'react'
import { History, X } from 'lucide-react'
import { changelog } from './changelog'
import type { Session } from './session'

const seenKey = 'changelogSeen'
type Seen = { checkedAt: number; through: string }

const latestAt = changelog.reduce(
  (latest, release) => (Date.parse(release.at) > Date.parse(latest) ? release.at : latest),
  changelog[0]?.at ?? '',
)
const timestamps = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' })

function readSeen(): Seen | undefined {
  try {
    const value = JSON.parse(localStorage.getItem(seenKey) ?? 'null') as Partial<Seen> | null
    if (value && typeof value.checkedAt === 'number' && typeof value.through === 'string')
      return { checkedAt: value.checkedAt, through: value.through }
  } catch {
    // Ignore corrupted or unavailable storage: treat it as never checked.
  }
}

function format(at: string) {
  return timestamps.format(new Date(at))
}

function Dialog({ close }: { close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current!.showModal()
  }, [])
  return (
    <dialog
      ref={ref}
      className="changelog-dialog"
      aria-label="Changelog"
      onCancel={close}
      onClick={(event) => {
        if (event.target === event.currentTarget) close()
      }}
    >
      <div className="row changelog-head">
        <h2>Changelog</h2>
        <button aria-label="Close changelog" onClick={close}>
          <X />
        </button>
      </div>
      <div className="changelog-body">
        {changelog.map((release, index) => (
          <section key={release.at} className="changelog-release">
            {index > 0 && <hr />}
            <h3>
              <time dateTime={release.at}>{format(release.at)}</time>
            </h3>
            <ul>
              {release.changes.map((change) => (
                <li key={change}>{change}</li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </dialog>
  )
}

export function Changelog({ session }: { session: Session }) {
  const [seen, setSeen] = useState(readSeen)
  const [open, setOpen] = useState(false)
  const unseen = !seen || Date.parse(latestAt) > Date.parse(seen.through)

  function show() {
    const next = { checkedAt: Date.now(), through: latestAt }
    try {
      localStorage.setItem(seenKey, JSON.stringify(next))
    } catch {
      // The changelog still opens when storage is unavailable.
    }
    session.release()
    session.modal = true
    setSeen(next)
    setOpen(true)
  }
  function close() {
    session.modal = false
    setOpen(false)
  }

  return (
    <>
      <button
        className="floating-changelog"
        aria-label={unseen ? 'Changelog, new updates' : 'Changelog'}
        title={unseen ? 'Changelog · New updates' : 'Changelog'}
        onClick={show}
      >
        <History />
        Changelog
        {unseen && <span className="unseen-dot" aria-hidden="true" />}
      </button>
      {open && <Dialog close={close} />}
    </>
  )
}
