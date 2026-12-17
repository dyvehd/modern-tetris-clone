import { useEffect, useRef, useState } from 'react'
import { Music2, Trash2, Upload, X } from 'lucide-react'
import config from './generated.json' with { type: 'json' }
import { bindings, commands, instantSdf, keyName, type Command, type Session } from './session'
import {
  backgroundImage,
  builtins,
  cues,
  formats,
  importPack,
  loadSheet,
  packs,
  type Cue,
  type Format,
  type Pack,
  type Sheet,
} from './skins'
import { Mini } from './Board'

type Library = {
  list: Pack[]
  setList: (next: Pack[]) => void
  skin?: Sheet
  background?: string
  setBackground: (file?: File) => void
  error: string
  setError: (message: string) => void
}
export function Switch({
  label,
  on,
  change,
  disabled = false,
}: {
  label: string
  on: boolean
  change: () => void
  disabled?: boolean
}) {
  return (
    <button className="switch row" role="switch" aria-checked={on} onClick={change} disabled={disabled}>
      {label}
      <span />
    </button>
  )
}
function Slider({ label, value, change, min = 0, max = 100, unit = '%' }: {
  label: string
  value: number
  change: (value: number) => void
  min?: number
  max?: number
  unit?: string
}) {
  const [draft, setDraft] = useState<string>()
  return (
    <div className="slider">
      <span>{label}</span>
      <input type="range" aria-label={label} min={min} max={max} value={value}
        onChange={(e) => change(e.target.valueAsNumber)} />
      <input type="number" aria-label={`${label} value`} min={min} max={max} value={draft ?? value}
        onChange={(e) => {
          setDraft(e.target.value)
          if (e.target.value && e.target.validity.valid) change(e.target.valueAsNumber)
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur()
        }}
        onBlur={(e) => {
          const n = e.target.valueAsNumber
          if (Number.isFinite(n)) change(Math.max(min, Math.min(max, Math.round(n))))
          setDraft(undefined)
        }} />
      <span>{unit}</span>
    </div>
  )
}

export function useLibrary(s: Session) {
  const [list, setList] = useState<Pack[]>()
  const [skin, setSkin] = useState<Sheet>()
  const [file, setBackground] = useState<File>()
  const [background, setUrl] = useState<string>()
  const [error, setError] = useState('')
  const { skin: name, sound } = s.settings
  useEffect(() => {
    void backgroundImage().then(setBackground).catch((e) => setError(String(e)))
    packs()
      .then(setList)
      .catch((e) => {
        setList([])
        setError(String(e))
      })
  }, [])
  useEffect(() => {
    const url = file && URL.createObjectURL(file)
    setUrl(url)
    return () => {
      if (url) URL.revokeObjectURL(url)
    }
  }, [file])
  useEffect(() => {
    if (!list) return
    let stale = false
    loadSheet(name, list)
      .then((sheet) => {
        if (stale) sheet.image.close()
        else setSkin(sheet)
      })
      .catch((e) => setError(String(e)))
    return () => {
      stale = true
    }
  }, [name, list])
  useEffect(() => () => skin?.image.close(), [skin])
  useEffect(() => {
    if (!list) return
    let stale = false
    s.audio
      .load(list.find((p) => p.name === sound))
      .then((buffers) => {
        if (!stale) s.audio.buffers = buffers
      })
      .catch((e) => setError(String(e)))
    return () => {
      stale = true
    }
  }, [list, sound, s])
  return { list: list ?? [], setList, skin, background, setBackground, error, setError }
}

export function SettingsDialog({
  session: s,
  library: l,
  close,
  section,
}: {
  session: Session
  library: Library
  close: () => void
  section: string
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [page, setPage] = useState(section)
  const [format, setFormat] = useState<Format>('Auto')
  const [capture, setCapture] = useState<Command>()
  const [status, setStatus] = useState('')
  const settings = s.settings
  useEffect(() => {
    dialog.current!.showModal()
  }, [])
  useEffect(() => {
    if (!capture) return
    function bind(e: KeyboardEvent) {
      e.preventDefault()
      if (e.code !== 'Escape') {
        const name = keyName(e),
          keys = { ...settings.keys }
        for (const cmd of Object.keys(commands) as Command[]) {
          keys[cmd] = keys[cmd]
            .split(',')
            .filter((k) => k !== name)
            .join(',')
        }
        keys[capture!] = name
        s.configure({ keys })
      }
      setCapture(undefined)
    }
    window.addEventListener('keydown', bind)
    return () => window.removeEventListener('keydown', bind)
  }, [capture, settings, s])
  async function add(files: File[], cue?: Cue) {
    if (!files.length) return
    setStatus('Reading files…')
    try {
      const pack = await importPack(files, format, cue)
      if (cue) {
        pack.name = 'My sounds'
        pack.sounds = { ...l.list.find((p) => p.name === pack.name)?.sounds, ...pack.sounds }
      }
      if (pack.image) (await loadSheet(pack.name, [pack])).image.close()
      if (pack.sounds) await s.audio.load(pack)
      l.setList(await packs(pack))
      s.configure({
        ...(pack.image ? { skin: pack.name } : {}),
        ...(pack.sounds ? { sound: pack.name } : {}),
      })
      l.setError('')
      setStatus(
        `Loaded ${pack.name}${pack.sounds ? ` · ${Object.keys(pack.sounds).length} sound cues` : ''}`,
      )
    } catch (e) {
      setStatus(String(e))
    }
  }
  async function wallpaper(file: File | null) {
    try {
      if (file) (await createImageBitmap(file)).close()
      l.setBackground(await backgroundImage(file))
      setStatus('')
    } catch (e) {
      setStatus(String(e))
    }
  }
  async function remove(name: string) {
    try {
      l.setList(await packs(name))
      s.configure({
        ...(settings.skin === name ? { skin: builtins[0] } : {}),
        ...(settings.sound === name ? { sound: 'Interface' } : {}),
      })
      setStatus('Removed from this browser.')
    } catch (e) {
      setStatus(String(e))
    }
  }
  return (
    <dialog ref={dialog} onCancel={close} aria-label="Settings">
      <div className="row">
        <h2>Settings</h2>
        <button aria-label="Close settings" onClick={close}>
          <X />
        </button>
      </div>
      <div className="tabs">
        {['Skins & audio', 'Display', 'Controls'].map((tab) => (
          <button key={tab} className={tab === page ? 'active' : ''} onClick={() => setPage(tab)}>
            {tab}
          </button>
        ))}
      </div>
      {page === 'Controls' ? (
        <>
          <h3>Handling</h3>
          <Slider label="DAS" unit="ms" max={333} value={settings.das} change={(das) => s.configure({ das })} />
          <Slider label="ARR" unit="ms" value={settings.arr} change={(arr) => s.configure({ arr })} />
          <Slider label="SDF" unit={settings.sdf === instantSdf ? '∞' : '×'} min={1} max={instantSdf}
            value={settings.sdf} change={(sdf) => s.configure({ sdf })} />
          <p>ARR 0 moves to the wall. Soft drop: 1–40 rows/s, {instantSdf} for instant.</p>
          <Switch label="Infinite hold" on={settings.infiniteHold}
            change={() => s.configure({ infiniteHold: !settings.infiniteHold })} />
          <h3>Key bindings</h3>
          <p>Choose a key to rebind. Escape cancels.</p>
          <div className="binds">
            {(Object.keys(commands) as Command[]).map((cmd) => (
              <button key={cmd} className="row" onClick={() => setCapture(cmd)}>
                {commands[cmd]}
                <kbd>
                  {capture === cmd ? 'Press key' : settings.keys[cmd].replaceAll(',', ' / ') || '—'}
                </kbd>
              </button>
            ))}
          </div>
          <div className="row">
            <button onClick={() => s.configure({ keys: bindings, das: config.das, arr: config.arr, sdf: config.sdf || instantSdf })}>
              Use desktop settings
            </button>
            <button
              onClick={() => s.configure({ keys: { ...bindings, ...config.defaults }, das: 167, arr: 33, sdf: instantSdf })}
            >
              Standard controls
            </button>
          </div>
        </>
      ) : page === 'Display' ? (
        <>
          <h3>Interface</h3>
          <Switch label="Focus mode" on={settings.focusMode}
            change={() => s.configure({ focusMode: !settings.focusMode })} />
          <Switch label="Side panels" on={settings.sidePanel} disabled={settings.focusMode}
            change={() => s.configure({ sidePanel: !settings.sidePanel })} />
          <h3>Playfield</h3>
          <Slider label="Grid visibility" value={settings.grid} change={(grid) => s.configure({ grid })} />
          <Slider label="Board visibility" value={settings.board} change={(board) => s.configure({ board })} />
          <Slider label="Shadow visibility" value={settings.ghost} change={(ghost) => s.configure({ ghost })} />
          <Slider label="Board zoom" min={50} max={200} value={settings.zoom} change={(zoom) => s.configure({ zoom })} />
          <h3>Background</h3>
          <div className="row">
            <label className="primary file">
              <Upload /> {l.background ? 'Replace image' : 'Choose image'}
              <input type="file" accept="image/*" aria-label="Background image" onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) void wallpaper(file)
                e.target.value = ''
              }} />
            </label>
            {l.background && <button onClick={() => void wallpaper(null)}><Trash2 /> Remove</button>}
          </div>
          {l.background && <div className="wallpaper-preview">
            <img src={l.background} alt="Background preview" style={{ opacity: settings.visibility / 100, filter: `blur(${settings.blur}px)` }} />
          </div>}
          <Slider label="Background visibility" value={settings.visibility} change={(visibility) => s.configure({ visibility })} />
          <Slider label="Background blur" unit="px" max={30} value={settings.blur} change={(blur) => s.configure({ blur })} />
          <p className="status" role="status">{status || l.error}</p>
        </>
      ) : (
        <>
          <label className="row">
            Blocks
            <select value={settings.skin} onChange={(e) => s.configure({ skin: e.target.value })}>
              {[...builtins, ...l.list.filter((p) => p.image).map((p) => p.name)].map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
          <div className="samples">
            {l.skin && Array.from({ length: 7 }, (_, id) => <Mini key={id} id={id} skin={l.skin!} />)}
          </div>
          <h3>Sound effects</h3>
          <label className="row">
            Sound pack
            <select value={settings.sound} onChange={(e) => s.configure({ sound: e.target.value })}>
              <option>Interface</option>
              {l.list
                .filter((p) => p.sounds)
                .map((p) => (
                  <option key={p.name}>{p.name}</option>
                ))}
            </select>
          </label>
          <label className="row">
            Volume · {Math.round(settings.volume * 100)}%
            <input
              type="range"
              value={settings.volume}
              min="0"
              max="1"
              step="0.01"
              onChange={(e) => s.configure({ volume: +e.target.value })}
            />
          </label>
          <details>
            <summary>Preview or replace individual sounds</summary>
            {cues.map((cue) => (
              <div className="row" key={cue}>
                <button onClick={() => s.audio.play(cue)}>
                  <Music2 size={15} />
                  {cue}
                </button>
                <label className="file">
                  Replace
                  <input
                    type="file"
                    accept="audio/*"
                    onChange={(e) => void add(Array.from(e.target.files ?? []), cue)}
                  />
                </label>
              </div>
            ))}
          </details>
          <h3>Import a skin or sound pack</h3>
          <p>
            Static Jstris strips (9 tiles), TETR.IO PLUS strips (12 tiles), square or connected atlases.
            Select images, named sounds or a ZIP. Files stay in this browser.
          </p>
          <div className="row">
            <select
              aria-label="Sheet format"
              value={format}
              onChange={(e) => setFormat(e.target.value as Format)}
            >
              {formats.map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
            <label className="primary file">
              <Upload size={16} />
              Choose files
              <input
                type="file"
                multiple
                accept=".zip,image/png,image/webp,image/jpeg,audio/*"
                onChange={(e) => {
                  void add(Array.from(e.target.files ?? []))
                  e.target.value = ''
                }}
              />
            </label>
          </div>
          <p className="status" role="status">
            {status || l.error}
          </p>
          {l.list.map((p) => (
            <div className="row" key={p.name}>
              {p.name}
              <button aria-label={'Remove ' + p.name} onClick={() => void remove(p.name)}>
                <Trash2 size={16} />
              </button>
            </div>
          ))}
          <p className="credits">
            GDlike by NitenTeria &{' '}
            <a href="./skins/gdlike-LICENSE.txt" target="_blank">
              MianSoft
            </a>{' '}
            · Mars HD by{' '}
            <a href="./skins/mars-LICENSE.txt" target="_blank">
              MarsCat
            </a>{' '}
            · Interface by{' '}
            <a href="./audio/LICENSE.txt" target="_blank">
              Kenney
            </a>
          </p>
        </>
      )}
    </dialog>
  )
}
