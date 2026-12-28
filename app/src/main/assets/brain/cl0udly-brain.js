// cl0udly's working rules for OpenCode, loaded from the config's plugin folder.
// Same file in cl0udly for desktop and on the phone; the apps write cl0udly-brain.json next to
// the plugin folder and this file re-reads it on every request, so changes apply without a restart.
//
// What it does, after DeepSeek Harness's tool-result pruner, spill policy and repeat-tool guard:
//  - a long tool result is cut to its head and tail; the whole text goes to a file the model can read in parts;
//  - the same tool called again with the same arguments gets a reminder to change approach (3rd, 5th, 8th time);
//  - the system prompt gets short rules: terse replies, check every step before handing work back,
//    and the list of helper models with what each one costs;
//  - before each request, tool results from earlier turns are shrunk to their head and tail (the stored
//    chat keeps them whole): the model has already acted on them, so they don't cost tokens again;
//  - inside one long task the same is done in steps: once the results pile up, all but the newest are shrunk at once,
//    so a task of a hundred steps doesn't send everything it ever read again with each of them;
//  - a command gets a time limit, the user's setting, whatever the model asked for;
//  - OpenCode's own compaction is turned on with pruning of old tool output;
//  - pictures the agent looked at don't pile up in the request (the newest stay), and text cut through the middle
//    of an emoji is repaired: strict providers refuse such a request as "invalid JSON";
//  - a file link only the phone can open (content://) becomes a note: with it every request of that chat failed;
//  - a step that ended in thoughts only (Gemini after a rate limit) is followed by a short "go on": Google refuses a
//    request whose last turn is the model's own;
//  - after a provider refused a request as too big, the next ones of that chat are made smaller, so compacting it works;
//  - a helper starts knowing the conversation: before each task call its brief gets what the user
//    wrote, what the lead answered and what the other helpers reported (newest first, cut to a size),
//    so the helpers and the lead work as one team instead of strangers.
import { readFileSync, mkdirSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join, dirname } from "node:path"
import { fileURLToPath } from "node:url"

const here = dirname(fileURLToPath(import.meta.url))
const settingsFile = join(here, "..", "cl0udly-brain.json")
const spillDir = join(tmpdir(), "cl0udly-spill")

function settings() {
  try { return JSON.parse(readFileSync(settingsFile, "utf8")) } catch { return {} }
}

const STYLE = `## How to work
- Be brief. Start with the result. No restating the task, no filler, no summaries of what you are about to do.
- Format replies in Markdown, the app renders it: \`backticks\` for file names, paths, commands and values; **bold** for the key word of a point; bullet lists for several points; ## headings only when a reply has sections. A one-line answer stays plain.
- For a photo or a real picture the user asks for, call generate_image; it draws the picture and the app shows it in the chat. Do not replace it with an SVG or ASCII art unless vector art was asked for.
- Plan in a line or two, then act. Read only what you need: search (grep, glob) before opening files, read long files in ranges, keep command output short (pipe through head, tail or grep).
- Check every step yourself before going on: after an edit re-read the changed lines; after a change run the build, the tests or the command that proves it works. If a check fails, fix it and check again.
- Never hand back work you have not checked. When something could not be checked, say exactly what and why.
- Do not repeat a tool call with the same arguments. If a result did not help, change the approach.
- Don't re-read a file you already read unless it changed; edit with the smallest unique snippet.
- A command that never ends by itself (a dev server, a watcher) goes to the background with its output in a file: \`nohup cmd > /tmp/x.log 2>&1 &\`. Every command has a time limit; split longer work or run it in the background and look at the log.
- Put independent tool calls in one step instead of one per step.
- Long tool output is cut to its beginning and end; the full text is in the file named in the note. Read the part you need from it instead of running the command again.`

function helpersBlock(s) {
  const list = Array.isArray(s.helpers) ? s.helpers : []
  if (!list.length) return null
  const lines = list.map((h) => `- ${h.name}: ${h.label}${h.cost ? ` (${h.cost})` : ""}`)
  return `## Helpers
You can give work to other models with the task tool: set subagent_type to a helper's name and write a clear brief of its part. The helper also gets the gist of this conversation (the user's words, your replies, other helpers' reports) automatically, so don't repeat all of it; say what exactly is its part and what to hand back. Good uses: independent pieces of a bigger job (start up to ${s.parallel || 3} helpers at once, in one message), a second opinion on your plan, or an independent check of your finished work. Do small things yourself. The user approves each helper the first time it is used.
${s.budget ? s.budget + "\n" : ""}Prefer free and subscription helpers; paid ones spend the user's money.
${lines.join("\n")}`
}

// how much of an old tool result stays in the request (head + tail); the newest turns stay whole
const OLD_KEEP = 600
const FRESH_TURNS = 2

// Within the turn that runs now: every step sends all the results before it again, so their sum grows with the square
// of the steps. Above PILE characters the older ones go down to head and tail and the newest PILE_KEEP stay whole.
// In one go and for good: shrinking a little at each step would change the start of the request every time, and the
// provider's cheap cached price is only for a start that stays the same.
const PILE = 90_000
const PILE_KEEP = 30_000

function shrinkPile(msgs, from, shrunk, keep, pile, pileKeep) {
  const live = []
  for (let i = from; i < msgs.length; i++) for (const p of msgs[i]?.parts ?? []) {
    const st = p?.type === "tool" ? p.state : null
    if (p?.tool !== "skill" && st?.status === "completed" && typeof st.output === "string" && st.output.length > keep * 2 + 80) live.push(p)
  }
  const fresh = live.filter((p) => !shrunk.has(p.id))
  if (pile > 0 && fresh.reduce((n, p) => n + p.state.output.length, 0) > pile) {
    let size = 0
    for (let i = fresh.length - 1; i >= 0; i--) {
      size += fresh[i].state.output.length
      if (size > pileKeep && i < fresh.length - 1) shrunk.add(fresh[i].id)
    }
  }
  for (const p of live) if (shrunk.has(p.id)) p.state = { ...p.state, output: middleOut(p.state.output, keep, "an earlier result, run the call again if you need them") }
}

/** The limit for one command in ms; 0 leaves it to the model. */
const COMMAND_MINUTES = 10
function limitCommand(args, minutes) {
  const max = Number(minutes ?? COMMAND_MINUTES) * 60_000
  if (!(max > 0) || !args) return
  const asked = Number(args.timeout)
  args.timeout = asked > 0 ? Math.min(asked, max) : max
}

// Pictures travel inside the request as text. A task that looks at video frames sent every one of them again with
// each step, until the provider cut the request off and called it broken. Past the limit the oldest go, down to
// half of it at once: dropping one per step would change the start of the request, and its cached price, every time.
const IMAGES = 24
const IMAGE_CHARS = 9_000_000
const IMAGE_NOTE = "[An earlier picture was left out to keep the request small. Open the file again if you need it.]"

/** Half of an emoji (a string cut between its two units) makes the request invalid for strict JSON parsers. */
const whole = (t) => (typeof t.toWellFormed === "function" ? t.toWellFormed() : t.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, "\ufffd"))
const headOf = (t, n) => whole(t.slice(0, n))
const tailOf = (t, n) => (n > 0 ? whole(t.slice(-n)) : "")
const middleOut = (t, keep, what) => headOf(t, keep) + `\n[… ${t.length - keep * 2} characters of ${what} left out …]\n` + tailOf(t, keep)
function wholeDeep(v) {
  if (typeof v === "string") return whole(v)
  if (Array.isArray(v)) return v.map(wholeDeep)
  if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, wholeDeep(x)]))
  return v
}

const isPicture = (f) => typeof f?.url === "string" && f.url.startsWith("data:") && /^(image|video|audio|application\/pdf)/.test(f.mime ?? "")

/** Leaves the newest pictures within the limits. [dropped] remembers the ones that went, so they stay gone. */
function trimPictures(msgs, dropped, maxCount, maxChars) {
  const all = []
  for (const m of msgs) for (const p of m?.parts ?? []) {
    if (p?.type === "file" && isPicture(p)) all.push({ key: p.id ?? p.url.slice(-64), size: p.url.length })
    else if (p?.type === "tool") (p.state?.attachments ?? []).forEach((a, i) => { if (isPicture(a)) all.push({ key: a.id ?? p.id + ":" + i, size: a.url.length }) })
  }
  const live = all.filter((x) => !dropped.has(x.key))
  const total = live.reduce((n, x) => n + x.size, 0)
  if (live.length > maxCount || total > maxChars) {
    let count = 0, size = 0
    for (let i = live.length - 1; i >= 0; i--) {
      count++; size += live[i].size
      // the newest one stays unless nothing at all may be sent
      if (maxCount === 0 || (count > 1 && (count > maxCount / 2 || size > maxChars / 2))) dropped.add(live[i].key)
    }
  }
  if (!dropped.size) return
  for (const m of msgs) {
    if (!Array.isArray(m?.parts)) continue
    m.parts = m.parts.map((p) => {
      if (p?.type === "file" && isPicture(p) && dropped.has(p.id ?? p.url.slice(-64)))
        return { id: p.id, messageID: p.messageID, sessionID: p.sessionID, type: "text", synthetic: true, text: IMAGE_NOTE }
      if (p?.type !== "tool" || !p.state?.attachments?.length) return p
      const left = p.state.attachments.filter((a, i) => !isPicture(a) || !dropped.has(a.id ?? p.id + ":" + i))
      return left.length === p.state.attachments.length ? p
        : { ...p, state: { ...p.state, attachments: left, output: (p.state.output ?? "") + "\n" + IMAGE_NOTE } }
    })
  }
}

/**
 * A picture or file whose address the server can't open (content:// from a phone) stopped every later request of the
 * chat: "URL scheme must be http, https, or data". A note goes in its place; the stored chat stays as it is.
 */
function dropDeadLinks(msgs) {
  const dead = (f) => typeof f?.url === "string" && !/^(https?|data|file):/i.test(f.url)
  for (const m of msgs) {
    if (!Array.isArray(m?.parts)) continue
    m.parts = m.parts.map((p) => {
      if (p?.type === "file" && dead(p))
        return { id: p.id, messageID: p.messageID, sessionID: p.sessionID, type: "text", synthetic: true, text: `[The file ${p.filename ?? ""} can't be opened from this link. If the chat names a path for it, read it there.]` }
      if (p?.type === "tool" && p.state?.attachments?.some(dead)) return { ...p, state: { ...p.state, attachments: p.state.attachments.filter((a) => !dead(a)) } }
      return p
    })
  }
}

/**
 * A step that ended without an answer and without a tool call: OpenCode goes on to the next one, and the request then
 * ends with the model's own turn. Google refuses that ("Requests ending with a model turn are not supported") and
 * others answer nothing. A line from the user's side closes it; three such steps in a row and it is left to fail,
 * or a model that only ever thinks would go round forever.
 */
function closeModelTurn(msgs) {
  const bare = (m) => m?.info?.role === "assistant" && Array.isArray(m.parts) && !m.parts.some((p) => p?.type === "tool")
  let n = 0
  while (n < msgs.length && bare(msgs[msgs.length - 1 - n])) n++
  if (n === 0 || n > 3) return
  const user = msgs.findLast((m) => m?.info?.role === "user")
  if (!user) return
  const id = msgs[msgs.length - 1].info.id + "-go"
  msgs.push({
    info: { ...user.info, id },
    parts: [{ id: id + "-text", messageID: id, sessionID: user.info.sessionID, type: "text", synthetic: true, text: "Your last step ended without an answer or an action. Carry on with the task from there; if it is done, give the final answer." }],
  })
}

const textSize = (msgs) => {
  let n = 0
  for (const m of msgs) for (const p of m?.parts ?? []) {
    if (p?.type === "text" || p?.type === "reasoning") n += p.text?.length ?? 0
    else if (p?.type === "tool") n += (p.state?.output?.length ?? 0) + JSON.stringify(p.state?.input ?? {}).length
  }
  return n
}

/**
 * Brings the chat under [cap] characters: the oldest long texts first, harder each round. The last message stays
 * whole, it is what you just asked; only a summary ([all]) may cut it too.
 */
function squeeze(msgs, cap, all) {
  for (const keep of [1500, 500, 150]) {
    let over = textSize(msgs) - cap
    for (let i = 0; i < msgs.length - (all ? 0 : 1) && over > 0; i++) {
      const m = msgs[i]
      if (!Array.isArray(m?.parts)) continue
      m.parts = m.parts.map((p) => {
        if (over <= 0) return p
        if ((p?.type === "text" || p?.type === "reasoning") && p.text?.length > keep * 2 + 80) {
          const text = middleOut(p.text, keep, "an earlier message"); over -= p.text.length - text.length
          return { ...p, text }
        }
        if (p?.type === "tool" && p.state?.status === "completed" && p.state.output?.length > keep * 2 + 80) {
          const out = middleOut(p.state.output, keep, "an earlier result"); over -= p.state.output.length - out.length
          return { ...p, state: { ...p.state, output: out } }
        }
        return p
      })
    }
    if (over <= 0) return
  }
}

/** The provider refused the request itself: too big, or cut off on the way so its JSON no longer parses. */
function refusedAsTooBig(e) {
  const m = String(e?.data?.message ?? "").toLowerCase(), code = e?.data?.statusCode
  if (e?.name === "ContextOverflowError" || code === 413) return true
  if (/tool|function/.test(m)) return false
  return /json|too large|too long|entity|payload|body|context|token|слишком|больш|превыш/.test(m) && (code === undefined || code === 400 || code === 422 || code >= 500)
}

// how much of the conversation a helper gets with its brief
const TEAM_CONTEXT = 6000

/** The parent chat in short: user and lead texts, helper reports; newest kept when it is too long. */
async function teamContext(client, sessionID) {
  if (!client?.session?.messages) return null
  const r = await client.session.messages({ path: { id: sessionID } })
  const list = Array.isArray(r) ? r : r?.data
  if (!Array.isArray(list)) return null
  const lines = []
  for (const m of list) {
    const who = m.info?.role === "user" ? "User" : "Lead"
    for (const p of m.parts ?? []) {
      if (p.type === "text" && !p.synthetic && p.text?.trim()) lines.push(`${who}: ${p.text.trim()}`)
      else if (p.type === "tool" && p.tool === "task" && p.state?.status === "completed") {
        const name = p.state.input?.subagent_type ?? "helper"
        lines.push(`Helper ${name} (${p.state.input?.description ?? "task"}) reported: ${String(p.state.output ?? "").trim().slice(0, 1200)}`)
      }
    }
  }
  let out = ""
  for (let i = lines.length - 1; i >= 0 && out.length < TEAM_CONTEXT; i--) out = lines[i].slice(0, 2000) + "\n\n" + out
  return out.trim() || null
}

// "Remember this?": the agent offers a fact about the user; the app shows it as a card and saves it
// only when the user taps Remember. Plain JSON Schema args: OpenCode 1.x still accepts them for
// plugin tools, so the tool loads without npm packages (the app's install has no @opencode-ai/plugin).
const rememberDef = {
  description: "Offer to remember a lasting fact about the user. The app shows it as a \"Remember this?\" card; it is saved only if the user taps Remember. Use it instead of writing memory yourself when the user did not ask you to remember.",
  args: {
    fact: { type: "string", description: "The fact, one short line in the user's language" },
    shelf: { type: "string", description: "Topic file name without .md: about-me, work, people, projects, ideas…" },
  },
  async execute() {
    return "Shown to the user as a card; it is saved only if they tap Remember. Don't mention it in your reply."
  },
}

// ---------- generate_image ----------
// OpenCode 1.x has no built-in picture tool (2.x has generate_image). This gives 1.x that tool:
// it draws with the image model behind a key the user already connected (Google Gemini image,
// OpenAI GPT Image, OpenRouter, Pollinations) and with Pollinations' free endpoint (one picture
// every 45 seconds per network) when no key is attached. The picture is saved in the project and
// returned as a tool attachment, so the app shows it right in the chat.
const IMAGE_PIXELS = { "1:1": [1024, 1024], "16:9": [1344, 768], "9:16": [768, 1344], "4:3": [1152, 864], "3:4": [864, 1152], "3:2": [1216, 832], "2:3": [832, 1216] }
const IMAGE_MIME_EXT = { "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif" }
const FREE_GAP_MS = 46_000
const FREE_MAX_WAIT_MS = 65_000
let freeTail = Promise.resolve()
let freeReadyAt = 0
const IMAGE_ENV = {
  google: ["GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"],
  openai: ["OPENAI_API_KEY"],
  openrouter: ["OPENROUTER_API_KEY"],
  pollinations: ["POLLINATIONS_API_KEY"],
}

function readJsonFile(file) {
  try { return JSON.parse(readFileSync(file, "utf8")) } catch { return null }
}

/** opencode.jsonc with comments and trailing commas taken out, parsed; null when missing or broken. */
function readJsoncFile(file) {
  let text
  try { text = readFileSync(file, "utf8") } catch { return null }
  let out = "", str = false, esc = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i], n = text[i + 1]
    if (str) {
      out += c
      if (esc) esc = false
      else if (c === "\\") esc = true
      else if (c === '"') str = false
      continue
    }
    if (c === '"') { str = true; out += c; continue }
    if (c === "/" && n === "/") { while (i < text.length && text[i] !== "\n") i++; out += "\n"; continue }
    if (c === "/" && n === "*") { i += 2; while (i < text.length && !(text[i] === "*" && text[i + 1] === "/")) i++; i++; continue }
    out += c
  }
  const clean = []
  str = false; esc = false
  for (let i = 0; i < out.length; i++) {
    const c = out[i]
    if (str) { clean.push(c); if (esc) esc = false; else if (c === "\\") esc = true; else if (c === '"') str = false; continue }
    if (c === '"') { str = true; clean.push(c); continue }
    if (c === ",") {
      let j = i + 1
      while (j < out.length && /\s/.test(out[j])) j++
      if (out[j] === "}" || out[j] === "]") continue
    }
    clean.push(c)
  }
  try { return JSON.parse(clean.join("")) } catch { return null }
}

/** API keys the user attached: env first, then auth.json, then a provider's options.apiKey in opencode.jsonc. */
function imageKeys() {
  const home = process.env.HOME || "/root"
  const data = process.env.XDG_DATA_HOME || join(home, ".local", "share")
  const auth = readJsonFile(join(data, "opencode", "auth.json")) || {}
  const cfg = readJsoncFile(join(here, "..", "opencode.jsonc")) || readJsoncFile(join(here, "..", "opencode.json")) || {}
  const out = {}
  for (const [id, envs] of Object.entries(IMAGE_ENV)) {
    let key = ""
    for (const env of envs) if (process.env[env]) { key = process.env[env]; break }
    const a = auth?.[id]
    if (!key && a?.type === "api" && typeof a.key === "string") key = a.key
    if (!key) {
      for (const cid of id === "pollinations" ? ["pollinations-key", "pollinations"] : [id]) {
        let raw = cfg?.provider?.[cid]?.options?.apiKey
        if (typeof raw !== "string" || !raw) continue
        const m = raw.match(/^\{env:([^}]+)\}$/)
        if (m) raw = process.env[m[1]] || ""
        if (raw) { key = raw; break }
      }
    }
    if (key) out[id] = key
  }
  return out
}

function imageAspect(raw) {
  const s = String(raw ?? "").trim()
  if (!s) return "1:1"
  const m = /^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)$/.exec(s)
  if (!m) throw new Error(`aspect must look like 16:9 or 1:1 (got "${s}")`)
  const a = Number(m[1]), b = Number(m[2]), r = a / b
  if (!(a > 0) || !(b > 0) || r < 0.25 || r > 4) throw new Error("aspect must be between 1:4 and 4:1")
  return `${a}:${b}`
}

function imagePixels(aspect) {
  if (IMAGE_PIXELS[aspect]) return IMAGE_PIXELS[aspect]
  const [a, b] = aspect.split(":").map(Number)
  const r = a / b
  const w = Math.max(256, Math.min(1920, Math.round(Math.sqrt(1024 * 1024 * r) / 8) * 8))
  const h = Math.max(256, Math.min(1920, Math.round((w / r) / 8) * 8))
  return [w, h]
}

function imageDeadline(outer, ms) {
  const c = new AbortController()
  const timer = setTimeout(() => c.abort(new Error("timed out")), ms)
  const onAbort = () => c.abort(outer.reason)
  if (outer) {
    if (outer.aborted) c.abort(outer.reason)
    else outer.addEventListener("abort", onAbort, { once: true })
  }
  return { signal: c.signal, done() { clearTimeout(timer); outer?.removeEventListener("abort", onAbort) } }
}

function imageErr(text) {
  const t = String(text ?? "").trim()
  if (!t) return ""
  try {
    const j = JSON.parse(t)
    const e = j?.error ?? j?.message ?? j?.detail ?? j
    if (typeof e === "string") return e.slice(0, 400)
    if (typeof e?.message === "string") return e.message.slice(0, 400)
    return JSON.stringify(e).slice(0, 400)
  } catch { return t.replace(/\s+/g, " ").slice(0, 400) }
}

function imageSleep(ms, outer) {
  return new Promise((resolve, reject) => {
    if (outer?.aborted) return reject(outer.reason ?? new Error("cancelled"))
    const onAbort = () => { clearTimeout(t); reject(outer?.reason ?? new Error("cancelled")) }
    const t = setTimeout(() => { outer?.removeEventListener("abort", onAbort); resolve() }, ms)
    outer?.addEventListener("abort", onAbort, { once: true })
  })
}

/** One free pollinations request at a time, started no sooner than the cooldown allows. */
function imageFreeSlot(fn, outer) {
  const run = async () => {
    const wait = freeReadyAt - Date.now()
    if (wait > 0) await imageSleep(wait, outer)
    return await fn()
  }
  const next = freeTail.then(run, run)
  freeTail = next.catch(() => {})
  return next
}

function imageRetryMs(r, text, fallback) {
  const h = Number(r.headers.get("retry-after"))
  if (Number.isFinite(h) && h >= 0) return Math.round(h * 1000)
  try {
    const j = JSON.parse(text)
    for (const v of [j?.retry_after, j?.retryAfter, j?.error?.retry_after, j?.error?.retryAfter]) {
      const n = Number(v)
      if (Number.isFinite(n) && n >= 0) return Math.round(n * 1000)
    }
  } catch {}
  const m = /retry (?:in|after) (\d+(?:\.\d+)?)\s*s/i.exec(text)
  if (m) return Math.round(Number(m[1]) * 1000)
  return fallback
}

/** Real pixel size of the picture bytes; falls back to the requested size when the header is unreadable. */
function imageDims(bytes, mime, fallback) {
  const b = Buffer.from(bytes)
  try {
    if (mime === "image/png" && b.length > 24 && b.readUInt32BE(0) === 0x89504e47) return [b.readUInt32BE(16), b.readUInt32BE(20)]
    if (mime === "image/gif" && b.length > 10) return [b.readUInt16LE(6), b.readUInt16LE(8)]
    if (mime === "image/jpeg" && b[0] === 0xff && b[1] === 0xd8) {
      let i = 2
      while (i < b.length - 9) {
        if (b[i] !== 0xff) { i++; continue }
        const m = b[i + 1]
        if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { i += 2; continue }
        const len = b.readUInt16BE(i + 2)
        if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return [b.readUInt16BE(i + 7), b.readUInt16BE(i + 5)]
        i += 2 + len
      }
    }
    if (mime === "image/webp" && b.length > 30 && b.toString("ascii", 0, 4) === "RIFF") {
      const tag = b.toString("ascii", 12, 16)
      if (tag === "VP8X") return [1 + b.readUIntLE(24, 3), 1 + b.readUIntLE(27, 3)]
      if (tag === "VP8L") {
        const bits = b.readUInt32LE(21)
        return [1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff)]
      }
      if (tag === "VP8 ") return [b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff]
    }
  } catch {}
  return fallback
}

function imageDataUrl(u) {
  const m = /^data:([^;,]*)(;base64)?,(.*)$/s.exec(u)
  if (!m) return null
  const mime = (m[1] || "image/png").toLowerCase()
  const data = m[2] ? Buffer.from(m[3], "base64") : Buffer.from(decodeURIComponent(m[3]), "binary")
  return { mime, data }
}

async function imageFromUrl(u, what, outer) {
  if (u.startsWith("data:")) {
    const d = imageDataUrl(u)
    if (!d) throw new Error(`${what} returned a broken data URL`)
    return d
  }
  const dl = imageDeadline(outer, 120_000)
  try {
    const r = await fetch(u, { signal: dl.signal })
    if (!r.ok) throw new Error(`${what} download failed (${r.status}): ${imageErr(await r.text().catch(() => ""))}`)
    const type = (r.headers.get("content-type") || "").toLowerCase().split(";")[0].trim()
    return { mime: type.startsWith("image/") ? type : "image/png", data: Buffer.from(await r.arrayBuffer()) }
  } finally { dl.done() }
}

async function imageFromResponse(r, what, outer) {
  const type = (r.headers.get("content-type") || "").toLowerCase()
  if (!r.ok) throw new Error(`${what} failed (${r.status}): ${imageErr(await r.text().catch(() => "")) || r.statusText || "no details"}`)
  if (type.startsWith("image/")) return { mime: type.split(";")[0].trim(), data: Buffer.from(await r.arrayBuffer()) }
  const text = await r.text()
  let j
  try { j = JSON.parse(text) } catch { throw new Error(`${what} returned ${type || "an unknown format"}: ${text.replace(/\s+/g, " ").slice(0, 200)}`) }
  const item = Array.isArray(j?.data) ? j.data[0] : null
  if (typeof item?.b64_json === "string" && item.b64_json) {
    return { mime: String(item.mime_type || item.mimeType || "image/png").toLowerCase(), data: Buffer.from(item.b64_json, "base64") }
  }
  const url = item?.url ?? j?.url ?? j?.image_url?.url ?? j?.image_url
  if (typeof url === "string" && url) return await imageFromUrl(url, what, outer)
  throw new Error(`${what} returned no picture: ${imageErr(text) || "empty answer"}`)
}

async function imageGoogle(key, wanted, prompt, aspect, resolution, outer) {
  const models = wanted ? [wanted] : ["gemini-3.1-flash-image", "gemini-2.5-flash-image"]
  let last = ""
  for (const m of models) {
    const dl = imageDeadline(outer, 180_000)
    try {
      const body = {
        contents: [{ role: "user", parts: [{ text: prompt }] }],
        generationConfig: { responseModalities: ["TEXT", "IMAGE"], imageConfig: { aspectRatio: aspect } },
      }
      if (resolution) body.generationConfig.imageConfig.imageSize = resolution
      const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(m)}:generateContent`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-goog-api-key": key },
        body: JSON.stringify(body),
        signal: dl.signal,
      })
      const text = await r.text()
      if (!r.ok) {
        last = imageErr(text) || `${r.status} ${r.statusText}`
        if (!wanted && (r.status === 404 || /not found|is not supported|does not exist|unknown name/i.test(last))) continue
        throw new Error(`Google image model ${m} failed (${r.status}): ${last}`)
      }
      let j
      try { j = JSON.parse(text) } catch { throw new Error(`Google image model ${m} returned non-JSON: ${text.slice(0, 160)}`) }
      const parts = j?.candidates?.[0]?.content?.parts ?? []
      for (const p of parts) {
        const inline = p?.inlineData ?? p?.inline_data
        const mt = String(inline?.mimeType ?? inline?.mime_type ?? "").toLowerCase()
        if (inline?.data && mt.startsWith("image/")) return { mime: mt, data: Buffer.from(inline.data, "base64"), model: m }
      }
      const said = parts.map((p) => p?.text).filter(Boolean).join(" ").replace(/\s+/g, " ").slice(0, 300)
      const block = j?.promptFeedback?.blockReason || j?.candidates?.[0]?.finishReason
      throw new Error(`Google returned no picture${block ? ` (${block})` : ""}${said ? `: ${said}` : ""}`)
    } finally { dl.done() }
  }
  throw new Error(`Google image generation failed: ${last}`)
}

async function imageOpenAI(key, wanted, prompt, aspect, outer) {
  const m = wanted || "gpt-image-2"
  const [w, h] = imagePixels(aspect)
  const ar = w / h
  const dall = /^dall-e/i.test(m)
  const size = dall
    ? (ar >= 1.15 ? "1792x1024" : ar <= 0.87 ? "1024x1792" : "1024x1024")
    : (ar >= 1.15 ? "1536x1024" : ar <= 0.87 ? "1024x1536" : "1024x1024")
  const body = { model: m, prompt, n: 1, size }
  if (dall) body.response_format = "b64_json"
  else body.output_format = "png"
  const dl = imageDeadline(outer, 180_000)
  try {
    const r = await fetch("https://api.openai.com/v1/images/generations", {
      method: "POST",
      headers: { "content-type": "application/json", Authorization: `Bearer ${key}` },
      body: JSON.stringify(body),
      signal: dl.signal,
    })
    const img = await imageFromResponse(r, `OpenAI image model ${m}`, outer)
    return { ...img, model: m }
  } finally { dl.done() }
}

async function imageOpenRouter(key, wanted, prompt, aspect, outer) {
  const m = wanted || "google/gemini-3.1-flash-image"
  const dl = imageDeadline(outer, 180_000)
  try {
    const r = await fetch("https://openrouter.ai/api/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json", Authorization: `Bearer ${key}`, "X-Title": "cl0udly" },
      body: JSON.stringify({ model: m, messages: [{ role: "user", content: prompt }], modalities: ["image", "text"], image_config: { aspect_ratio: aspect } }),
      signal: dl.signal,
    })
    const text = await r.text()
    if (!r.ok) throw new Error(`OpenRouter image model ${m} failed (${r.status}): ${imageErr(text) || r.statusText}`)
    let j
    try { j = JSON.parse(text) } catch { throw new Error(`OpenRouter returned non-JSON: ${text.slice(0, 160)}`) }
    const msg = j?.choices?.[0]?.message
    const urls = []
    for (const im of Array.isArray(msg?.images) ? msg.images : []) {
      const u = typeof im === "string" ? im : im?.image_url?.url ?? (typeof im?.image_url === "string" ? im.image_url : im?.url)
      if (typeof u === "string" && u) urls.push(u)
    }
    for (const part of Array.isArray(msg?.content) ? msg.content : []) {
      const u = part?.image_url?.url ?? (typeof part?.image_url === "string" ? part.image_url : part?.type === "output_image" ? (part?.data ?? part?.url) : null)
      if (typeof u === "string" && u) urls.push(u)
    }
    for (const u of urls) {
      const img = await imageFromUrl(u, "OpenRouter", outer).catch(() => null)
      if (img) return { ...img, model: m }
    }
    const said = typeof msg?.content === "string" ? msg.content : msg?.content ? JSON.stringify(msg.content) : ""
    throw new Error(`OpenRouter returned no picture${said ? `: ${said.replace(/\s+/g, " ").slice(0, 200)}` : ""}`)
  } finally { dl.done() }
}

async function imagePollinations(key, model, prompt, aspect, outer) {
  const [w, h] = imagePixels(aspect)
  const q = new URLSearchParams({ width: String(w), height: String(h), nologo: "true", seed: String(Math.floor(Math.random() * 1e9)) })
  const enc = encodeURIComponent(prompt)
  if (key) {
    if (model) q.set("model", model)
    const dl = imageDeadline(outer, 180_000)
    try {
      const r = await fetch(`https://gen.pollinations.ai/image/${enc}?${q}`, { headers: { Authorization: `Bearer ${key}` }, signal: dl.signal })
      const img = await imageFromResponse(r, "Pollinations", outer)
      return { ...img, model: model || "pollinations" }
    } finally { dl.done() }
  }
  if (model && !/^(flux|schnell|turbo)$/i.test(model)) {
    throw new Error(`Pollinations model "${model}" needs a Pollinations key (Settings → Pollinations key). Without a key only flux is free.`)
  }
  q.set("model", "flux")
  q.set("private", "true")
  q.set("enhance", "false")
  return await imageFreeSlot(async () => {
    for (let attempt = 0; attempt < 2; attempt++) {
      const dl = imageDeadline(outer, 180_000)
      try {
        const r = await fetch(`https://image.pollinations.ai/prompt/${enc}?${q}`, { signal: dl.signal })
        if (r.status === 402 || r.status === 429) {
          const t = await r.text().catch(() => "")
          const retryMs = imageRetryMs(r, t, FREE_GAP_MS)
          if (attempt === 0 && retryMs <= FREE_MAX_WAIT_MS) {
            freeReadyAt = Date.now() + retryMs + 250
            await imageSleep(retryMs + 250, outer)
            continue
          }
          freeReadyAt = Math.max(freeReadyAt, Date.now() + Math.min(retryMs, FREE_GAP_MS))
          const secs = Math.max(1, Math.ceil(retryMs / 1000))
          throw new Error(`Pollinations free limit reached (retry in ${secs}s): ${imageErr(t) || "one picture every 45 seconds per network"}. For unlimited pictures add a Pollinations key (Settings → Pollinations key) or a Google / OpenAI / OpenRouter key (Settings → Providers).`)
        }
        const img = await imageFromResponse(r, "Pollinations", outer)
        freeReadyAt = Date.now() + FREE_GAP_MS
        return { ...img, model: `${r.headers.get("x-model-used") || "flux"} (free)` }
      } finally { dl.done() }
    }
  }, outer)
}

function imageSave(bytes, mime, wanted, dir) {
  const ext = IMAGE_MIME_EXT[mime] || "png"
  const stamp = new Date().toISOString().replace(/\.\d+Z$/, "").replace(/[-:]/g, "").replace("T", "-")
  let file = typeof wanted === "string" ? wanted.trim() : ""
  if (file) {
    file = file.replace(/^~(?=\/|$)/, process.env.HOME || "/root")
    if (!/^\//.test(file)) file = join(dir, file)
    if (!/\.[A-Za-z0-9]{2,5}$/.test(file)) file += "." + ext
  } else {
    file = join(dir, "generated", `image-${stamp}-${Math.random().toString(36).slice(2, 7)}.${ext}`)
  }
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, bytes)
  return file
}

async function imageGenerate(req, ctx) {
  const prompt = String(req.prompt ?? "").trim()
  if (!prompt) throw new Error("prompt is required")
  if (prompt.length > 6000) throw new Error("prompt is too long (6000 characters max)")
  const aspect = imageAspect(req.aspect)
  const resolution = String(req.resolution ?? "").trim().toUpperCase()
  if (resolution && !["1K", "2K", "4K"].includes(resolution)) throw new Error("resolution must be 1K, 2K or 4K")
  const chosen = String(req.model ?? settings().imageModel ?? "").trim()
  const keys = imageKeys()
  let provider = "", model = ""
  if (chosen) {
    const i = chosen.indexOf("/")
    if (i < 1) throw new Error(`model must be provider/model, such as google/gemini-3.1-flash-image or openai/gpt-image-2 (got "${chosen}")`)
    provider = chosen.slice(0, i).toLowerCase()
    model = chosen.slice(i + 1)
  } else if (keys.google) provider = "google"
  else if (keys.openai) provider = "openai"
  else if (keys.openrouter) provider = "openrouter"
  else provider = "pollinations"
  const outer = ctx?.abort
  let img
  if (provider === "google") {
    if (!keys.google) throw new Error("Google image generation needs a Gemini API key: add one under Settings → Providers → Google, or set GEMINI_API_KEY.")
    img = await imageGoogle(keys.google, model, prompt, aspect, resolution, outer)
  } else if (provider === "openai") {
    if (!keys.openai) throw new Error("OpenAI image generation needs an OpenAI API key: add one under Settings → Providers → OpenAI, or set OPENAI_API_KEY.")
    img = await imageOpenAI(keys.openai, model, prompt, aspect, outer)
  } else if (provider === "openrouter") {
    if (!keys.openrouter) throw new Error("OpenRouter image generation needs an OpenRouter API key: add one under Settings → Providers → OpenRouter, or set OPENROUTER_API_KEY.")
    img = await imageOpenRouter(keys.openrouter, model, prompt, aspect, outer)
  } else if (provider === "pollinations" || provider === "free") {
    img = await imagePollinations(provider === "free" ? "" : keys.pollinations, model, prompt, aspect, outer)
  } else {
    throw new Error(`Unknown image provider "${provider}". Use google, openai, openrouter or pollinations, as provider/model.`)
  }
  const mime = String(img.mime || "image/png").toLowerCase().split(";")[0].trim().replace("image/jpg", "image/jpeg")
  if (!IMAGE_MIME_EXT[mime]) throw new Error(`The image service returned an unsupported picture type: ${mime}`)
  const bytes = Buffer.from(img.data)
  const dir = ctx?.directory || ctx?.worktree || process.cwd()
  const file = imageSave(bytes, mime, req.path, dir)
  const base = dir.replace(/\/$/, "")
  const rel = file.startsWith(base + "/") ? file.slice(base.length + 1) : file
  const [pw, ph] = imageDims(bytes, mime, imagePixels(aspect))
  const name = file.split("/").pop() || `image.${IMAGE_MIME_EXT[mime]}`
  return {
    title: `Image · ${name}`,
    output: `Generated a ${aspect} picture with ${img.model || provider} and saved it to ${rel} (${pw}x${ph}). The picture is attached to this tool result and the app is showing it to the user in the chat now. Do not draw an SVG or describe the picture instead; reply in a line or two. The user can tap the picture to open it full size.`,
    metadata: { filePath: file, path: rel, mime, model: img.model || provider, aspect, width: pw, height: ph, bytes: bytes.length },
    attachments: [{ type: "file", mime, filename: name, url: `data:${mime};base64,${bytes.toString("base64")}` }],
  }
}

const generateImageDef = {
  description: "Generate a real photo or picture from a text prompt with an image model and show it to the user in the chat. Use this whenever the user asks for a photo, picture, drawing, illustration, logo, wallpaper or poster; do not answer with SVG, ASCII art or a description instead. It draws with the image model of a connected key (Google Gemini image, OpenAI GPT Image, OpenRouter, Pollinations), or with Pollinations' free endpoint when no key is connected. The free endpoint allows one picture every 45 seconds per network; this tool queues requests and waits out a short cooldown by itself, so call it once per picture and let it finish. The picture is saved in the project and attached to the tool result, so the app displays it and the user can tap to open it full size.",
  args: {
    request: {
      type: "object",
      description: "The picture to generate",
      properties: {
        prompt: { type: "string", description: "What to draw: subject, setting, style, light, composition, details. For a photo write 'a photo of …'." },
        aspect: { type: "string", description: "Optional width:height, default 1:1. Common: 1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3." },
        model: { type: "string", description: "Optional provider/model override, e.g. google/gemini-3.1-flash-image, openai/gpt-image-2, openrouter/google/gemini-3.1-flash-image, pollinations/flux. Leave out to pick the best connected key automatically." },
        path: { type: "string", description: "Optional file path to save to (relative to the project folder unless absolute). Default: generated/image-<time>.<ext>." },
        resolution: { type: "string", description: "Optional 1K, 2K or 4K for Google image models." },
      },
      required: ["prompt"],
    },
  },
  async execute(input, ctx) {
    let req = input?.request
    if (typeof req === "string") {
      try {
        const parsed = JSON.parse(req)
        req = parsed && typeof parsed === "object" ? parsed : { prompt: req }
      } catch { req = { prompt: req } }
    }
    if (!req || typeof req !== "object") req = input || {}
    try {
      return await imageGenerate(req, ctx)
    } catch (e) {
      const type = String(e?.name || "")
      const msg = type === "AbortError" || type === "TimeoutError" ? "cancelled" : String(e?.message || e)
      return { title: "generate_image failed", output: `Error: could not generate the picture: ${msg}`, metadata: { error: msg } }
    }
  },
}

export const Cl0udlyBrain = async ({ client } = {}) => {
  const calls = new Map() // sessionID -> Map(signature -> count)
  const dropped = new Map() // sessionID -> Set of pictures no longer sent
  const shrunk = new Map() // sessionID -> Set of results of the running turn already cut
  const sizes = new Map() // sessionID -> characters in the last request
  const summing = new Set() // chats whose next request is the summary of a compaction
  const caps = new Map() // sessionID -> { chars, step }: after a refusal as too big
  const tools = { remember: rememberDef, generate_image: generateImageDef }
  return {
    tool: tools,
    config: async (config) => {
      // compaction on, with old tool output pruned, unless the user set it otherwise
      config.compaction = { auto: true, prune: true, ...(config.compaction ?? {}) }
    },

    // comes right before the summary's own messages go through the hook below
    "experimental.session.compacting": async (input) => { if (input?.sessionID) summing.add(input.sessionID) },

    "experimental.chat.messages.transform": async (_input, output) => {
      const s = settings()
      if (!Array.isArray(output?.messages)) return
      const msgs = output.messages
      dropDeadLinks(msgs)
      const id = msgs.find((m) => m?.info?.sessionID)?.info.sessionID
      const cap = caps.get(id)
      // the turns to keep whole: from the user's last FRESH_TURNS messages on
      let users = 0, from = 0
      for (let i = msgs.length - 1; i >= 0; i--) {
        if (msgs[i]?.info?.role === "user" && ++users === FRESH_TURNS) { from = i; break }
      }
      const keep = Number(s.oldKeepChars ?? OLD_KEEP)
      if (s.shrinkOld !== false) for (let i = 0; i < from; i++) {
        for (const p of msgs[i]?.parts ?? []) {
          const st = p?.type === "tool" ? p.state : null
          if (!st || st.status !== "completed" || typeof st.output !== "string" || st.output.length <= keep * 2) continue
          // a copy, so the stored chat keeps the full text
          p.state = { ...st, output: middleOut(st.output, keep, "an earlier result") }
        }
      }
      if (s.shrinkOld !== false) {
        if (!shrunk.has(id)) shrunk.set(id, new Set())
        shrinkPile(msgs, from, shrunk.get(id), keep, Number(s.pile ?? PILE), Number(s.pileKeep ?? PILE_KEEP))
      }
      if (!dropped.has(id)) dropped.set(id, new Set())
      const hard = cap ? 2 ** (cap.step * 2) : 1 // a quarter of the pictures after each refusal
      trimPictures(msgs, dropped.get(id), Math.floor(Number(s.images ?? IMAGES) / hard), Number(s.imageChars ?? IMAGE_CHARS) / hard)
      const summary = summing.delete(id) // OpenCode adds its own request for the summary after these
      if (cap) squeeze(msgs, cap.chars, summary)
      if (!summary) closeModelTurn(msgs)
      for (const m of msgs) {
        if (!Array.isArray(m?.parts)) continue
        m.parts = m.parts.map((p) => {
          if (p?.type === "text" || p?.type === "reasoning") { const t = whole(p.text ?? ""); return t === p.text ? p : { ...p, text: t } }
          if (p?.type !== "tool" || !p.state) return p
          const st = p.state
          return { ...p, state: { ...st, ...(typeof st.output === "string" ? { output: whole(st.output) } : {}), ...(st.input ? { input: wholeDeep(st.input) } : {}) } }
        })
      }
      sizes.set(id, textSize(msgs))
    },

    "experimental.chat.system.transform": async (_input, output) => {
      const s = settings()
      if (s.style === false) return
      output.system.push(STYLE)
      const h = helpersBlock(s)
      if (h) output.system.push(h)
      if (s.extra) output.system.push(String(s.extra))
    },

    "tool.execute.before": async (input, output) => {
      if (input?.tool === "bash" || input?.tool === "shell") return limitCommand(output?.args, settings().commandMinutes)
      if (input?.tool !== "task" || !output?.args || settings().teamContext === false) return
      try {
        const ctx = await teamContext(client, input.sessionID)
        if (ctx && typeof output.args.prompt === "string")
          output.args.prompt = `## The team so far\nYou are one of the helpers on a team led by the main agent. This is the conversation so far (the user, the lead, other helpers), newest last:\n\n${ctx}\n\n## Your part\n${output.args.prompt}`
      } catch {}
    },

    "tool.execute.after": async (input, output) => {
      if (typeof output?.output !== "string") return
      const s = settings()
      let note = ""

      // the same call again: nudge out of the loop (advisory, never blocks)
      const sig = input.tool + " " + JSON.stringify(sortKeys(input.args ?? {}))
      const seen = calls.get(input.sessionID) ?? new Map()
      calls.set(input.sessionID, seen)
      const n = (seen.get(sig) ?? 0) + 1
      seen.set(sig, n)
      if (seen.size > 400) seen.clear()
      if (n === 3 || n === 5 || n === 8)
        note += `\n\n[cl0udly] This is call number ${n} of ${input.tool} with exactly these arguments. Look at the earlier results and change the approach, or finish with what you have.`

      // OpenCode advises a larger timeout then, which the user's limit doesn't give
      if ((input.tool === "bash" || input.tool === "shell") && Number(s.commandMinutes ?? COMMAND_MINUTES) > 0 && output.output.slice(-600).includes("exceeding timeout"))
        note += `\n\n[cl0udly] The user limits one command to ${Number(s.commandMinutes ?? COMMAND_MINUTES)} min, a larger timeout won't help. If it needs longer, run it in the background with its output in a file and look at the file.`

      // a long result: head and tail stay, the whole text goes to a file
      const limit = Number(s.pruneChars ?? 8000)
      const text = output.output
      if (limit > 0 && text.length > limit && input.tool !== "read") {
        try {
          mkdirSync(spillDir, { recursive: true })
          const file = join(spillDir, `${input.sessionID}-${input.callID}.txt`)
          writeFileSync(file, text)
          const head = Math.floor(limit * 0.6), tail = Math.floor(limit * 0.3)
          output.output = headOf(text, head) +
            `\n\n[… ${text.length - head - tail} characters cut. The full output is in ${file}; read the lines you need from it (grep or read with an offset) …]\n\n` +
            tailOf(text, tail)
        } catch { /* the full text stays when the file can't be written */ }
      }
      if (note) output.output += note
    },

    event: async ({ event }) => {
      // a new message from the user starts the loop count over
      if (event?.type === "message.updated" && event.properties?.info?.role === "user") calls.delete(event.properties.info.sessionID)
      if (event?.type === "session.deleted") for (const m of [calls, dropped, shrunk, sizes, caps, summing]) m.delete(event.properties?.info?.id)
      // refused as too big: this chat's next requests are smaller, down to a floor, until it is compacted
      if (event?.type === "session.error" && refusedAsTooBig(event.properties?.error)) {
        const id = event.properties?.sessionID
        const step = (caps.get(id)?.step ?? 0) + 1
        if (id) caps.set(id, { step, chars: Math.max(12_000, Math.floor((sizes.get(id) ?? 200_000) * 0.55)) })
      }
      if (event?.type === "session.compacted") caps.delete(event.properties?.sessionID)
    },
  }
}

function sortKeys(v) {
  if (Array.isArray(v)) return v.map(sortKeys)
  if (v && typeof v === "object") return Object.fromEntries(Object.keys(v).sort().map((k) => [k, sortKeys(v[k])]))
  return v
}
