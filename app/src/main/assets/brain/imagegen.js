// imagegen: the generate_image tool as its own plugin, so it keeps working when the app's
// cl0udly-brain.js is replaced by an app update. When cl0udly-brain.js already has the tool
// (a build made from the patched tree), this plugin stays out of the way.
import { readFileSync, mkdirSync, writeFileSync } from "node:fs"
import { join, dirname } from "node:path"
import { fileURLToPath } from "node:url"

const here = dirname(fileURLToPath(import.meta.url))
const mainHasImageGen = (() => {
  try { return readFileSync(join(here, "cl0udly-brain.js"), "utf8").includes("const generateImageDef") } catch { return false }
})()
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

const PICTURE_STYLE = `## Pictures
- For a photo, real picture, drawing, illustration, logo, wallpaper or poster the user asks for, call generate_image; it draws the picture with an image model and shows it in the chat. Do not replace it with an SVG, ASCII art or a description unless vector art was actually asked for.`

export const ImageGen = async () => {
  if (process.env.IMAGEGEN_FORCE !== "1" && mainHasImageGen) return {}
  return {
    tool: { generate_image: generateImageDef },
    "experimental.chat.system.transform": async (_input, output) => {
      output.system.push(PICTURE_STYLE)
    },
  }
}
