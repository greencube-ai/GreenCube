// Would every catalogue download still work today? Reads the files from src-tauri/src/models.rs and asks
// both servers for their sizes, the same order the app tries them: our mirror, then Hugging Face.
// The app refuses a file whose size differs from the catalogue, so a wrong number or a re-upload
// breaks a download for everyone. Run it before a release: npm run check:model-downloads
import { readFileSync } from 'node:fs';

const src = readFileSync(new URL('../src-tauri/src/models.rs', import.meta.url), 'utf8').split('#[cfg(test)]')[0];
const CDN = /MODEL_CDN_BASE_URL: &str = "([^"]+)"/.exec(src)[1];
const num = (s) => Number(s.replaceAll('_', ''));
const revisions = new Map([...src.matchAll(/\(\s*"([\w.-]+\/[\w.-]+)",\s*"([0-9a-f]{40})",?\s*\)/g)].map((m) => [m[1], m[2]]));
const resolve = (repo, path) => `https://huggingface.co/${repo}/resolve/${revisions.get(repo) ?? 'main'}/${path}`;
const switchedOff = [...(/fn model_available_on_cdn[\s\S]*?!matches!\(\s*model_id,([\s\S]*?)\)/.exec(src)?.[1] ?? '').matchAll(/"([^"]+)"/g)].map((m) => m[1]);
const hfPaths = new Map([...(/fn hf_fallback_url[\s\S]*?\n}/.exec(src)[0]).matchAll(/"([\w.-]+)" => "([^"]+\.gguf)"/g)].map((m) => [m[1], m[2]]));

const files = []; // { name, size, sha256?, hf? }
for (const block of src.split(/\bModelEntry \{/).slice(1)) {
  const id = /\bid: "([^"]+)"/.exec(block)?.[1];
  const filename = /\bfilename: "([^"]+)"/.exec(block)?.[1];
  const repo = /\brepo: "([^"]+)"/.exec(block)?.[1];
  const size = /\bsize_bytes: ([\d_]+)/.exec(block)?.[1];
  if (!id || !filename || !repo || !size || switchedOff.includes(id)) continue;
  files.push({ name: filename, size: num(size), hf: resolve(repo, hfPaths.get(id) ?? filename) });
  for (const part of new RegExp(`"${id.replaceAll('.', '\\.')}" => &\\[([\\s\\S]*?)\\]`).exec(src)?.[1]
    .matchAll(/\(\s*"([^"]+)",\s*"([^"]+)",\s*([\d_]+),?\s*\)/g) ?? []) {
    files.push({ name: part[1], size: num(part[3]), hf: resolve(repo, part[2]) });
  }
}
for (const m of src.matchAll(/SpeculativeCompanionAsset \{\s*filename: "([^"]+)",\s*hf_url: "([^"]+)",\s*size_bytes: ([\d_]+),\s*sha256: (?:Some\("([0-9a-f]+)"\)|None)/g)) {
  files.push({ name: m[1], hf: m[2], size: num(m[3]), sha256: m[4] });
}
// Vision files come from our mirror only.
for (const m of src.matchAll(/"([^"]*mmproj[^"]*\.gguf)" => ([\d_]+),/g)) {
  files.push({ name: m[1], size: num(m[2]) });
}
// One without a known size only has to be there.
for (const m of src.matchAll(/mmproj_filename: Some\("([^"]+)"\)/g)) {
  const owner = src.slice(0, m.index).match(/\bid: "([^"]+)"/g).at(-1).slice(5, -1);
  if (!switchedOff.includes(owner) && !files.some((f) => f.name === m[1])) files.push({ name: m[1], size: null });
}

// Hugging Face answers with a redirect that already carries the file's size and checksum.
async function head(url) {
  const res = await fetch(url, { method: 'HEAD', redirect: 'manual', headers: { 'accept-encoding': 'identity', 'user-agent': 'model-download-check' } });
  const ok = res.status < 400;
  return { ok, status: res.status, size: Number(res.headers.get('x-linked-size') ?? res.headers.get('content-length')), sha256: res.headers.get('x-linked-etag')?.replaceAll('"', '') };
}

async function check(f) {
  const [mirror, hub] = await Promise.all([head(`${CDN}/${f.name}`), f.hf ? head(f.hf) : null]);
  const onMirror = mirror.ok && (f.size === null || mirror.size === f.size);
  const onHub = Boolean(hub?.ok && hub.size === f.size && (!f.sha256 || hub.sha256 === f.sha256));
  const say = (r) => (r ? (r.ok ? r.size : `HTTP ${r.status}`) : 'none');
  const note = hub && !onHub ? '  (Hugging Face copy does not match)' : '';
  return { works: onMirror || onHub, line: `${f.name}  wants ${f.size ?? 'any size'}, mirror ${say(mirror)}, Hugging Face ${say(hub)}${note}` };
}

const results = [];
for (let i = 0; i < files.length; i += 8) results.push(...(await Promise.all(files.slice(i, i + 8).map(check))));
for (const r of results) console.log(`${r.works ? 'ok    ' : 'BROKEN'} ${r.line}`);
const broken = results.filter((r) => !r.works).length;
console.log(`\n${files.length} files, ${broken} cannot be downloaded`);
process.exit(broken ? 1 : 0);
