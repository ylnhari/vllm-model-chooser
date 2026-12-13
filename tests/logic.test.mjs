// Logic + data-integrity tests for vLLM Model Chooser.
// Run with:  node --test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadApp } from './harness.mjs';
import { normalizePrec as sharedNormalizePrec } from '../shared/prec.mjs';

const app = loadApp();
const { normalizePrec, isPrecCompatible, precSupportLevel, getGPUVRAM,
        estKVCacheGB, modelFitsGPU, MODELS_DATA, GPU_CONFIG, GPU_QUANT_COMPAT } = app;

// ---------------------------------------------------------------------------
// normalizePrec — priority order is the whole point (specific before generic)
// ---------------------------------------------------------------------------
test('normalizePrec: specific FP4/FP8 formats win over generic substrings', () => {
  assert.equal(normalizePrec('NVFP4'), 'NVFP4');
  assert.equal(normalizePrec('NVFP4-QAD'), 'NVFP4');
  assert.equal(normalizePrec('MXFP4'), 'MXFP4');
  assert.equal(normalizePrec('MXFP8'), 'MXFP8');          // must NOT become FP8
  assert.equal(normalizePrec('FP4+FP8'), 'NVFP4');        // DeepSeek compound
  assert.equal(normalizePrec('FP8'), 'FP8');
  assert.equal(normalizePrec('AMD-FP8'), 'FP8');
  assert.equal(normalizePrec('BF16'), 'BF16');
});

test('normalizePrec: INT4 family maps to INT4, INT8 family maps to INT8', () => {
  for (const p of ['INT4', 'AWQ', 'GPTQ', 'W4A16', 'GPTQ-Int4', 'QAT-W4A16']) {
    assert.equal(normalizePrec(p), 'INT4', `${p} should map to INT4`);
  }
  for (const p of ['INT8', 'W8A8', 'INT8-W8A8']) {
    assert.equal(normalizePrec(p), 'INT8', `${p} should map to INT8`);
  }
});

test('normalizePrec: unknown / empty returns null', () => {
  assert.equal(normalizePrec('300B-A47B'), null);
  assert.equal(normalizePrec(''), null);
  assert.equal(normalizePrec(null), null);
  assert.equal(normalizePrec(undefined), null);
});

test('share URL restores the Any GPU filter and rejects unsupported counts', () => {
  assert.equal(loadApp({ search: '?count=0' }).currentGPUFilter, 0);
  assert.equal(loadApp({ search: '?count=8' }).currentGPUFilter, 8);
  assert.equal(loadApp({ search: '?count=99' }).currentGPUFilter, 1);
  assert.equal(loadApp({ search: '?count=invalid' }).currentGPUFilter, 1);
});

// Drift guard: app.js keeps its own copy of normalizePrec (it runs as a classic
// browser <script>, no ESM import), while the Node scripts import ../shared/prec.mjs.
// This asserts the two never diverge — the exact failure that made factcheck's old
// private copy mis-handle INT8/W8A8 and unknown formats.
test('normalizePrec: app.js copy matches the shared ../shared/prec.mjs module', () => {
  const inputs = ['BF16', 'FP8', 'AMD-FP8', 'FP4+FP8', 'NVFP4', 'NVFP4-QAD', 'MXFP4',
    'MXFP8', 'INT8', 'W8A8', 'INT8-W8A8', 'INT4', 'AWQ', 'GPTQ', 'GPTQ-Int4', 'W4A16',
    'QAT-W4A16', 'QAT-mobile', '300B-A47B', 'INT2/4/8', 'fp8', '', null, undefined];
  for (const p of inputs) {
    assert.equal(normalizePrec(p), sharedNormalizePrec(p), `mismatch on ${JSON.stringify(p)}`);
  }
});

// ---------------------------------------------------------------------------
// isPrecCompatible — the quantization gate
// ---------------------------------------------------------------------------
test('precSupportLevel: NVFP4 is Blackwell-native ONLY (recipes gate it to Blackwell)', () => {
  assert.equal(precSupportLevel('NVFP4', 'B200-180GB'), 'native');
  assert.equal(precSupportLevel('NVFP4', 'B100-192GB'), 'native');
  assert.equal(precSupportLevel('NVFP4', 'H100-80GB'), null);
  assert.equal(precSupportLevel('NVFP4', 'A100-80GB'), null);
  assert.equal(precSupportLevel('NVFP4', 'L4-24GB'), null);
});

test('isPrecCompatible: NVFP4 only compatible on Blackwell', () => {
  assert.equal(isPrecCompatible('NVFP4', 'B200-180GB'), true);
  assert.equal(isPrecCompatible('NVFP4', 'B100-192GB'), true);
  assert.equal(isPrecCompatible('NVFP4', 'H100-80GB'), false);
  assert.equal(isPrecCompatible('NVFP4', 'A100-80GB'), false);
  assert.equal(isPrecCompatible('NVFP4', 'L4-24GB'), false);
});

test('precSupportLevel: FP8 native on Ada/Hopper/Blackwell, software on Ampere', () => {
  assert.equal(precSupportLevel('FP8', 'L4-24GB'), 'native');
  assert.equal(precSupportLevel('FP8', 'H100-80GB'), 'native');
  assert.equal(precSupportLevel('FP8', 'B200-180GB'), 'native');
  assert.equal(precSupportLevel('FP8', 'A100-80GB'), 'sw');
});

test('precSupportLevel: MXFP4 native on Blackwell, software everywhere else (recipes run it on A100)', () => {
  assert.equal(precSupportLevel('MXFP4', 'B200-180GB'), 'native');
  assert.equal(precSupportLevel('MXFP4', 'H100-80GB'), 'sw');
  assert.equal(precSupportLevel('MXFP4', 'A100-80GB'), 'sw');
  assert.equal(precSupportLevel('MXFP4', 'L4-24GB'), 'sw');
});

test('precSupportLevel: MXFP8 native on Blackwell only', () => {
  assert.equal(precSupportLevel('MXFP8', 'B200-180GB'), 'native');
  assert.equal(precSupportLevel('MXFP8', 'B100-192GB'), 'native');
  assert.equal(precSupportLevel('MXFP8', 'H100-80GB'), null);
  assert.equal(precSupportLevel('MXFP8', 'A100-80GB'), null);
  assert.equal(isPrecCompatible('MXFP8', 'B200-180GB'), true);
  assert.equal(isPrecCompatible('MXFP8', 'H100-80GB'), false);
});

test('isPrecCompatible: FP8 everywhere (native or vLLM SW), BF16/INT4 everywhere', () => {
  for (const g of Object.keys(GPU_CONFIG)) {
    assert.equal(isPrecCompatible('FP8', g), true, `FP8 on ${g}`);
    assert.equal(isPrecCompatible('BF16', g), true, `BF16 on ${g}`);
    assert.equal(isPrecCompatible('AWQ', g), true, `AWQ on ${g}`);
  }
});

test('isPrecCompatible: fail-safe — unknown GPU or unknown format returns true', () => {
  assert.equal(isPrecCompatible('NVFP4', 'NONEXISTENT-GPU'), true);
  assert.equal(isPrecCompatible('SOME-FUTURE-FORMAT', 'B200-180GB'), true);
});

// ---------------------------------------------------------------------------
// Memory budget — mirrors vLLM: weights + KV must fit in physical x gpu-memory-utilization
// ---------------------------------------------------------------------------
test('getGPUVRAM: physical x gpu-memory-utilization, scaled by GPU count', () => {
  app.setMemUtil(0.95);
  app.setGpuType('A100-80GB');
  assert.equal(getGPUVRAM(1), 76);          // 80 * 0.95
  assert.equal(getGPUVRAM(4), 304);
  app.setMemUtil(0.92);                     // vLLM's own default
  assert.ok(Math.abs(getGPUVRAM(1) - 73.6) < 1e-9);   // 80 * 0.92
  app.setMemUtil(0.95);
});

test("DEFAULT_MEM_UTIL matches vLLM's own default (vllm/config/cache.py)", () => {
  assert.equal(app.DEFAULT_MEM_UTIL, 0.92);
});

test('getGPUVRAM: no hidden headroom — nothing is subtracted from the budget', () => {
  app.setGpuType('H100-80GB');
  app.setMemUtil(0.95);
  assert.equal(getGPUVRAM(8), 8 * 80 * 0.95);
});

test('GPU_CONFIG: carries PHYSICAL vram only — no baked-in usable value to drift', () => {
  for (const [key, cfg] of Object.entries(GPU_CONFIG)) {
    assert.ok(cfg.vram > 0, `${key} vram`);
    assert.equal(cfg.usableVram, undefined, `${key} must not bake in a usable value`);
  }
});

// ---------------------------------------------------------------------------
// modelFitsGPU — the dual check (VRAM AND quantization)
// ---------------------------------------------------------------------------
test('modelFitsGPU: gpus=0 (Any) always fits', () => {
  for (const m of MODELS_DATA.slice(0, 10)) {
    assert.equal(modelFitsGPU(m, 0).fits, true);
  }
});

test('modelFitsGPU: tiny model fits a single L4; huge model does not', () => {
  app.setGpuType('L4-24GB');
  const tiny = MODELS_DATA.find(m => m.vram <= 23 && m.variants.length === 0);
  assert.equal(modelFitsGPU(tiny, 1).fits, true);
  const huge = MODELS_DATA.find(m => m.vram > 184); // exceeds 8x L4 even before quant
  assert.equal(modelFitsGPU(huge, 8).fits, false);
});

test('modelFitsGPU: the quant gate blocks a Blackwell-only NVFP4 variant on Hopper', () => {
  // DeepSeek-V3 (id 120): base FP8 671GB (weight-only), NVFP4 variant 336GB (Blackwell only).
  const m = MODELS_DATA.find(x => x.id === 120);
  app.setMemUtil(0.95);
  app.setGpuType('H100-80GB');
  // 8x H100 = 8*80*0.95 = 608GB: base FP8 (671) doesn't fit; NVFP4 (336) fits
  // VRAM but is unsupported on Hopper, so the model is blocked by the quant gate.
  const blocked = modelFitsGPU(m, 8);
  assert.equal(blocked.fits, false);
  // On a miss, `weights` is the smallest candidate and `prec` must name THAT candidate —
  // the modal used to print the base precision (FP8) next to the NVFP4 size.
  assert.equal(blocked.weights, 336);
  assert.equal(blocked.prec, 'NVFP4');
  assert.equal(blocked.reason, 'quant');
  // 3x B200 = 3*(180*0.92) = 496.8GB: base FP8 671 doesn't fit; NVFP4 336 fits VRAM
  // AND is Blackwell-native → the variant is selected.
  app.setGpuType('B200-180GB');
  const r = modelFitsGPU(m, 3);
  assert.equal(r.fits, true);
  assert.equal(r.variant.prec, 'NVFP4');
  assert.equal(r.level, 'native');
});

// The bar and the ✓/✗ used to disagree: the bar was drawn from base-precision weights
// against a hardcoded 8-GPU denominator, while the verdict came from the fitting
// variant against the SELECTED count. modelFitsGPU now returns the numbers the bar is
// drawn from, so the two cannot drift apart.
test('modelFitsGPU: returns the weights/kv/usable it actually decided on', () => {
  app.setGpuType('B200-180GB');
  app.setKVContext(0);
  const m = MODELS_DATA.find(x => x.id === 120);
  const r = modelFitsGPU(m, 3);
  assert.equal(r.fits, true);
  assert.equal(r.weights, r.variant.vram, 'weights must be the variant that was chosen, not the base');
  assert.equal(r.usable, getGPUVRAM(3));
  assert.ok(r.weights + r.kv <= r.usable, 'the reported numbers must satisfy the fit they claim');

  // On a miss, weights = the model's SMALLEST candidate (its best case), so the bar
  // says "even the smallest quantization overflows" rather than overstating.
  const miss = modelFitsGPU(m, 1);
  assert.equal(miss.fits, false);
  const smallest = Math.min(m.vram, ...m.variants.map(v => v.vram));
  assert.equal(miss.weights, smallest);
});

test('modelFitsGPU: fit is monotonic in GPU count', () => {
  app.setGpuType('H100-80GB');
  for (const m of MODELS_DATA) {
    let prev = false;
    for (const n of [1, 2, 3, 4, 5, 6, 7, 8]) {
      const fits = modelFitsGPU(m, n).fits;
      if (prev) assert.equal(fits, true, `${m.name} fit regressed from ${n - 1}→${n} GPUs`);
      prev = fits;
    }
  }
});

// ---------------------------------------------------------------------------
// The "tight" verdict — a heuristic warning band, never a subtraction
// ---------------------------------------------------------------------------
// vLLM subtracts an activation/CUDA-graph peak it MEASURES at startup; the app cannot
// know it, so it flags (not rejects) fits with < TIGHT_HEADROOM_GB_PER_GPU × gpus left.
test('modelFitsGPU: a fit with under the per-GPU headroom band is tight, but still fits', () => {
  app.setGpuType('L4-24GB');       // 24 × 0.92 = 22.08 GB per GPU
  app.setMemUtil(0.92);
  app.setKVContext(0);
  const band = app.TIGHT_HEADROOM_GB_PER_GPU;
  assert.equal(band, 8);
  const synth = vram => ({ prec: 'BF16', vram, variants: [], kvBytesPerToken: 0, kvSource: 'none', totalParams: 1 });
  const r = modelFitsGPU(synth(20), 1);          // 22.08 − 20 = 2.08 GB left
  assert.equal(r.fits, true, 'tight is a warning, never a rejection');
  assert.equal(r.tight, true);
  assert.ok(Math.abs(r.headroom - 2.08) < 1e-9);
  assert.ok(r.weights + r.kv <= r.usable, 'nothing is subtracted from the budget');
});

test('modelFitsGPU: a fit with more than the band to spare is not tight', () => {
  app.setGpuType('L4-24GB');
  app.setMemUtil(0.92);
  app.setKVContext(0);
  const synth = vram => ({ prec: 'BF16', vram, variants: [], kvBytesPerToken: 0, kvSource: 'none', totalParams: 1 });
  const r = modelFitsGPU(synth(10), 1);          // 22.08 − 10 = 12.08 GB left
  assert.equal(r.fits, true);
  assert.equal(r.tight, false);
  assert.ok(Math.abs(r.headroom - 12.08) < 1e-9);
});

test('modelFitsGPU: the tight band scales with GPU count (8 GB per GPU, not per instance)', () => {
  app.setGpuType('L4-24GB');
  app.setMemUtil(0.92);
  app.setKVContext(0);
  const synth = vram => ({ prec: 'BF16', vram, variants: [], kvBytesPerToken: 0, kvSource: 'none', totalParams: 1 });
  // 2× L4 = 44.16 GB. 30 GB of weights leaves 14.16 GB: over one GPU's band, under two.
  const r2 = modelFitsGPU(synth(30), 2);
  assert.equal(r2.fits, true);
  assert.ok(r2.headroom > app.TIGHT_HEADROOM_GB_PER_GPU && r2.headroom < 2 * app.TIGHT_HEADROOM_GB_PER_GPU);
  assert.equal(r2.tight, true, 'headroom under 2 × band on 2 GPUs must be tight');
  // 4× L4 = 88.32 GB; 30 GB of weights leaves 58.32 GB, above 4 × 8 = 32.
  const r4 = modelFitsGPU(synth(30), 4);
  assert.equal(r4.fits, true);
  assert.equal(r4.tight, false);
});

test('modelFitsGPU: a miss is never tight, and "Any" carries no tight flag', () => {
  app.setGpuType('L4-24GB');
  app.setMemUtil(0.92);
  app.setKVContext(0);
  const synth = vram => ({ prec: 'BF16', vram, variants: [], kvBytesPerToken: 0, kvSource: 'none', totalParams: 1 });
  const miss = modelFitsGPU(synth(30), 1);
  assert.equal(miss.fits, false);
  assert.notEqual(miss.tight, true);
  assert.notEqual(modelFitsGPU(synth(30), 0).tight, true);
});

test('modelFitsGPU: tight counts the KV estimate too — Llama-3.1-8B BF16 on 1× L4 @ 8K is tight', () => {
  const m = MODELS_DATA.find(x => x.id === 115);   // Llama-3.1-8B-Instruct, BF16 16 GB
  app.setGpuType('L4-24GB');
  app.setMemUtil(0.92);
  app.setKVDtype('fp16');
  app.setKVContext(8192);
  const r = modelFitsGPU(m, 1);                    // 22.08 − 16 − ~1.07 ≈ 5.0 GB left
  assert.equal(r.fits, true);
  assert.equal(r.prec, 'BF16');
  assert.equal(r.tight, true);
  assert.ok(r.headroom < 8 && r.headroom > 0);
  // Its FP8 variant (8 GB) on the same GPU leaves ~13 GB, so it would not be tight.
  const fp8 = { ...m, prec: 'FP8', vram: 8, variants: [] };
  const r8 = modelFitsGPU(fp8, 1);
  assert.equal(r8.fits, true);
  assert.equal(r8.tight, false);
  app.setKVContext(0);
});

// ---------------------------------------------------------------------------
// KV-cache estimate (#12)
// ---------------------------------------------------------------------------
test('estKVCacheGB: zero when disabled, positive and monotonic in context', () => {
  const m = MODELS_DATA.find(x => x.id === 112); // Llama-3.3-70B
  assert.equal(estKVCacheGB(m, 0), 0);
  const a = estKVCacheGB(m, 32768);
  const b = estKVCacheGB(m, 131072);
  assert.ok(a > 0 && b > a, 'KV should grow with context length');
});

test('estKVCacheGB: uses exact attention geometry (kvBytesPerToken) when present', () => {
  const m = MODELS_DATA.find(x => x.kvBytesPerToken && !x.kvSlidingBytesPerToken);
  assert.ok(m, 'expected at least one full-attention model with synced KV geometry');
  // geometry path is exact: bytes/token × tokens / 1e9, independent of totalParams
  assert.equal(estKVCacheGB(m, 100000), m.kvBytesPerToken * 100000 / 1e9);
  assert.equal(estKVCacheGB(m, 0), 0);
});

// The correction that matters most: sliding-window layers are CAPPED at the window,
// so their KV stops growing once context exceeds it. Treating every layer as full
// attention over-counted Gemma-class models by several × at long context.
test('estKVCacheGB: sliding-window KV is capped at the window, not the context', () => {
  const m = MODELS_DATA.find(x => x.kvSlidingBytesPerToken > 0 && x.kvWindow > 0);
  assert.ok(m, 'expected at least one sliding-window model');
  const win = m.kvWindow;
  const expected = t => (m.kvBytesPerToken * t + m.kvSlidingBytesPerToken * Math.min(t, win)) / 1e9;
  assert.equal(estKVCacheGB(m, win), expected(win));
  assert.equal(estKVCacheGB(m, 131072), expected(131072));
  // Beyond the window, ONLY the full-attention layers keep growing.
  const growth = estKVCacheGB(m, 131072 * 2) - estKVCacheGB(m, 131072);
  assert.equal(growth, m.kvBytesPerToken * 131072 / 1e9);
  // And it must be strictly cheaper than pretending every layer were full attention.
  const naive = (m.kvBytesPerToken + m.kvSlidingBytesPerToken) * 131072 / 1e9;
  assert.ok(estKVCacheGB(m, 131072) < naive, 'sliding KV must be below the full-attention upper bound');
});

// Qwen2/Qwen2.5 configs DECLARE sliding_window but disable it via use_sliding_window:false.
// Honouring the window anyway capped Qwen2.5-VL-7B's KV at 32K while its real context is
// 128K — a 4x UNDER-count, which makes a model claim to fit on GPUs it doesn't. The
// generator now gates on the flag; this asserts those models are treated as full attention.
test('data: models that disable sliding-window (use_sliding_window:false) are full attention', () => {
  for (const name of ['Qwen2.5-VL-7B-Instruct', 'Qwen2.5-32B']) {
    const m = MODELS_DATA.find(x => x.name === name);
    assert.ok(m, `${name} missing from dataset`);
    assert.ok(m.kvBytesPerToken > 0, `${name} must have full-attention KV, not a disabled window`);
    assert.ok(!m.kvSlidingBytesPerToken, `${name} must not carry sliding KV — its window is disabled`);
  }
});

// Guard the harmful direction generally: a model must never cap its KV below its own
// advertised context unless it genuinely has sliding layers with a smaller window.
test('data: no model silently caps KV below its context without sliding layers', () => {
  for (const m of MODELS_DATA) {
    if (m.kvSource === 'none' || m.kvBytesPerToken == null) continue;
    if (m.kvWindow && !m.kvSlidingBytesPerToken) {
      assert.fail(`${m.name} declares a KV window but no sliding layers to apply it to`);
    }
  }
});

// THE SMELL TEST. A KV-bearing model advertising a 1M context cannot need ~0 GB of KV to
// serve it. This exact absurdity shipped: DeepSeek-V4's config declares `sliding_window:128`
// alongside SPARSE attention (index_topk) — but sparse attention changes which tokens you
// ATTEND TO, not which you STORE, so the full cache is still kept. Reading that window as a
// cache cap reported 0.016 GB of KV for a 284B model at 1M context. Any future architecture
// that trips this assertion is being mis-parsed in the dangerous (under-counting) direction.
test('data: KV-bearing models need a non-trivial cache at their own advertised context', () => {
  const MIN_GB_PER_100K = 0.05;   // absurdly generous floor; real models are 1-3 orders above
  for (const m of MODELS_DATA) {
    if (m.kvSource === 'none' || !m.contextLength) continue;
    const ctx = Math.min(m.contextLength, 131072);
    const gb = estKVCacheGB(m, ctx);
    assert.ok(
      gb >= MIN_GB_PER_100K * (ctx / 100000),
      `${m.name} claims only ${gb.toFixed(4)} GB of KV at ${ctx} tokens — implausible; ` +
      `its config is almost certainly being mis-parsed (a declared sliding_window that ` +
      `does not actually cap the cache?).`
    );
  }
});

// MLA must not be scored with the GQA formula (it over-counts ~20x) and must not be missed
// (DeepSeek-V4 spells its latent as num_key_value_heads:1 + head_dim + qk_rope_head_dim
// rather than V3's kv_lora_rank). Both DeepSeek generations should land in a sane band.
test('data: MLA models have a compact per-token cache, not a GQA-sized one', () => {
  for (const name of ['DeepSeek-V4-Flash', 'DeepSeek-V4-Pro']) {
    const m = MODELS_DATA.find(x => x.name === name);
    if (!m) continue;
    const at1m = estKVCacheGB(m, 1048576);
    assert.ok(at1m > 10 && at1m < 200, `${name} KV@1M = ${at1m.toFixed(1)}GB, outside the sane MLA band`);
  }
});

test('estKVCacheGB: FP8 KV cache (--kv-cache-dtype fp8) halves the footprint', () => {
  const m = MODELS_DATA.find(x => x.kvBytesPerToken > 0);
  app.setKVDtype('fp16');
  const fp16 = estKVCacheGB(m, 131072);
  app.setKVDtype('fp8');
  assert.equal(estKVCacheGB(m, 131072), fp16 / 2);
  app.setKVDtype('fp16');
});

test('estKVCacheGB: no-KV models (diffusion/generative) never consume KV at any context', () => {
  const none = MODELS_DATA.filter(m => m.kvSource === 'none');
  assert.ok(none.length > 0, 'expected some single-pass generative models');
  for (const m of none) {
    assert.equal(estKVCacheGB(m, 1048576), 0, `${m.name} must not consume KV`);
  }
});

test('data: KV geometry fields are non-negative integers with a known provenance', () => {
  const SOURCES = new Set(['config', 'mirror', 'estimate', 'none']);
  for (const m of MODELS_DATA) {
    if (m.kvBytesPerToken == null) continue;
    assert.ok(Number.isInteger(m.kvBytesPerToken) && m.kvBytesPerToken >= 0, `${m.name} kvBytesPerToken`);
    assert.ok(SOURCES.has(m.kvSource), `${m.name} kvSource must be one of ${[...SOURCES]}, got ${m.kvSource}`);
    // A sliding-layer budget is meaningless without the window that caps it.
    if (m.kvSlidingBytesPerToken) {
      assert.ok(m.kvWindow > 0, `${m.name} has sliding KV but no kvWindow to cap it`);
    }
  }
});

// ---------------------------------------------------------------------------
// Worst-case concurrency — the KV pool left after weights
// ---------------------------------------------------------------------------
test('maxConcurrentRequests: derives from the KV pool, and shrinks as context grows', () => {
  app.setGpuType('H200-141GB');
  app.setMemUtil(0.95);
  const m = MODELS_DATA.find(x => x.kvBytesPerToken > 0 && x.vram < 40);
  const at32k = app.maxConcurrentRequests(m, m.vram, 2, 32768);
  const at128k = app.maxConcurrentRequests(m, m.vram, 2, 131072);
  assert.ok(at32k > 0, 'should fit at least one request at 32K');
  assert.ok(at128k <= at32k, 'longer context must not increase concurrency');
  assert.equal(app.maxConcurrentRequests(m, m.vram, 2, 0), null, 'null when KV estimate is off');
});

test('modelFitsGPU: enabling the KV estimate can turn a fit into a non-fit', () => {
  app.setGpuType('H100-80GB');
  // find a model that fits on 1 GPU on weights alone but is close to the limit
  const m = MODELS_DATA.find(x => {
    app.setKVContext(0);
    return modelFitsGPU(x, 1).fits && x.vram > 60 && x.variants.length === 0;
  });
  if (m) {
    app.setKVContext(0);
    assert.equal(modelFitsGPU(m, 1).fits, true);
    app.setKVContext(1048576);                 // 1M tokens → large KV
    assert.equal(modelFitsGPU(m, 1).fits, false);
  }
  app.setKVContext(0);                          // reset shared state
});

// ---------------------------------------------------------------------------
// Data integrity — guards against future MODELS_DATA edits
// ---------------------------------------------------------------------------
test('data: all model ids are unique', () => {
  const ids = MODELS_DATA.map(m => m.id);
  assert.equal(new Set(ids).size, ids.length);
});

test('data: every model has required, well-typed fields', () => {
  for (const m of MODELS_DATA) {
    assert.equal(typeof m.id, 'number', `${m.name} id`);
    assert.ok(m.name && typeof m.name === 'string');
    assert.ok(m.provider && typeof m.provider === 'string');
    assert.equal(typeof m.totalParams, 'number');
    assert.ok(m.vram > 0, `${m.name} vram must be > 0`);
    assert.ok(Array.isArray(m.variants), `${m.name} variants must be an array`);
    assert.ok(m.hf_url && m.hf_url.includes('/'), `${m.name} hf_url must look like provider/model`);
  }
});

// Benchmarks were REMOVED, not merely hidden: only 2 of 137 models expose structured
// eval metrics on HuggingFace, so the old hand-curated MMLU/HumanEval numbers had no
// verifiable source. Unsourced scores rendered as confident bars (and sortable!) are
// worse than none — this guards against them creeping back in.
test('data: no unsourced benchmark scores are carried in the dataset', () => {
  for (const m of MODELS_DATA) {
    assert.equal(m.benchmark, undefined, `${m.name} must not carry unsourced benchmark scores`);
    assert.equal(m.tested, undefined, `${m.name} must not carry a meaningless tested flag`);
  }
});

test('data: every precision string normalizes to a known canonical (or null) without throwing', () => {
  const known = new Set(['BF16', 'FP8', 'INT8', 'INT4', 'NVFP4', 'MXFP4', 'MXFP8', null]);
  for (const m of MODELS_DATA) {
    assert.ok(known.has(normalizePrec(m.prec)), `${m.name} base prec ${m.prec}`);
    for (const v of m.variants) {
      // variants may carry exotic notes (e.g. "300B-A47B") that normalize to null — allowed
      assert.doesNotThrow(() => normalizePrec(v.prec));
    }
  }
});

test('data: recipe_id, when present, is a same-target path differing only by casing from hf_url', () => {
  for (const m of MODELS_DATA) {
    if (!m.recipe_id) continue;
    assert.notEqual(m.recipe_id, m.hf_url, `${m.name} recipe_id should differ from hf_url when set`);
    assert.equal(m.recipe_id.toLowerCase(), m.hf_url.toLowerCase(), `${m.name} recipe_id must match hf_url case-insensitively`);
  }
});

test('data: every GPU has a tri-state quant-compat map with valid levels', () => {
  for (const g of Object.keys(GPU_CONFIG)) {
    const map = GPU_QUANT_COMPAT[g];
    assert.ok(map && typeof map === 'object' && !Array.isArray(map), `${g} missing quant-compat map`);
    for (const [fmt, level] of Object.entries(map)) {
      assert.ok(level === 'native' || level === 'sw', `${g}.${fmt} level must be native|sw, got ${level}`);
    }
    assert.equal(map.BF16, 'native', `${g} must support BF16 natively`);
  }
});

test('B300-288GB is in GPU_CONFIG and GPU_QUANT_COMPAT with NVFP4/MXFP8 native (INT8 sw)', () => {
  const b300 = GPU_CONFIG['B300-288GB'];
  assert.ok(b300, 'B300-288GB must exist in GPU_CONFIG');
  assert.equal(b300.vram, 288);
  assert.equal(b300.architecture, 'Blackwell Ultra');
  assert.equal(b300.sm, 'sm_103');
  assert.equal(b300.memory, 'HBM3e');

  const compat = GPU_QUANT_COMPAT['B300-288GB'];
  assert.ok(compat, 'B300-288GB must exist in GPU_QUANT_COMPAT');
  assert.equal(compat.NVFP4, 'native');
  assert.equal(compat.MXFP8, 'native');
  assert.equal(compat.INT8, 'sw');
});

test('modelFitsGPU: 240 GB weight-only model with KV off fits on 1x B300 at util 0.92, not 1x B200', () => {
  app.setMemUtil(0.92);
  app.setKVContext(0);
  const model240 = { prec: 'FP8', vram: 240, variants: [], kvBytesPerToken: 0, kvSource: 'none', totalParams: 240 };

  app.setGpuType('B300-288GB');
  const fitB300 = modelFitsGPU(model240, 1);
  assert.equal(fitB300.fits, true);
  assert.ok(Math.abs(fitB300.usable - 288 * 0.92) < 1e-9);

  app.setGpuType('B200-180GB');
  const fitB200 = modelFitsGPU(model240, 1);
  assert.equal(fitB200.fits, false);
  assert.equal(fitB200.reason, 'vram');
  assert.ok(Math.abs(fitB200.usable - 180 * 0.92) < 1e-9);
});

test('data: every Dec 2026 seasonal model (ids 151-170) has kvSource and non-trivial KV at its advertised context', () => {
  app.setKVDtype('fp16');
  const added = MODELS_DATA.filter(m => m.id >= 151 && m.id <= 170);
  assert.equal(added.length, 20, `expected 20 seasonal models, got ${added.length}`);
  for (const m of added) {
    assert.ok(['config', 'mirror', 'estimate'].includes(m.kvSource), `${m.name} kvSource missing/invalid: ${m.kvSource}`);
    assert.ok(m.contextLength > 0, `${m.name} contextLength must be > 0`);
    const kvGB = estKVCacheGB(m, m.contextLength);
    assert.ok(kvGB >= 1.0, `${m.name} KV @ ${m.contextLength} = ${kvGB.toFixed(3)} GB is implausibly small`);
  }
});

test('data: Dec 2026 additions Ergo (171) and DeepSeek-V4.1-Flash-1017 (172) carry config KV and a real cache at their context', () => {
  app.setKVDtype('fp16');
  const added = MODELS_DATA.filter(m => m.id === 171 || m.id === 172);
  assert.equal(added.length, 2);
  for (const m of added) {
    assert.equal(m.kvSource, 'config', `${m.name} kvSource`);
    assert.equal(m.contextLength, 1048576, `${m.name} context`);
    assert.ok(estKVCacheGB(m, m.contextLength) >= 1.0, `${m.name} KV implausibly small`);
  }
  // Ergo: 64 layers, every 4th global -> 16 full + 48 local layers, 8 KV heads x 128 dims, window 512
  const ergo = MODELS_DATA.find(m => m.id === 171);
  assert.equal(ergo.kvBytesPerToken, 16 * 2 * 8 * 128 * 2);
  assert.equal(ergo.kvSlidingBytesPerToken, 48 * 2 * 8 * 128 * 2);
  assert.equal(ergo.kvWindow, 512);
  assert.equal(ergo.vram, 626, 'Ergo MXFP4 vram = checkpoint size');
});

test('precSupportLevel & isPrecCompatible: INT8 is sw on all Blackwell (B100/B200/B300), native on L4/A100/H100/H200, and still passes quant gate', () => {
  for (const g of ['B100-192GB', 'B200-180GB', 'B300-288GB']) {
    assert.equal(GPU_QUANT_COMPAT[g].INT8, 'sw', `${g} INT8 must be sw`);
    assert.equal(precSupportLevel('INT8', g), 'sw', `${g} precSupportLevel INT8`);
    assert.equal(isPrecCompatible('INT8', g), true, `${g} INT8 must remain compatible via sw fallback`);
  }
  for (const g of ['L4-24GB', 'A100-80GB', 'H100-80GB', 'H200-141GB']) {
    assert.equal(GPU_QUANT_COMPAT[g].INT8, 'native', `${g} INT8 must be native`);
    assert.equal(precSupportLevel('INT8', g), 'native', `${g} precSupportLevel INT8`);
    assert.equal(isPrecCompatible('INT8', g), true, `${g} INT8 compatible`);
  }
  // Verify an INT8-only synthetic model still fits Blackwell at 0.92 util (count does not drop)
  app.setMemUtil(0.92);
  app.setKVContext(0);
  const int8Only = { prec: 'INT8', vram: 100, variants: [], kvBytesPerToken: 0, kvSource: 'none', totalParams: 100 };
  for (const g of ['B100-192GB', 'B200-180GB', 'B300-288GB']) {
    app.setGpuType(g);
    const fit = modelFitsGPU(int8Only, 1);
    assert.equal(fit.fits, true, `INT8 model must still fit on ${g}`);
    assert.equal(fit.level, 'sw', `INT8 fit level on ${g} must report sw`);
  }
});

test('GPU_CONFIG: B200 is 180 GB per GPU as vLLM lists it, and every key names its own VRAM', () => {
  assert.equal(GPU_CONFIG['B200-180GB'].vram, 180);
  assert.equal(GPU_CONFIG['B200-192GB'], undefined);
  for (const [key, cfg] of Object.entries(GPU_CONFIG)) {
    assert.ok(key.endsWith(`-${cfg.vram}GB`), `${key} must end with its vram (${cfg.vram})`);
    assert.ok(cfg.name.endsWith(`${cfg.vram}GB`), `${key} name must show its vram`);
  }
});
