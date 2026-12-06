import type { TensorInfo, MetadataCoverage, ConfidenceLevel, ModelComponent } from './types'

export const DTYPE_BYTES: Record<string, number> = {
  BF16: 2,
  F16: 2,
  F32: 4,
  F64: 8,
  I8: 1,
  U8: 1,
  I16: 2,
  U16: 2,
  I32: 4,
  U32: 4,
  I64: 8,
  U64: 8,
  BOOL: 1,
  F8_E4M3: 1,
  F8_E5M2: 1,
}

// In-memory cache keyed by modelId@revision
interface CacheEntry {
  tensors: TensorInfo[]
  coverage: MetadataCoverage
  available: boolean
  note?: string | null
  weightMap?: Record<string, string>
  allShards?: string[]
  inspectedShards?: Set<string>
}

const INVENTORY_CACHE = new Map<string, CacheEntry>()
const SHARD_HEADER_CACHE = new Map<string, Record<string, any>>()

export function clearTensorCache(): void {
  INVENTORY_CACHE.clear()
  SHARD_HEADER_CACHE.clear()
}

function fastCompareName(a: TensorInfo, b: TensorInfo): number {
  return a.name < b.name ? -1 : a.name > b.name ? 1 : 0
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true
  if (err && typeof err === 'object' && 'name' in err && (err as any).name === 'AbortError') return true
  return false
}

function isSafeRangeResponse(res: Response, maxUnrangedBytes: number): boolean {
  if (res.status === 206) return true
  if (res.status !== 200) return false
  const contentRange = res.headers?.get?.('Content-Range') || res.headers?.get?.('content-range')
  if (contentRange) return true
  const contentLengthRaw = res.headers?.get?.('Content-Length') || res.headers?.get?.('content-length')
  if (contentLengthRaw !== null && contentLengthRaw !== undefined && contentLengthRaw !== '') {
    const contentLength = Number(contentLengthRaw)
    if (Number.isFinite(contentLength) && contentLength >= 0 && contentLength <= maxUnrangedBytes) {
      return true
    }
  }
  return false
}

async function cancelAndAbortResponse(res: Response, controller: AbortController): Promise<void> {
  try {
    await res.body?.cancel?.()
  } catch {
    // ignore stream cancel errors
  }
  controller.abort()
}

function linkAbortSignal(outer?: AbortSignal): { controller: AbortController; cleanup: () => void } {
  const controller = new AbortController()
  if (!outer) {
    return { controller, cleanup: () => {} }
  }
  if (outer.aborted) {
    controller.abort(outer.reason)
    return { controller, cleanup: () => {} }
  }
  const onAbort = () => controller.abort(outer.reason)
  outer.addEventListener('abort', onAbort, { once: true })
  return {
    controller,
    cleanup: () => outer.removeEventListener('abort', onAbort),
  }
}

/**
 * Fetch a safetensors file header safely using HTTP Range requests.
 * Requires HTTP 206 (or bounded Content-Range / small Content-Length) and aborts HTTP 200 streams
 * so multi-GB files are never downloaded.
 */
export async function fetchShardHeader(
  fileUrl: string,
  cacheKey: string,
  signal?: AbortSignal
): Promise<Record<string, any> | null> {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }
  if (SHARD_HEADER_CACHE.has(cacheKey)) {
    return SHARD_HEADER_CACHE.get(cacheKey)!
  }

  const probeLink = linkAbortSignal(signal)
  try {
    // 128KB initial probe
    const probeRes = await fetch(fileUrl, {
      headers: { Range: 'bytes=0-131071' },
      signal: probeLink.controller.signal,
    })

    if (!probeRes.ok && probeRes.status !== 206) {
      return null
    }

    if (!isSafeRangeResponse(probeRes, 2_000_000)) {
      await cancelAndAbortResponse(probeRes, probeLink.controller)
      return null
    }

    const buf = await probeRes.arrayBuffer()
    if (buf.byteLength < 8) return null

    const view = new DataView(buf)
    const low = view.getUint32(0, true)
    const high = view.getUint32(4, true)
    const headerLength = low + high * 0x100000000

    // Safety checks: header length must be positive and reasonable (< 35 MB)
    if (headerLength <= 0 || headerLength > 35_000_000) {
      return null
    }

    let jsonBuf: ArrayBuffer
    if (headerLength <= buf.byteLength - 8) {
      jsonBuf = buf.slice(8, 8 + headerLength)
    } else {
      // Header is larger than initial 128 KB probe, fetch exact header range
      const endByte = 8 + headerLength - 1
      const restLink = linkAbortSignal(signal)
      try {
        const restRes = await fetch(fileUrl, {
          headers: { Range: `bytes=8-${endByte}` },
          signal: restLink.controller.signal,
        })
        if (!restRes.ok && restRes.status !== 206) {
          return null
        }
        if (!isSafeRangeResponse(restRes, 35_000_000)) {
          await cancelAndAbortResponse(restRes, restLink.controller)
          return null
        }
        jsonBuf = await restRes.arrayBuffer()
      } finally {
        restLink.cleanup()
      }
    }

    const text = new TextDecoder('utf-8').decode(jsonBuf)
    const parsed = JSON.parse(text)
    SHARD_HEADER_CACHE.set(cacheKey, parsed)
    return parsed
  } catch (err) {
    if (isAbortError(err, signal)) {
      throw err
    }
    return null
  } finally {
    probeLink.cleanup()
  }
}

/**
 * Run tasks with a maximum concurrency limit
 */
async function runConcurrent<T, R>(
  items: T[],
  concurrency: number,
  fn: (item: T) => Promise<R>
): Promise<R[]> {
  const results: R[] = new Array(items.length)
  let index = 0

  async function worker() {
    while (index < items.length) {
      const i = index++
      results[i] = await fn(items[i])
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, items.length) }, () => worker())
  await Promise.all(workers)
  return results
}

export interface InventoryResult {
  tensors: TensorInfo[]
  available: boolean
  note?: string | null
  coverage: MetadataCoverage
}

export interface TensorIndex {
  find(layer: number | null, moduleOrCat: string, component?: ModelComponent): TensorInfo[]
  byLayer(layer: number | null, component?: ModelComponent): TensorInfo[]
}

/**
 * Build an O(1) lookup index over TensorInfo[] by (component, layer, module/category)
 */
export function indexTensors(tensors: TensorInfo[]): TensorIndex {
  const byMod = new Map<string, TensorInfo[]>()
  const byCat = new Map<string, TensorInfo[]>()
  const byLayerAll = new Map<string, TensorInfo[]>()

  const pushMap = (map: Map<string, TensorInfo[]>, key: string, t: TensorInfo) => {
    let arr = map.get(key)
    if (!arr) {
      arr = []
      map.set(key, arr)
    }
    arr.push(t)
  }

  for (const t of tensors) {
    const lKey = t.layer === null || t.layer === undefined ? 'null' : String(t.layer)
    const comp = t.component ?? 'unknown'

    pushMap(byLayerAll, `*:${lKey}`, t)
    pushMap(byLayerAll, `${comp}:${lKey}`, t)

    if (t.category !== 'quant_scale') {
      pushMap(byMod, `*:${lKey}:${t.module}`, t)
      pushMap(byMod, `${comp}:${lKey}:${t.module}`, t)
      if (t.category !== t.module) {
        pushMap(byCat, `*:${lKey}:${t.category}`, t)
        pushMap(byCat, `${comp}:${lKey}:${t.category}`, t)
      }
    } else {
      pushMap(byMod, `*:${lKey}:quant_scale`, t)
      pushMap(byMod, `${comp}:${lKey}:quant_scale`, t)
    }
  }

  return {
    find(layer: number | null, moduleOrCat: string, component?: ModelComponent): TensorInfo[] {
      const lKey = layer === null || layer === undefined ? 'null' : String(layer)
      const cKey = component ?? '*'
      const mList = byMod.get(`${cKey}:${lKey}:${moduleOrCat}`)
      const cList = byCat.get(`${cKey}:${lKey}:${moduleOrCat}`)
      if (mList && cList) return [...mList, ...cList]
      return mList ?? cList ?? []
    },
    byLayer(layer: number | null, component?: ModelComponent): TensorInfo[] {
      const lKey = layer === null || layer === undefined ? 'null' : String(layer)
      const cKey = component ?? '*'
      return byLayerAll.get(`${cKey}:${lKey}`) ?? []
    },
  }
}

function isPriorityTensorName(
  name: string,
  activeLayer?: number | null,
  activeVisionLayer?: number | null
): boolean {
  if (
    name.includes('embed_tokens') ||
    name.includes('wte') ||
    name.includes('wpe') ||
    name.includes('lm_head') ||
    name.includes('model.norm') ||
    name.includes('ln_f') ||
    name.includes('vision_') ||
    name.includes('visual.') ||
    name.includes('vit.') ||
    name.includes('dinov2.') ||
    name.includes('patch_embed') ||
    name.includes('patch_conv') ||
    name.includes('multi_modal_projector') ||
    name.includes('merger') ||
    name.includes('mlp1') ||
    name.includes('cross_attn')
  ) {
    return true
  }
  if (activeLayer !== undefined && activeLayer !== null) {
    if (name.includes(`layers.${activeLayer}.`) || name.includes(`.h.${activeLayer}.`)) {
      return true
    }
  }
  if (activeVisionLayer !== undefined && activeVisionLayer !== null) {
    if (name.includes(`blocks.${activeVisionLayer}.`) || name.includes(`layer.${activeVisionLayer}.`)) {
      return true
    }
  }
  return false
}

function buildTensorFromMeta(
  name: string,
  meta: any,
  shard: string
): TensorInfo {
  const hasShape = Boolean(meta && Array.isArray(meta.shape))
  const shape: number[] | null = hasShape ? meta.shape : null
  const numel: number | null = shape ? shape.reduce((a, b) => a * b, 1) : null
  const dtype: string | null = hasShape && meta.dtype ? String(meta.dtype).toUpperCase() : null
  const offsets = hasShape ? meta.data_offsets : null
  const nbytes =
    offsets && offsets.length === 2
      ? offsets[1] - offsets[0]
      : numel !== null && dtype && DTYPE_BYTES[dtype]
        ? numel * DTYPE_BYTES[dtype]
        : null

  return {
    name,
    shape,
    dtype,
    numel,
    bytes: nbytes,
    shard,
    module: 'unknown',
    category: 'unknown',
    layer: null,
    expert: null,
    is_verified_shape: hasShape,
  }
}

/**
 * Fetch tensor inventory and metadata coverage for a model checkpoint.
 * Supports sharded checkpoints via model.safetensors.index.json and single safetensors files.
 * Checks index.json first to avoid spurious 404 probes on sharded models.
 * Inspects all shard headers up to a safe limit (default 24 shards) using concurrent bounded HTTP Range requests.
 */
export async function fetchInventory(
  modelId: string,
  signal?: AbortSignal,
  revision = 'main',
  activeLayer?: number | null,
  activeVisionLayer: number | null = 0
): Promise<InventoryResult> {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }

  const cacheKey = `${modelId}@${revision}`
  if (INVENTORY_CACHE.has(cacheKey)) {
    const cached = INVENTORY_CACHE.get(cacheKey)!
    // If partial sharded checkpoint and activeLayer needs uninspected shards, fetch those missing shards
    if (
      cached.available &&
      cached.coverage.shardsNotInspected > 0 &&
      cached.weightMap &&
      cached.allShards &&
      cached.inspectedShards &&
      activeLayer !== undefined &&
      activeLayer !== null
    ) {
      const neededShards = new Set<string>()
      for (const [name, shard] of Object.entries(cached.weightMap)) {
        if (
          !cached.inspectedShards.has(shard) &&
          (name.includes(`layers.${activeLayer}.`) || name.includes(`.h.${activeLayer}.`))
        ) {
          neededShards.add(shard)
        }
      }
      if (neededShards.size > 0) {
        const extraHeaders = new Map<string, Record<string, any>>()
        await runConcurrent(Array.from(neededShards), 4, async shardName => {
          const shardUrl = `https://huggingface.co/${modelId}/resolve/${revision}/${shardName}`
          const header = await fetchShardHeader(shardUrl, `${cacheKey}:${shardName}`, signal)
          if (header) {
            extraHeaders.set(shardName, header)
            cached.inspectedShards!.add(shardName)
          }
        })
        if (extraHeaders.size > 0) {
          for (const t of cached.tensors) {
            const h = extraHeaders.get(t.shard)
            if (h && h[t.name] && Array.isArray(h[t.name].shape)) {
              const updated = buildTensorFromMeta(t.name, h[t.name], t.shard)
              t.shape = updated.shape
              t.dtype = updated.dtype
              t.numel = updated.numel
              t.bytes = updated.bytes
              t.is_verified_shape = true
            }
          }
          const verifiedCount = cached.tensors.filter(t => t.is_verified_shape).length
          const shardsNotInspected = cached.allShards.length - cached.inspectedShards.size
          cached.coverage = {
            ...cached.coverage,
            tensorsWithVerifiedShapes: verifiedCount,
            tensorsWithoutShapeMetadata: cached.tensors.length - verifiedCount,
            shardsInspected: cached.inspectedShards.size,
            shardsNotInspected,
            confidence: verifiedCount === cached.tensors.length ? 'verified' : 'partial',
          }
          cached.note =
            shardsNotInspected === 0
              ? `All ${cached.allShards.length} shards inspected (${verifiedCount} / ${cached.tensors.length} tensors verified)`
              : `${cached.inspectedShards.size} / ${cached.allShards.length} shards inspected (${verifiedCount} verified, ${cached.tensors.length - verifiedCount} uninspected)`
        }
      }
    }

    return {
      tensors: cached.tensors,
      available: cached.available,
      note: cached.note,
      coverage: cached.coverage,
    }
  }

  try {
    // -------------------------------------------------------------
    // Strategy 0: Check HF file tree API when available to avoid 404 console probes
    // -------------------------------------------------------------
    let hasIndex: boolean | null = null
    let hasSingle: boolean | null = null
    try {
      const treeUrl = `https://huggingface.co/api/models/${modelId}/tree/${revision}`
      const treeRes = await fetch(treeUrl, { signal })
      if (treeRes.ok && typeof treeRes.json === 'function') {
        const files = await treeRes.json()
        if (Array.isArray(files)) {
          hasIndex = files.some((f: any) => f?.path === 'model.safetensors.index.json')
          hasSingle = files.some((f: any) => f?.path === 'model.safetensors')
        }
      }
    } catch (err) {
      if (isAbortError(err, signal)) throw err
    }

    // -------------------------------------------------------------
    // Strategy 1: Sharded model via model.safetensors.index.json
    // -------------------------------------------------------------
    const indexRes =
      hasIndex !== false
        ? await fetch(`https://huggingface.co/${modelId}/raw/${revision}/model.safetensors.index.json`, { signal })
        : null

    if (indexRes && indexRes.ok) {
      const indexJson = await indexRes.json()
      const weightMap: Record<string, string> = indexJson.weight_map || {}
      const allShards: string[] = Array.from(new Set(Object.values(weightMap)))

      const MAX_SHARDS_TO_INSPECT = 24
      const shardsToInspect = new Set<string>()

      if (allShards.length <= MAX_SHARDS_TO_INSPECT) {
        allShards.forEach(s => shardsToInspect.add(s))
      } else {
        // Prioritize embeddings, lm_head, final_norm, vision/projector/cross_attn, and active layers
        for (const [name, shard] of Object.entries(weightMap)) {
          if (isPriorityTensorName(name, activeLayer, activeVisionLayer)) {
            shardsToInspect.add(shard)
          }
          if (shardsToInspect.size >= MAX_SHARDS_TO_INSPECT) break
        }
        // Fill remaining budget from beginning of shard list
        for (const shard of allShards) {
          if (shardsToInspect.size >= MAX_SHARDS_TO_INSPECT) break
          shardsToInspect.add(shard)
        }
      }

      const shardsList = Array.from(shardsToInspect)
      const shardHeaderMap = new Map<string, Record<string, any>>()
      await runConcurrent(shardsList, 6, async shardName => {
        const shardUrl = `https://huggingface.co/${modelId}/resolve/${revision}/${shardName}`
        const header = await fetchShardHeader(shardUrl, `${cacheKey}:${shardName}`, signal)
        if (header) {
          shardHeaderMap.set(shardName, header)
        }
      })

      const tensors: TensorInfo[] = []
      const inspectedShards = new Set<string>()
      for (const shard of allShards) {
        if (shardHeaderMap.has(shard)) {
          inspectedShards.add(shard)
        }
      }

      for (const [name, shard] of Object.entries(weightMap)) {
        const shardMeta = shardHeaderMap.get(shard)
        const meta = shardMeta ? shardMeta[name] : null
        tensors.push(buildTensorFromMeta(name, meta, shard))
      }

      tensors.sort(fastCompareName)

      const verifiedCount = tensors.filter(t => t.is_verified_shape).length
      const shardsNotInspected = allShards.length - inspectedShards.size
      const confidence: ConfidenceLevel =
        verifiedCount === tensors.length && shardsNotInspected === 0
          ? 'verified'
          : verifiedCount > 0
            ? 'partial'
            : 'config'

      const coverage: MetadataCoverage = {
        totalNamedTensors: tensors.length,
        tensorsWithVerifiedShapes: verifiedCount,
        tensorsWithoutShapeMetadata: tensors.length - verifiedCount,
        shardsInspected: inspectedShards.size,
        shardsNotInspected,
        confidence,
        modelRevision: revision,
      }

      const note =
        shardsNotInspected === 0
          ? `All ${allShards.length} shards inspected (${verifiedCount} / ${tensors.length} tensors verified)`
          : `${inspectedShards.size} / ${allShards.length} shards inspected (${verifiedCount} verified, ${tensors.length - verifiedCount} uninspected)`

      const entry: CacheEntry = {
        tensors,
        available: true,
        note,
        coverage,
        weightMap,
        allShards,
        inspectedShards,
      }
      INVENTORY_CACHE.set(cacheKey, entry)
      return { tensors, available: true, note, coverage }
    }

    // -------------------------------------------------------------
    // Strategy 2: Try single model.safetensors
    // -------------------------------------------------------------
    const singleUrl = `https://huggingface.co/${modelId}/resolve/${revision}/model.safetensors`
    const singleHeader =
      hasSingle !== false
        ? await fetchShardHeader(singleUrl, `${cacheKey}:single`, signal)
        : null

    if (singleHeader) {
      const tensors: TensorInfo[] = []
      for (const [name, meta] of Object.entries<any>(singleHeader)) {
        if (name === '__metadata__') continue
        tensors.push(buildTensorFromMeta(name, meta, 'model.safetensors'))
      }

      tensors.sort(fastCompareName)

      const verifiedCount = tensors.filter(t => t.is_verified_shape).length
      const coverage: MetadataCoverage = {
        totalNamedTensors: tensors.length,
        tensorsWithVerifiedShapes: verifiedCount,
        tensorsWithoutShapeMetadata: tensors.length - verifiedCount,
        shardsInspected: 1,
        shardsNotInspected: 0,
        confidence: verifiedCount === tensors.length ? 'verified' : 'partial',
        modelRevision: revision,
      }

      const res: InventoryResult = {
        tensors,
        available: true,
        note: `Single-file safetensors checkpoint verified (${tensors.length} tensors)`,
        coverage,
      }
      INVENTORY_CACHE.set(cacheKey, res)
      return res
    }

    // -------------------------------------------------------------
    // Strategy 3: No safetensors found on Hugging Face
    // -------------------------------------------------------------
    const emptyCoverage: MetadataCoverage = {
      totalNamedTensors: 0,
      tensorsWithVerifiedShapes: 0,
      tensorsWithoutShapeMetadata: 0,
      shardsInspected: 0,
      shardsNotInspected: 0,
      confidence: 'unknown',
      modelRevision: revision,
    }

    return {
      tensors: [],
      available: false,
      note: 'No safetensors checkpoint found on Hugging Face (config only)',
      coverage: emptyCoverage,
    }
  } catch (err: any) {
    if (isAbortError(err, signal)) {
      throw err
    }
    const errorCoverage: MetadataCoverage = {
      totalNamedTensors: 0,
      tensorsWithVerifiedShapes: 0,
      tensorsWithoutShapeMetadata: 0,
      shardsInspected: 0,
      shardsNotInspected: 0,
      confidence: 'unknown',
      modelRevision: revision,
    }
    return {
      tensors: [],
      available: false,
      note: `Safetensors metadata extraction error: ${err?.message || String(err)}`,
      coverage: errorCoverage,
    }
  }
}
