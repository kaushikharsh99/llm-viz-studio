import { afterEach, describe, expect, it } from 'vitest'
import { loadModelEvidence } from '../../modular/evidence/loader'
import { clearLocalCheckpoints, getLocalCheckpoint, registerLocalCheckpointFiles } from './localCheckpoint'

function shard(fileName: string, tensorName: string, length: number): File {
  const dataLength = length * 4
  const json = JSON.stringify({
    [tensorName]: { dtype: 'F32', shape: [length], data_offsets: [0, dataLength] },
  })
  const header = new TextEncoder().encode(json.padEnd(Math.ceil(json.length / 8) * 8))
  const bytes = new Uint8Array(8 + header.length + dataLength)
  new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true)
  bytes.set(header, 8)
  return new File([bytes], fileName)
}

describe('local SafeTensors shard inventory', () => {
  afterEach(clearLocalCheckpoints)

  it.each([
    ['a.safetensors', 2, 'b.safetensors', 3],
    ['b.safetensors', 3, 'a.safetensors', 2],
    ['a.safetensors', 2, 'b.safetensors', 2],
  ])('rejects duplicate tensor names from %s and a second shard', async (a, lengthA, b, lengthB) => {
    await expect(registerLocalCheckpointFiles([shard(a, 'x', lengthA), shard(b, 'x', lengthB)]))
      .rejects.toThrow(`Tensor 'x' appears in both '${a}' and '${b}'.`)
    expect(getLocalCheckpoint(`local/${a.replace(/\.safetensors$/, '')}`)).toBeNull()
  })

  it('keeps inventory and evidence consistent for disjoint shards', async () => {
    const id = await registerLocalCheckpointFiles([
      shard('left.safetensors', 'left.weight', 2),
      shard('right.safetensors', 'right.weight', 3),
    ])
    const evidence = await loadModelEvidence(id)
    expect(evidence.inventory.tensors.map(t => [t.name, t.shape])).toEqual([
      ['left.weight', [2]],
      ['right.weight', [3]],
    ])
    expect(evidence.weightMap).toEqual({ 'left.weight': 'left.safetensors', 'right.weight': 'right.safetensors' })
    expect(evidence.tensorMeta).toEqual({
      'left.weight': { shape: [2], dtype: 'F32' },
      'right.weight': { shape: [3], dtype: 'F32' },
    })
  })
})
