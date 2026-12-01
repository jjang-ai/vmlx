import { writeFileSync, readFileSync } from 'fs'
import { join } from 'path'

export function addWeights(target: string, child: string): void {
  const root = JSON.parse(readFileSync(join(target, 'config.json'), 'utf8'))
  writeFileSync(join(target, 'config.json'), JSON.stringify({ ...root, hidden_size: 32, vocab_size: 64, num_hidden_layers: 2 }))
  const cfg = JSON.parse(readFileSync(join(target, child, 'config.json'), 'utf8'))
  writeFileSync(join(target, child, 'config.json'), JSON.stringify({ ...cfg, hidden_size: 32, vocab_size: 64, num_hidden_layers: 1, dflash_config: { target_layer_ids: [0] } }))
  const header = Buffer.from(JSON.stringify({
    'fc.weight': { dtype: 'F16', shape: [32, 32], data_offsets: [0, 2048] },
    'layers.0.self_attn.q_proj.weight': { dtype: 'F16', shape: [32, 32], data_offsets: [2048, 4096] }
  }))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  writeFileSync(join(target, child, 'model.safetensors'), Buffer.concat([length, header, Buffer.alloc(4096)]))
}
