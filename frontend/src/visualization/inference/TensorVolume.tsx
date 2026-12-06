import { useState } from 'react'
import type { ChannelTensor } from '../../engine/inference/tinyRecall'

export interface TensorVolumeProps {
  tensor: ChannelTensor
  position: number
  formula?: string
}

export default function TensorVolume({ tensor, position, formula }: TensorVolumeProps) {
  const [hovered, setHovered] = useState<{ x: number; y: number; value: number } | null>(null)
  const { values } = tensor

  if (!values || values.length === 0 || !values[0] || values[0].length === 0) {
    return (
      <figure className="inference-volume">
        <div className="inference-volume-empty" role="status">
          No tensor entries available to plot.
        </div>
        {formula && <p className="inference-volume-formula">{formula}</p>}
      </figure>
    )
  }

  const rows = values.length
  const columns = values[0].length
  const max = tensor.probability ? 1 : Math.max(1e-9, ...values.flat().filter(Number.isFinite).map(Math.abs))
  const cell = Math.min(30, 660 / (rows + columns))
  const amplitude = cell * 1.7
  const width = (rows + columns) * cell + 30
  const height = (rows + columns) * cell * 0.4 + amplitude * 2 + 40
  const project = (column: number, row: number, z: number) =>
    `${15 + (rows + column - row) * cell},${amplitude + 14 + (column + row) * cell * 0.4 - z}`

  const cells = values
    .flatMap((row, y) => row.map((value, x) => ({ x, y, value })))
    .sort((a, b) => a.x + a.y - (b.x + b.y))

  const hoveredRow = hovered ? (tensor.rowLabels?.[hovered.y] ?? hovered.y) : null
  const hoveredCol = hovered ? (tensor.columnLabels?.[hovered.x] ?? hovered.x) : null
  const hoveredVal = hovered
    ? Number.isFinite(hovered.value)
      ? hovered.value.toFixed(4)
      : '−∞ (masked)'
    : null

  return (
    <figure className="inference-volume" onMouseLeave={() => setHovered(null)}>
      <div className="inference-volume-meta">
        <span className="inference-volume-readout" aria-live="polite">
          {hovered
            ? `Cell [${hoveredRow}, ${hoveredCol}] = ${hoveredVal}`
            : 'Hover a cell to inspect exact index and value'}
        </span>
        {formula && <code className="inference-volume-formula">{formula}</code>}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${tensor.name} shown as a three-dimensional signed value plot`}
      >
        {cells.map(({ x, y, value }) => {
          const finite = Number.isFinite(value)
          const z = finite ? (value / max) * amplitude : 0
          const start = project(x, y, 0)
          const right = project(x + 0.84, y, 0)
          const bottom = project(x + 0.84, y + 0.84, 0)
          const left = project(x, y + 0.84, 0)
          const a = project(x, y, z)
          const b = project(x + 0.84, y, z)
          const c = project(x + 0.84, y + 0.84, z)
          const d = project(x, y + 0.84, z)
          const color = value < 0 ? ['#de9d71', '#b56941', '#8c4528'] : ['#65b6c2', '#318394', '#1c6271']
          const row = tensor.rowLabels?.[y] ?? y
          const column = tensor.columnLabels?.[x] ?? x
          const isHovered = hovered?.x === x && hovered?.y === y
          const baseTile = (
            <polygon
              points={`${start} ${right} ${bottom} ${left}`}
              fill={finite ? (y === position ? '#b8e0d7' : '#e8f0f3') : '#d3d9de'}
              fillOpacity={z < 0 ? 0.52 : 1}
              stroke={isHovered ? '#0a625d' : y === position ? '#367d74' : '#afc3ce'}
              strokeWidth={isHovered ? '1.5' : '.8'}
            />
          )

          return (
            <g
              key={`${y}-${x}`}
              tabIndex={0}
              onMouseEnter={() => setHovered({ x, y, value })}
              onFocus={() => setHovered({ x, y, value })}
            >
              <title>{`Position ${row} · Column ${column} · ${finite ? String(value) : 'masked'}`}</title>
              {z > 0 ? (
                <>
                  {baseTile}
                  <polygon points={`${b} ${c} ${bottom} ${right}`} fill={color[2]} />
                  <polygon points={`${d} ${c} ${bottom} ${left}`} fill={color[1]} />
                  <polygon points={`${a} ${b} ${c} ${d}`} fill={color[0]} stroke={color[2]} strokeWidth=".6" />
                </>
              ) : z < 0 ? (
                <>
                  <polygon points={`${a} ${b} ${c} ${d}`} fill={color[0]} stroke={color[2]} strokeWidth=".6" />
                  <polygon points={`${right} ${bottom} ${c} ${b}`} fill={color[2]} />
                  <polygon points={`${left} ${bottom} ${c} ${d}`} fill={color[1]} />
                  {baseTile}
                </>
              ) : (
                baseTile
              )}
            </g>
          )
        })}
      </svg>
      <figcaption>
        <span>
          {rows} positions × {columns} columns
        </span>
        <span>Height shows magnitude · blue positive · orange negative · translucent plane z = 0</span>
      </figcaption>
    </figure>
  )
}
