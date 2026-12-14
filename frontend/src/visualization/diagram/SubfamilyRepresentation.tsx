/**
 * Reusable Tier-2 Subfamily representation component.
 * Displays the shared subfamily computational pipeline, extracted architectural mechanisms,
 * tensor naming patterns, and alias compression without duplicating per-model logic.
 */
import React, { useMemo } from 'react'
import { extractSubfamilyCommonTraits } from '../../engine/domains/subfamilyMetadata'
import { listArchitecturesForSubfamily } from '../../engine/models'
import { FAMILY_PROFILES } from './FamilyRepresentation'
import type { DomainClassification } from '../../engine/domains/types'

export interface SubfamilyRepresentationProps {
  subfamilyId: string
  classification?: DomainClassification | null
  compact?: boolean
}

const OP_FILL: Record<string, string> = {
  io: '#f1f5f9',
  embed: '#ecfdf5',
  attention: '#e0e7ff',
  cross_attention: '#fce7f3',
  moe: '#fef3c7',
  mlp: '#f3e8ff',
  conv: '#ede9fe',
  ssm: '#cffafe',
  rnn: '#cffafe',
  graph_mp: '#d1fae5',
  spectral: '#e0e7ff',
  projector: '#fce7f3',
  sampler: '#fef3c7',
  renderer: '#ede9fe',
  pool: '#f1f5f9',
  head: '#f8fafc',
}

export const SubfamilyRepresentation: React.FC<SubfamilyRepresentationProps> = ({
  subfamilyId,
  classification,
  compact = false,
}) => {
  const traits = useMemo(
    () => extractSubfamilyCommonTraits(subfamilyId, classification),
    [subfamilyId, classification]
  )
  const modularArchs = useMemo(() => listArchitecturesForSubfamily(subfamilyId), [subfamilyId])
  const modularRepoCount = useMemo(
    () => modularArchs.reduce((acc, a) => acc + a.repos.length, 0),
    [modularArchs]
  )
  const profile = FAMILY_PROFILES[traits.domainFamily] ?? FAMILY_PROFILES.text
  const stages = traits.stageBadges.slice(0, 5)

  return (
    <section
      className="subfamily-rep-card"
      style={{
        background: '#ffffff',
        border: '1px solid #cbd5e1',
        borderLeft: `3.5px solid ${profile.accent}`,
        borderRadius: 8,
        padding: compact ? '8px 10px' : '10px 12px',
        marginTop: 8,
      }}
      aria-label={`Subfamily: ${traits.title}`}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 4 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: '#0f172a', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          Tier 2 · Subfamily Traits ({traits.priority})
        </span>
        <span style={{ fontSize: 10, fontFamily: 'ui-monospace, Menlo, monospace', color: '#64748b' }}>
          {traits.aliasCount} mapped aliases
        </span>
      </div>

      <div style={{ fontSize: 12.5, fontWeight: 700, color: '#0f172a', marginBottom: 2 }}>
        {traits.title}
      </div>
      <div style={{ fontSize: 10.5, fontFamily: 'ui-monospace, Menlo, monospace', color: '#475569', marginBottom: 6 }}>
        {traits.subfamilyId}
      </div>

      {stages.length > 0 && (
        <svg
          viewBox="0 0 320 52"
          style={{ width: '100%', height: compact ? 42 : 48, background: '#f8fafc', borderRadius: 6, border: '1px solid #e2e8f0', marginBottom: 6 }}
          role="img"
          aria-label="Subfamily shared stage pipeline"
        >
          {stages.map((st, idx) => {
            const boxW = Math.floor(286 / stages.length) - 6
            const gap = 8
            const x = 10 + idx * (boxW + gap)
            const fill = OP_FILL[st.opKind] ?? '#f8fafc'
            return (
              <g key={st.id}>
                <rect x={x} y={8} width={boxW} height={36} rx={5} fill={fill} stroke={profile.accent} strokeWidth={1.15} />
                <text x={x + boxW / 2} y={24} textAnchor="middle" fontSize={7.8} fontWeight={700} fill="#0f172a">
                  {st.label.slice(0, 12)}
                </text>
                <text x={x + boxW / 2} y={36} textAnchor="middle" fontSize={6.8} fontWeight={600} fill="#475569">
                  {st.badge.slice(0, 10)}
                </text>
                {idx < stages.length - 1 && (
                  <line x1={x + boxW + 1} y1={26} x2={x + boxW + gap - 1} y2={26} stroke={profile.accent} strokeWidth={1.2} />
                )}
              </g>
            )
          })}
        </svg>
      )}

      {!compact && (
        <div style={{ fontSize: 11, color: '#334155', lineHeight: 1.4 }}>
          <ul style={{ margin: '2px 0 0 16px', padding: 0 }}>
            {traits.sharedMechanisms.map(m => (
              <li key={m}>{m}</li>
            ))}
          </ul>
          {traits.tensorConventions.length > 0 && (
            <div style={{ marginTop: 4, fontSize: 10.5, color: '#64748b' }}>
              <strong>Tensor keys:</strong> <code>{traits.tensorConventions.join(', ')}</code>
            </div>
          )}
          {modularArchs.length > 0 && (
            <div style={{ marginTop: 4, fontSize: 10.5, color: '#475569' }}>
              <strong>Modular Tier 3:</strong> {modularArchs.length} architecture{modularArchs.length === 1 ? '' : 's'}
              {modularRepoCount > 0 ? ` covering ${modularRepoCount} verified HF checkpoints` : ''}
            </div>
          )}
        </div>
      )}
    </section>
  )
}
