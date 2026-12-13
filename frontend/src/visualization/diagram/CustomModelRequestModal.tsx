import { useEffect, useState } from 'react'
import type { ArchSpec } from '../../engine/spec'
import { CheckIcon, CloseIcon, ExternalLinkIcon } from '../../shared/ui/Icons'

export type CustomRequestScope =
  | 'Custom 3D Model'
  | 'Custom Watch Live Explanation'
  | 'Custom 2D Diagram'
  | 'Fix Formula / Accuracy'

export interface CustomModelRequestModalProps {
  open: boolean
  onClose: () => void
  modelId: string
  spec: ArchSpec | null
  initialScope?: CustomRequestScope
}

const ALL_SCOPES: CustomRequestScope[] = [
  'Custom 3D Model',
  'Custom Watch Live Explanation',
  'Custom 2D Diagram',
  'Fix Formula / Accuracy',
]

export default function CustomModelRequestModal({
  open,
  onClose,
  modelId,
  spec,
  initialScope = 'Custom Watch Live Explanation',
}: CustomModelRequestModalProps) {
  const [selectedScopes, setSelectedScopes] = useState<Set<CustomRequestScope>>(
    () => new Set([initialScope, 'Custom 3D Model'])
  )
  const [notes, setNotes] = useState('')
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!open) return
    setSelectedScopes(new Set([initialScope, 'Custom 3D Model']))
    setNotes('')
    setCopied(false)
  }, [open, initialScope, modelId])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation()
        onClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null

  const subfamily = spec?.domainClassification?.subfamilyId || spec?.subfamilyGraph?.subfamilyId || 'structural_only'
  const domainLabel = spec?.domainClassification?.domainLabel || spec?.subfamilyGraph?.domainLabel || 'Structural SafeTensors'
  const archName = spec?.architecture || spec?.structural?.pipelineClass || spec?.model_type || 'Unknown'
  const scopeList = selectedScopes.size > 0 ? Array.from(selectedScopes) : [initialScope]

  const issueTitle = `[Custom Model Request]: ${modelId} (${subfamily})`
  const issueBody = [
    '## Custom Model / Explanation Request',
    `- **Model ID:** \`${modelId}\``,
    `- **Detected Domain / Subfamily:** \`${domainLabel}\` / \`${subfamily}\``,
    `- **Architecture / Pipeline:** \`${archName}\``,
    `- **Current Mode:** ${spec?.modality === 'structural' ? 'Structural SafeTensors Auto-Discovery' : 'Composable Subfamily Auto-Discovery'}`,
    `- **Requested Upgrades:** ${scopeList.map(s => `\`${s}\``).join(', ')}`,
    '',
    '## Notes / Specific Details',
    notes.trim() || '_Requested custom hand-tuned 2D/3D architecture diagram and Watch Live Explanation._',
  ].join('\n')

  const githubIssueUrl =
    `https://github.com/kaushikharsh99/llm-viz-studio/issues/new` +
    `?labels=${encodeURIComponent('model-support,enhancement')}` +
    `&title=${encodeURIComponent(issueTitle)}` +
    `&body=${encodeURIComponent(issueBody)}`

  const toggleScope = (scope: CustomRequestScope) => {
    setSelectedScopes(prev => {
      const next = new Set(prev)
      if (next.has(scope)) {
        if (next.size > 1) next.delete(scope)
      } else {
        next.add(scope)
      }
      return next
    })
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(`${issueTitle}\n\n${issueBody}`)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2200)
    } catch {
      // Clipboard fallback ignored if blocked in non-HTTPS test context
    }
  }

  return (
    <div
      className="custom-request-backdrop"
      role="presentation"
      onClick={e => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        className="custom-request-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="custom-request-title"
      >
        <div className="custom-request-header">
          <div>
            <h3 id="custom-request-title">Request Custom Model &amp; Live Explanation</h3>
            <p className="custom-request-subtitle">
              This view uses structural auto-discovery from model metadata and SafeTensors.
            </p>
          </div>
          <button
            type="button"
            className="custom-request-close"
            onClick={onClose}
            aria-label="Close request window"
          >
            <CloseIcon size={14} />
          </button>
        </div>

        <div className="custom-request-body">
          <div className="custom-request-notice-box">
            <strong>Why auto-discovered diagrams may have minor errors:</strong>
            <p>
              For newly supported or non-standard Hugging Face checkpoints, LLMViz Studio generates 2D/3D blocks and Watch Live Explanation steps automatically using subfamily templates (`{subfamily}`) and SafeTensors shapes. Requesting a custom implementation lets maintainers hand-verify every formula, tensor connection, 3D mesh flow, and narration step.
            </p>
          </div>

          <div className="custom-request-meta-grid">
            <div>
              <span className="meta-k">Model</span>
              <code className="meta-v">{modelId}</code>
            </div>
            <div>
              <span className="meta-k">Detected Subfamily</span>
              <code className="meta-v">{subfamily}</code>
            </div>
          </div>

          <div className="custom-request-field">
            <span className="field-label">What are you requesting?</span>
            <div className="custom-request-scopes">
              {ALL_SCOPES.map(scope => {
                const active = selectedScopes.has(scope)
                return (
                  <button
                    key={scope}
                    type="button"
                    aria-pressed={active}
                    className={`scope-chip ${active ? 'is-active' : ''}`}
                    onClick={() => toggleScope(scope)}
                  >
                    {scope}
                  </button>
                )
              })}
            </div>
          </div>

          <label className="custom-request-field">
            <span className="field-label">Instructions / what looks wrong or needs customization (optional)</span>
            <textarea
              rows={3}
              value={notes}
              onChange={e => setNotes(e.target.value)}
              placeholder="e.g., Missing custom audio cross-attention bridge, layer count should be 32, or request dedicated 3D step narration for this model..."
            />
          </label>
        </div>

        <div className="custom-request-footer">
          <button type="button" className="toolbar-btn" onClick={handleCopy}>
            {copied ? <CheckIcon size={13} /> : null}
            <span>{copied ? 'Copied Details' : 'Copy Request Text'}</span>
          </button>
          <a
            href={githubIssueUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-submit-request"
          >
            <span>Submit Request on GitHub</span>
            <ExternalLinkIcon size={12} />
          </a>
        </div>
      </div>
    </div>
  )
}
