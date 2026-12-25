import { useEffect, useRef, type ReactNode } from 'react'
import { useTranslation } from '../../i18n'
import { X } from 'lucide-react'
import { createPortal } from 'react-dom'

interface ModalProps {
    title: string
    onClose: () => void
    children: ReactNode
    className?: string
}

export function Modal({ title, onClose, children, className = '' }: ModalProps) {
    const { t } = useTranslation()
    const overlayRef = useRef<HTMLDivElement>(null)

    // Close on Escape
    useEffect(() => {
        const handler = (e: KeyboardEvent) => {
            if (e.key === 'Escape') {
                e.stopPropagation()
                onClose()
            }
        }
        window.addEventListener('keydown', handler)
        return () => window.removeEventListener('keydown', handler)
    }, [onClose])

    // Close on backdrop click
    const handleOverlayClick = (e: React.MouseEvent) => {
        if (e.target === overlayRef.current) onClose()
    }

    return createPortal(
        <div
            ref={overlayRef}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/65"
            onClick={handleOverlayClick}
        >
            <div
                className={`relative bg-popover border border-border rounded-xl p-6 ${className}`}
                style={{ boxShadow: 'var(--elev-float)' }}
            >
                {/* Header */}
                <div className="flex items-center justify-between mb-4">
                    <h2 className="text-base font-semibold text-foreground">{title}</h2>
                    <button
                        onClick={onClose}
                        className="h-7 w-7 inline-flex items-center justify-center rounded-md text-muted-foreground hover:text-foreground hover:bg-accent"
                        aria-label={t('ui.modal.closeAria')}
                    >
                        <X className="h-4 w-4" />
                    </button>
                </div>
                {children}
            </div>
        </div>,
        document.body
    )
}
