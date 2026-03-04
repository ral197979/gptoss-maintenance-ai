/**
 * AccessibleModal — WCAG 2.1 AA compliant modal wrapper
 *
 * Provides:
 *   - Focus trapping (focus-trap-react)
 *   - aria-modal, role="dialog", aria-labelledby
 *   - Escape key close
 *   - Focus returns to trigger on close
 *   - Body scroll lock
 *   - Backdrop click to close
 *
 * Usage:
 *   <AccessibleModal
 *     isOpen={open}
 *     onClose={() => setOpen(false)}
 *     title="Edit Asset"
 *     titleId="edit-asset-dialog"
 *   >
 *     ...children
 *   </AccessibleModal>
 */
import { useEffect, useRef } from 'react';
import FocusTrap from 'focus-trap-react';
import { X } from 'lucide-react';

export default function AccessibleModal({
  isOpen,
  onClose,
  title,
  titleId,
  description,
  descriptionId,
  size = 'md',
  children,
  hideHeader = false,
}) {
  const previousFocusRef = useRef(null);

  const SIZES = {
    sm:  'max-w-md',
    md:  'max-w-lg',
    lg:  'max-w-2xl',
    xl:  'max-w-4xl',
    '2xl': 'max-w-6xl',
  };

  // Lock body scroll while open
  useEffect(() => {
    if (!isOpen) return;
    previousFocusRef.current = document.activeElement;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = '';
      // Return focus to the element that opened the modal
      previousFocusRef.current?.focus();
    };
  }, [isOpen]);

  if (!isOpen) return null;

  const generatedTitleId = titleId || `modal-title-${Math.random().toString(36).slice(2)}`;

  return (
    <FocusTrap
      focusTrapOptions={{
        allowOutsideClick: false,
        escapeDeactivates: true,
        onDeactivate: onClose,
      }}
    >
      {/* Backdrop */}
      <div
        className="fixed inset-0 z-50 flex items-center justify-center p-4"
        role="presentation"
      >
        {/* Semi-transparent overlay */}
        <div
          className="absolute inset-0 bg-black/50"
          onClick={onClose}
          aria-hidden="true"
        />

        {/* Dialog panel */}
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby={generatedTitleId}
          aria-describedby={descriptionId}
          className={`relative bg-white rounded-xl shadow-2xl w-full ${SIZES[size] || SIZES.md} max-h-[90vh] flex flex-col`}
        >
          {/* Header */}
          {!hideHeader && (
            <div className="flex items-center justify-between px-6 py-4 border-b border-gray-200 flex-shrink-0">
              <h2
                id={generatedTitleId}
                className="text-lg font-semibold text-gray-900"
              >
                {title}
              </h2>
              <button
                onClick={onClose}
                className="p-1.5 rounded-lg text-gray-400 hover:text-gray-600 hover:bg-gray-100 transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500"
                aria-label="Close dialog"
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>
          )}

          {/* Description (screen-reader only if not visible) */}
          {description && (
            <p
              id={descriptionId}
              className="sr-only"
            >
              {description}
            </p>
          )}

          {/* Scrollable body */}
          <div className="overflow-y-auto flex-1">
            {children}
          </div>
        </div>
      </div>
    </FocusTrap>
  );
}
