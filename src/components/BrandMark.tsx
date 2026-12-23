/** The Underhood mark: a "U" cut into a gradient tile (same shape as public/favicon.svg). */
export function BrandMark({ className = 'brand-logo' }: { className?: string }) {
  return (
    <span className={className} aria-hidden="true">
      <svg viewBox="0 0 64 64">
        <path d="M19 16h8v18a5 5 0 0 0 10 0V16h8v18a13 13 0 0 1-26 0z" fill="currentColor" />
      </svg>
    </span>
  );
}
