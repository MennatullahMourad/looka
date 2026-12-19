// The LOOKA logo as in the design board: puffy blue letters with a white outline; the two "O"s
// are Looka's golden glasses (with a little feather on top), an eye looks out of the first one.
// Drawn in SVG (Fredoka for the letters) so it stays sharp at any size and needs no image file.
export function Logo({ width = 260, tagline = true }: { width?: number; tagline?: boolean }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 2 }}>
      <svg
        role="img"
        aria-label="LOOKA"
        viewBox="0 0 360 120"
        width={width}
        direction="ltr"
        style={{ display: 'block', direction: 'ltr', overflow: 'visible', filter: 'drop-shadow(0 4px 0 rgba(20, 70, 150, 0.22))' }}
      >
        <defs>
          <linearGradient id="logo-blue" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#4FA3F5" />
            <stop offset="0.55" stopColor="#2A73DA" />
            <stop offset="1" stopColor="#1B54B8" />
          </linearGradient>
          <linearGradient id="logo-gold" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#FFE07A" />
            <stop offset="1" stopColor="#F0A91E" />
          </linearGradient>
          <radialGradient id="logo-lens" cx="0.4" cy="0.35" r="0.8">
            <stop offset="0" stopColor="#FFFFFF" />
            <stop offset="1" stopColor="#D8ECFF" />
          </radialGradient>
        </defs>

        {/* letters L and KA: white outline first, then the blue fill */}
        <g fontFamily="Fredoka, 'Baloo Bhaijaan 2', sans-serif" fontWeight={700} fontSize={104} textAnchor="start">
          <text x="24" y="104" fill="#fff" stroke="#fff" strokeWidth="14" strokeLinejoin="round">L</text>
          <text x="226" y="104" fill="#fff" stroke="#fff" strokeWidth="14" strokeLinejoin="round">KA</text>
          <text x="24" y="104" fill="url(#logo-blue)">L</text>
          <text x="226" y="104" fill="url(#logo-blue)">KA</text>
        </g>

        {/* feather tuft above the glasses */}
        <path
          d="M118 22 C 134 6, 162 2, 176 12 C 186 4, 204 4, 214 14 C 198 10, 186 16, 178 26 C 168 16, 146 12, 118 22 Z"
          fill="url(#logo-gold)"
          stroke="#fff"
          strokeWidth="3"
          strokeLinejoin="round"
        />

        {/* the two O's = glasses */}
        {[112, 184].map((cx) => (
          <g key={cx}>
            <circle cx={cx} cy="66" r="40" fill="#fff" />
            <circle cx={cx} cy="66" r="35" fill="none" stroke="url(#logo-gold)" strokeWidth="5" />
            <circle cx={cx} cy="66" r="27" fill="none" stroke="url(#logo-blue)" strokeWidth="15" />
            <circle cx={cx} cy="66" r="19.5" fill="url(#logo-lens)" />
          </g>
        ))}
        {/* bridge of the glasses */}
        <path d="M144 58 Q 148 50 152 58" fill="none" stroke="url(#logo-gold)" strokeWidth="5" strokeLinecap="round" />

        {/* eye in the first O */}
        <circle cx="114" cy="68" r="12" fill="#1C2D55" />
        <circle cx="114" cy="68" r="6" fill="#0B1530" />
        <circle cx="119" cy="62" r="4" fill="#fff" />
        {/* a sparkle in the second O */}
        <path d="M184 58 l3 6 6 3 -6 3 -3 6 -3 -6 -6 -3 6 -3z" fill="#2FB3A6" />
      </svg>
      {/* the name in Arabic, small, under the logo (Menna 2026-11-03) */}
      <p style={{ fontSize: Math.round(width * 0.085), fontWeight: 800, color: 'var(--teal-dark)', lineHeight: 1.1, marginTop: 2 }}>لوكا</p>
      {tagline && (
        <p style={{ fontSize: Math.round(width * 0.07), fontWeight: 800, color: 'var(--blue-title)', lineHeight: 1.2 }}>
          عيون صغيرة · مغامرات كبيرة
        </p>
      )}
    </div>
  )
}
