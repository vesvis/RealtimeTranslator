/**
 * Zero-FOUC Theme Engine & Monochrome Inline SVG Icon Registry
 * Loaded synchronously in <head> before stylesheets render.
 */
(function (global) {
    'use strict';

    const STORAGE_KEY = 'rt_ui_theme';
    const DEFAULT_THEME = { direction: 'precision', surface: 'dark' };

    const DIRECTIONS = [
        {
            id: 'precision',
            name: 'Precision Utility',
            tagline: 'Stepped carbon/alabaster split-panes, hairline borders, calibrated telemetry.',
            fonts: 'Plus Jakarta Sans + IBM Plex Mono',
            defaultSurface: 'dark',
            swatches: {
                dark: ['oklch(0.190 0.009 255)', 'oklch(0.245 0.012 255)', 'oklch(0.670 0.145 252)'],
                light: ['oklch(0.968 0.004 255)', 'oklch(0.994 0.002 255)', 'oklch(0.460 0.135 252)']
            }
        },
        {
            id: 'editorial',
            name: 'Warm Editorial',
            tagline: 'Glare-free Urtext paper folio, upright serif reading, tactile lectern switches.',
            fonts: 'Newsreader + Source Sans 3 + Fira Code',
            defaultSurface: 'light',
            swatches: {
                light: ['oklch(0.976 0.007 94)', 'oklch(0.948 0.010 92)', 'oklch(0.385 0.066 216)'],
                dark: ['oklch(0.232 0.012 78)', 'oklch(0.198 0.012 78)', 'oklch(0.755 0.084 214)']
            }
        },
        {
            id: 'studio',
            name: 'Modern Studio',
            tagline: 'Matte graphite rail, sharp architectural frames, pinned stage teleprompter.',
            fonts: 'Space Grotesk + DM Sans + JetBrains Mono',
            defaultSurface: 'dark',
            swatches: {
                dark: ['oklch(0.178 0.014 240)', 'oklch(0.238 0.015 240)', 'oklch(0.800 0.145 78)'],
                light: ['oklch(0.175 0.012 240)', 'oklch(0.986 0.003 240)', 'oklch(0.800 0.145 78)']
            }
        }
    ];

    const THEME_COLORS = {
        precision: { dark: '#13161b', light: '#f4f6f9' },
        editorial: { dark: '#1a1714', light: '#f6f5f0' },
        studio: { dark: '#191d23', light: '#14171c' }
    };

    const VALID_DIRECTIONS = new Set(['precision', 'editorial', 'studio']);
    const VALID_SURFACES = new Set(['dark', 'light']);

    // Crisp monochrome 16x16 SVG icon paths (zero emojis, zero Unicode arrows/dots)
    const ICON_PATHS = {
        wave: '<path d="M2 8h1.5"/><path d="M5.5 5v6"/><path d="M8 2.5v11"/><path d="M10.5 4.5v7"/><path d="M13 6v4"/><path d="M14.5 8H16"/>',
        mic: '<rect x="5.5" y="1.5" width="5" height="8" rx="2.5"/><path d="M3 7.5v1a5 5 0 0 0 10 0v-1"/><path d="M8 13.5v2"/><path d="M5.5 15.5h5"/>',
        'mic-off': '<path d="M5.5 5.5v2a2.5 2.5 0 0 0 4.3 1.7"/><path d="M10.5 6.8V4a2.5 2.5 0 0 0-4.7-1.2"/><path d="M3 7.5v1a5 5 0 0 0 8.5 3.6"/><path d="M13 7.5v1c0 .8-.2 1.6-.5 2.3"/><path d="M8 13.5v2"/><path d="M5.5 15.5h5"/><path d="M2 2l12 12"/>',
        headphones: '<path d="M2.5 12V8a5.5 5.5 0 0 1 11 0v4"/><rect x="2" y="10" width="3" height="4.5" rx="1"/><rect x="11" y="10" width="3" height="4.5" rx="1"/>',
        radio: '<path d="M3.2 12.8a6.8 6.8 0 0 1 0-9.6"/><path d="M5.4 10.6a3.7 3.7 0 0 1 0-5.2"/><circle cx="8" cy="8" r="1.2"/><path d="M10.6 5.4a3.7 3.7 0 0 1 0 5.2"/><path d="M12.8 3.2a6.8 6.8 0 0 1 0 9.6"/>',
        settings: '<circle cx="8" cy="8" r="2.2"/><path d="M8 1.5v1.3M8 13.2v1.3M3.4 3.4l.9.9M11.7 11.7l.9.9M1.5 8h1.3M13.2 8h1.3M3.4 12.6l.9-.9M11.7 4.3l.9-.9"/>',
        sliders: '<path d="M2.5 4.5h11"/><path d="M2.5 11.5h11"/><circle cx="5.5" cy="4.5" r="1.6" fill="var(--surface-primary, currentColor)"/><circle cx="10.5" cy="11.5" r="1.6" fill="var(--surface-primary, currentColor)"/>',
        sun: '<circle cx="8" cy="8" r="3"/><path d="M8 1.5v1.3M8 13.2v1.3M1.5 8h1.3M13.2 8h1.3M3.4 3.4l.9.9M11.7 11.7l.9.9M3.4 12.6l.9-.9M11.7 4.3l.9-.9"/>',
        moon: '<path d="M13.2 9.8A5.5 5.5 0 0 1 6.2 2.8a5.5 5.5 0 1 0 7 7Z"/>',
        copy: '<rect x="5.5" y="5.5" width="8.5" height="8.5" rx="1.5"/><path d="M3.5 10.5H3a1.5 1.5 0 0 1-1.5-1.5V3A1.5 1.5 0 0 1 3 1.5h6A1.5 1.5 0 0 1 10.5 3v.5"/>',
        check: '<path d="M3 8.5l3.2 3.2L13 4.8"/>',
        qr: '<rect x="2" y="2" width="4.5" height="4.5" rx="0.6"/><rect x="9.5" y="2" width="4.5" height="4.5" rx="0.6"/><rect x="2" y="9.5" width="4.5" height="4.5" rx="0.6"/><path d="M9.5 9.5h2v2h-2zM13.5 9.5v4.5M9.5 13.5h2"/>',
        shuffle: '<path d="M2 4.5h2.5l6.5 7H14"/><path d="M12 9.5l2 2-2 2"/><path d="M2 11.5h2.5l1.8-2"/><path d="M9.7 6.5l1.3-2H14"/><path d="M12 2.5l2 2-2 2"/>',
        swap: '<path d="M3 5.5h10"/><path d="M10.5 3l2.5 2.5-2.5 2.5"/><path d="M13 10.5H3"/><path d="M5.5 8L3 10.5 5.5 13"/>',
        volume: '<polygon points="2.5,6 5.5,6 9,3 9,13 5.5,10 2.5,10"/><path d="M11.5 5.5a3.5 3.5 0 0 1 0 5"/><path d="M13.5 3.5a6.5 6.5 0 0 1 0 9"/>',
        'volume-x': '<polygon points="2.5,6 5.5,6 9,3 9,13 5.5,10 2.5,10"/><path d="M11.5 6l3 4"/><path d="M14.5 6l-3 4"/>',
        captions: '<rect x="1.5" y="3" width="13" height="10" rx="1.5"/><path d="M4.5 7h3"/><path d="M9.5 7h2"/><path d="M4.5 10h2"/><path d="M8.5 10h3"/>',
        'arrow-left': '<path d="M13 8H3"/><path d="M7 4L3 8l4 4"/>',
        'arrow-right': '<path d="M3 8h10"/><path d="M9 4l4 4-4 4"/>',
        'arrow-down': '<path d="M8 3v10"/><path d="M4 9l4 4 4-4"/>',
        'skip-forward': '<polygon points="3,3.5 9.5,8 3,12.5"/><path d="M12.5 3.5v9"/>',
        plus: '<path d="M8 3v10"/><path d="M3 8h10"/>',
        trash: '<path d="M2.5 4.5h11"/><path d="M6 4.5V3a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v1.5"/><path d="M4 4.5l.8 9a1 1 0 0 0 1 .9h4.4a1 1 0 0 0 1-.9l.8-9"/>',
        eye: '<path d="M1.5 8s2.5-4.5 6.5-4.5S14.5 8 14.5 8s-2.5 4.5-6.5 4.5S1.5 8 1.5 8Z"/><circle cx="8" cy="8" r="1.8"/>',
        'eye-off': '<path d="M2 2l12 12"/><path d="M6.7 3.7A7 7 0 0 1 14.5 8a9 9 0 0 1-1.9 2.5"/><path d="M4.1 5.1A8.8 8.8 0 0 0 1.5 8s2.5 4.5 6.5 4.5c1.3 0 2.5-.4 3.5-1"/>',
        x: '<path d="M4 4l8 8"/><path d="M12 4l-8 8"/>',
        alert: '<path d="M8 2.2L14.5 13.5H1.5L8 2.2Z"/><path d="M8 6.5v3.2"/><circle cx="8" cy="11.8" r="0.5" fill="currentColor"/>',
        book: '<path d="M2.5 3h4.2a1.8 1.8 0 0 1 1.3.6V13.5a1.5 1.5 0 0 0-1.3-.5H2.5V3Z"/><path d="M13.5 3H9.3a1.8 1.8 0 0 0-1.3.6V13.5a1.5 1.5 0 0 1 1.3-.5h4.2V3Z"/>',
        play: '<polygon points="4.5,3 13,8 4.5,13"/>',
        stop: '<rect x="3.5" y="3.5" width="9" height="9" rx="1"/>',
        user: '<circle cx="8" cy="5.2" r="2.6"/><path d="M2.8 13.8a5.2 5.2 0 0 1 10.4 0"/>',
        'log-out': '<path d="M6 2.5H3.5a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1H6"/><path d="M10.5 5l3 3-3 3"/><path d="M13.5 8H6"/>',
        sparkles: '<path d="M8 2l1.2 3.8L13 7l-3.8 1.2L8 12l-1.2-3.8L3 7l3.8-1.2L8 2Z"/>',
        flip: '<path d="M3 6.5V3.5h3"/><path d="M3.2 4A5.5 5.5 0 0 1 13 6.5"/><path d="M13 9.5v3h-3"/><path d="M12.8 12A5.5 5.5 0 0 1 3 9.5"/>',
        'chevron-down': '<path d="M4 6l4 4 4-4"/>',
        home: '<path d="M2.5 7.5L8 2.5l5.5 5"/><path d="M4 6.5v7h8v-7"/>',
        key: '<circle cx="5.2" cy="8" r="2.7"/><path d="M7.9 8h6.1"/><path d="M11.5 8v2.2"/><path d="M14 8v1.6"/>',
        external: '<path d="M9.5 2.5h4v4"/><path d="M13.5 2.5L7 9"/><path d="M12.5 9.5v3a1 1 0 0 1-1 1h-8a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1h3"/>',
        columns: '<rect x="2" y="2.5" width="12" height="11" rx="1.5"/><path d="M8 2.5v11"/>',
        upload: '<path d="M8 10.5V2.8"/><path d="M4.8 5.8L8 2.6l3.2 3.2"/><path d="M2.5 11.5v1a1.5 1.5 0 0 0 1.5 1.5h8a1.5 1.5 0 0 0 1.5-1.5v-1"/>',
        download: '<path d="M8 2.5v7.7"/><path d="M4.8 7.2L8 10.4l3.2-3.2"/><path d="M2.5 11.5v1a1.5 1.5 0 0 0 1.5 1.5h8a1.5 1.5 0 0 0 1.5-1.5v-1"/>',
        refresh: '<path d="M13.5 8a5.5 5.5 0 1 1-1.4-3.7"/><path d="M13.5 2.8v2.7h-2.7"/>',
        share: '<path d="M5.5 6.5h-1a1 1 0 0 0-1 1v5.5a1 1 0 0 0 1 1h7a1 1 0 0 0 1-1V7.5a1 1 0 0 0-1-1h-1"/><path d="M8 9.8V1.8"/><path d="M5.2 4.6L8 1.8l2.8 2.8"/>'
    };

    function sanitizeTheme(raw) {
        if (!raw || typeof raw !== 'object') return { ...DEFAULT_THEME };
        const direction = VALID_DIRECTIONS.has(raw.direction) ? raw.direction : DEFAULT_THEME.direction;
        const surface = VALID_SURFACES.has(raw.surface) ? raw.surface : DEFAULT_THEME.surface;
        return { direction, surface };
    }

    function readStored() {
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            if (!raw) return { ...DEFAULT_THEME };
            return sanitizeTheme(JSON.parse(raw));
        } catch {
            return { ...DEFAULT_THEME };
        }
    }

    function applyToDom(theme) {
        const clean = sanitizeTheme(theme);
        const root = document.documentElement;
        root.dataset.direction = clean.direction;
        root.dataset.surface = clean.surface;
        const meta = document.querySelector('meta[name="theme-color"]');
        if (meta && THEME_COLORS[clean.direction]) {
            meta.setAttribute('content', THEME_COLORS[clean.direction][clean.surface]);
        }
        return clean;
    }

    function get() {
        return sanitizeTheme({
            direction: document.documentElement.dataset.direction,
            surface: document.documentElement.dataset.surface
        });
    }

    function set(patch, { silent = false } = {}) {
        const current = get();
        const next = sanitizeTheme({ ...current, ...patch });
        applyToDom(next);
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        } catch {
            // Ignore private-browsing storage errors
        }
        if (!silent) {
            global.dispatchEvent(new CustomEvent('rt-theme-change', { detail: next }));
        }
        return next;
    }

    function toggleSurface() {
        const cur = get();
        return set({ surface: cur.surface === 'dark' ? 'light' : 'dark' });
    }

    function svg(name, size = 16) {
        const body = ICON_PATHS[name] || ICON_PATHS.wave;
        return `<svg viewBox="0 0 16 16" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="var(--icon-stroke, 1.5)" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
    }

    function hydrateIcons(root = document) {
        const placeholders = root.querySelectorAll('[data-rt-icon]');
        placeholders.forEach((node) => {
            const name = node.getAttribute('data-rt-icon');
            const size = Number(node.getAttribute('data-rt-size')) || 16;
            node.innerHTML = svg(name, size);
        });
    }

    function updateSurfaceToggleBtn(btn) {
        if (!btn) return;
        const { surface } = get();
        const nextLabel = surface === 'dark' ? 'Switch to light surface' : 'Switch to dark surface';
        btn.setAttribute('aria-label', nextLabel);
        btn.setAttribute('title', nextLabel);
        btn.innerHTML = svg(surface === 'dark' ? 'sun' : 'moon', 16) +
            `<span class="nav-surface-label">${surface === 'dark' ? 'Light' : 'Dark'}</span>`;
    }

    function bindSurfaceToggle(btnOrId) {
        const btn = typeof btnOrId === 'string' ? document.getElementById(btnOrId) : btnOrId;
        if (!btn) return;
        updateSurfaceToggleBtn(btn);
        btn.addEventListener('click', () => {
            toggleSurface();
        });
        global.addEventListener('rt-theme-change', () => updateSurfaceToggleBtn(btn));
    }

    // Apply immediately in <head> before paint (zero FOUC)
    const initial = readStored();
    applyToDom(initial);

    document.addEventListener('DOMContentLoaded', () => {
        hydrateIcons(document);
        const autoToggle = document.getElementById('surfaceToggleBtn');
        if (autoToggle) bindSurfaceToggle(autoToggle);
    });

    global.RTTheme = {
        DIRECTIONS,
        STORAGE_KEY,
        get,
        set,
        toggleSurface,
        svg,
        hydrateIcons,
        bindSurfaceToggle,
        updateSurfaceToggleBtn
    };
})(window);
