/**
 * Zero-dependency Client-Side QR Code SVG Generator (ISO/IEC 18004, Byte Mode, Versions 1-10, ECC Level M)
 * Exposed on window.QRLite.renderSvg(text, size)
 */
(function (global) {
    'use strict';

    // GF(256) log/exp tables (primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11D)
    const EXP = new Uint8Array(512);
    const LOG = new Uint8Array(256);
    (function initGF() {
        let x = 1;
        for (let i = 0; i < 255; i++) {
            EXP[i] = x;
            LOG[x] = i;
            x <<= 1;
            if (x & 0x100) x ^= 0x11D;
        }
        for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
    })();

    function gfMul(a, b) {
        return a === 0 || b === 0 ? 0 : EXP[LOG[a] + LOG[b]];
    }

    function rsGenerator(degree) {
        let poly = [1];
        for (let i = 0; i < degree; i++) {
            const next = new Array(poly.length + 1).fill(0);
            const factor = EXP[i];
            for (let j = 0; j < poly.length; j++) {
                next[j] ^= poly[j];
                next[j + 1] ^= gfMul(poly[j], factor);
            }
            poly = next;
        }
        return poly;
    }

    function rsRemainder(data, ecLen) {
        const gen = rsGenerator(ecLen);
        const rem = new Uint8Array(ecLen);
        for (let i = 0; i < data.length; i++) {
            const factor = data[i] ^ rem[0];
            rem.copyWithin(0, 1);
            rem[ecLen - 1] = 0;
            if (factor !== 0) {
                for (let j = 0; j < ecLen; j++) {
                    rem[j] ^= gfMul(gen[j + 1], factor);
                }
            }
        }
        return rem;
    }

    // Version 1..10 Error Correction Level M parameters:
    // [totalDataCodewords, ecPerBlock, g1Blocks, g1Data, g2Blocks, g2Data, alignCoords]
    const VERSIONS_M = [
        null,
        [16,  10, 1, 16, 0, 0,  []],
        [28,  16, 1, 28, 0, 0,  [6, 18]],
        [44,  26, 1, 44, 0, 0,  [6, 22]],
        [64,  18, 2, 32, 0, 0,  [6, 26]],
        [86,  24, 2, 43, 0, 0,  [6, 30]],
        [108, 16, 4, 27, 0, 0,  [6, 34]],
        [124, 18, 4, 31, 0, 0,  [6, 22, 38]],
        [154, 22, 2, 38, 2, 39, [6, 24, 42]],
        [182, 22, 3, 36, 2, 37, [6, 26, 46]],
        [216, 26, 4, 43, 1, 44, [6, 28, 50]]
    ];

    function utf8Bytes(str) {
        if (typeof TextEncoder !== 'undefined') {
            return Array.from(new TextEncoder().encode(str));
        }
        const out = [];
        for (let i = 0; i < str.length; i++) {
            const c = str.charCodeAt(i);
            if (c < 0x80) out.push(c);
            else if (c < 0x800) out.push(0xC0 | (c >> 6), 0x80 | (c & 0x3F));
            else out.push(0xE0 | (c >> 12), 0x80 | ((c >> 6) & 0x3F), 0x80 | (c & 0x3F));
        }
        return out;
    }

    function encodeData(bytes) {
        let version = -1;
        for (let v = 1; v <= 10; v++) {
            const countBits = v <= 9 ? 8 : 16;
            const capBits = VERSIONS_M[v][0] * 8;
            if (4 + countBits + bytes.length * 8 <= capBits) {
                version = v;
                break;
            }
        }
        if (version === -1) {
            throw new Error('URL too long for QR Version 1-10');
        }

        const [totalData, ecPerBlock, g1B, g1D, g2B, g2D] = VERSIONS_M[version];
        const bits = [];
        const pushBits = (val, len) => {
            for (let i = len - 1; i >= 0; i--) bits.push((val >>> i) & 1);
        };

        // Mode 0100 (Byte), length, payload
        pushBits(0b0100, 4);
        pushBits(bytes.length, version <= 9 ? 8 : 16);
        for (const b of bytes) pushBits(b, 8);

        // Terminator & byte alignment
        const capBits = totalData * 8;
        pushBits(0, Math.min(4, capBits - bits.length));
        while (bits.length % 8 !== 0) bits.push(0);

        const dataCW = [];
        for (let i = 0; i < bits.length; i += 8) {
            let v = 0;
            for (let j = 0; j < 8; j++) v = (v << 1) | bits[i + j];
            dataCW.push(v);
        }
        const padBytes = [0xEC, 0x11];
        let p = 0;
        while (dataCW.length < totalData) {
            dataCW.push(padBytes[p++ & 1]);
        }

        // Split into blocks & compute Reed-Solomon EC codewords
        const blocks = [];
        const ecBlocks = [];
        let offset = 0;
        for (let i = 0; i < g1B; i++) {
            const blk = dataCW.slice(offset, offset + g1D);
            offset += g1D;
            blocks.push(blk);
            ecBlocks.push(rsRemainder(blk, ecPerBlock));
        }
        for (let i = 0; i < g2B; i++) {
            const blk = dataCW.slice(offset, offset + g2D);
            offset += g2D;
            blocks.push(blk);
            ecBlocks.push(rsRemainder(blk, ecPerBlock));
        }

        // Interleave data & EC codewords
        const maxData = Math.max(g1D, g2D);
        const interleaved = [];
        for (let i = 0; i < maxData; i++) {
            for (const blk of blocks) {
                if (i < blk.length) interleaved.push(blk[i]);
            }
        }
        for (let i = 0; i < ecPerBlock; i++) {
            for (const ec of ecBlocks) {
                interleaved.push(ec[i]);
            }
        }

        return { version, codewords: interleaved };
    }

    function buildMatrix(version, codewords) {
        const size = version * 4 + 17;
        const modules = Array.from({ length: size }, () => new Uint8Array(size));
        const isFunc = Array.from({ length: size }, () => new Uint8Array(size));

        const setFunc = (r, c, dark) => {
            if (r < 0 || r >= size || c < 0 || c >= size) return;
            modules[r][c] = dark ? 1 : 0;
            isFunc[r][c] = 1;
        };

        // Finder patterns + separators
        const drawFinder = (tr, tc) => {
            for (let dr = -1; dr <= 7; dr++) {
                for (let dc = -1; dc <= 7; dc++) {
                    const r = tr + dr;
                    const c = tc + dc;
                    if (r < 0 || r >= size || c < 0 || c >= size) continue;
                    const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
                    const dark = inOuter && (
                        dr === 0 || dr === 6 || dc === 0 || dc === 6 ||
                        (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4)
                    );
                    setFunc(r, c, dark);
                }
            }
        };
        drawFinder(0, 0);
        drawFinder(0, size - 7);
        drawFinder(size - 7, 0);

        // Timing patterns
        for (let i = 8; i < size - 8; i++) {
            setFunc(6, i, i % 2 === 0);
            setFunc(i, 6, i % 2 === 0);
        }

        // Alignment patterns
        const coords = VERSIONS_M[version][6];
        for (const r of coords) {
            for (const c of coords) {
                if (isFunc[r][c]) continue;
                for (let dr = -2; dr <= 2; dr++) {
                    for (let dc = -2; dc <= 2; dc++) {
                        const dark = Math.max(Math.abs(dr), Math.abs(dc)) !== 1;
                        setFunc(r + dr, c + dc, dark);
                    }
                }
            }
        }

        // Reserve format info & dark module
        for (let i = 0; i <= 8; i++) {
            if (i !== 6) {
                setFunc(8, i, false);
                setFunc(i, 8, false);
            }
        }
        for (let i = size - 8; i < size; i++) {
            setFunc(8, i, false);
            setFunc(i, 8, false);
        }
        setFunc(size - 8, 8, true);

        // Version info (versions >= 7)
        if (version >= 7) {
            let rem = version;
            for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >>> 11) * 0x1F25);
            const vBits = (version << 12) | rem;
            for (let i = 0; i < 18; i++) {
                const dark = ((vBits >>> i) & 1) !== 0;
                const a = size - 11 + (i % 3);
                const b = Math.floor(i / 3);
                setFunc(a, b, dark);
                setFunc(b, a, dark);
            }
        }

        // Place data bits in upward/downward 2-column zig-zag
        let bitIdx = 0;
        const totalBits = codewords.length * 8;
        let upward = true;
        for (let right = size - 1; right >= 1; right -= 2) {
            if (right === 6) right = 5;
            for (let vert = 0; vert < size; vert++) {
                const r = upward ? size - 1 - vert : vert;
                for (let j = 0; j < 2; j++) {
                    const c = right - j;
                    if (!isFunc[r][c]) {
                        let dark = 0;
                        if (bitIdx < totalBits) {
                            dark = (codewords[bitIdx >>> 3] >>> (7 - (bitIdx & 7))) & 1;
                        }
                        modules[r][c] = dark;
                        bitIdx++;
                    }
                }
            }
            upward = !upward;
        }

        // Evaluate all 8 masks & pick lowest penalty
        const maskFn = [
            (r, c) => (r + c) % 2 === 0,
            (r) => r % 2 === 0,
            (_, c) => c % 3 === 0,
            (r, c) => (r + c) % 3 === 0,
            (r, c) => (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0,
            (r, c) => ((r * c) % 2 + (r * c) % 3) === 0,
            (r, c) => (((r * c) % 2 + (r * c) % 3) % 2) === 0,
            (r, c) => (((r + c) % 2 + (r * c) % 3) % 2) === 0
        ];

        let bestMask = 0;
        let bestScore = Infinity;
        let bestModules = null;

        for (let m = 0; m < 8; m++) {
            const candidate = modules.map((row) => new Uint8Array(row));
            for (let r = 0; r < size; r++) {
                for (let c = 0; c < size; c++) {
                    if (!isFunc[r][c] && maskFn[m](r, c)) {
                        candidate[r][c] ^= 1;
                    }
                }
            }
            applyFormatInfo(candidate, size, m);
            const score = penaltyScore(candidate, size);
            if (score < bestScore) {
                bestScore = score;
                bestMask = m;
                bestModules = candidate;
            }
        }

        void bestMask;
        return bestModules;
    }

    function applyFormatInfo(mat, size, mask) {
        // EC Level M = 00 -> 5-bit data = (0 << 3) | mask
        const data = mask & 7;
        let rem = data;
        for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >>> 9) * 0x537);
        const bits = ((data << 10) | rem) ^ 0x5412;

        // Top-left horizontal & vertical
        for (let i = 0; i <= 5; i++) mat[i][8] = (bits >>> i) & 1;
        mat[7][8] = (bits >>> 6) & 1;
        mat[8][8] = (bits >>> 7) & 1;
        mat[8][7] = (bits >>> 8) & 1;
        for (let i = 9; i < 15; i++) mat[8][14 - i] = (bits >>> i) & 1;

        // Right horizontal (bits 0..7) & bottom vertical (bits 14..8 top-to-bottom)
        for (let i = 0; i < 8; i++) mat[8][size - 1 - i] = (bits >>> i) & 1;
        for (let i = 0; i < 7; i++) mat[size - 7 + i][8] = (bits >>> (14 - i)) & 1;
        mat[size - 8][8] = 1;
    }

    function penaltyScore(mat, size) {
        let penalty = 0;
        // Rule 1: runs of >= 5
        for (let r = 0; r < size; r++) {
            let run = 1;
            for (let c = 1; c < size; c++) {
                if (mat[r][c] === mat[r][c - 1]) {
                    run++;
                    if (run === 5) penalty += 3;
                    else if (run > 5) penalty += 1;
                } else run = 1;
            }
        }
        for (let c = 0; c < size; c++) {
            let run = 1;
            for (let r = 1; r < size; r++) {
                if (mat[r][c] === mat[r - 1][c]) {
                    run++;
                    if (run === 5) penalty += 3;
                    else if (run > 5) penalty += 1;
                } else run = 1;
            }
        }
        // Rule 2: 2x2 blocks
        for (let r = 0; r < size - 1; r++) {
            for (let c = 0; c < size - 1; c++) {
                const v = mat[r][c];
                if (v === mat[r][c + 1] && v === mat[r + 1][c] && v === mat[r + 1][c + 1]) {
                    penalty += 3;
                }
            }
        }
        // Rule 4: dark ratio balance
        let dark = 0;
        for (let r = 0; r < size; r++) {
            for (let c = 0; c < size; c++) dark += mat[r][c];
        }
        const pct = (dark * 100) / (size * size);
        penalty += Math.floor(Math.abs(pct - 50) / 5) * 10;
        return penalty;
    }

    function renderSvg(text, sizePx = 220) {
        const bytes = utf8Bytes(String(text || ''));
        const { version, codewords } = encodeData(bytes);
        const mat = buildMatrix(version, codewords);
        const n = mat.length;
        const quiet = 4;
        const dim = n + quiet * 2;

        const paths = [];
        for (let r = 0; r < n; r++) {
            for (let c = 0; c < n; c++) {
                if (mat[r][c]) {
                    paths.push(`M${c + quiet},${r + quiet}h1v1h-1z`);
                }
            }
        }

        const svgNS = 'http://www.w3.org/2000/svg';
        const svg = document.createElementNS(svgNS, 'svg');
        svg.setAttribute('viewBox', `0 0 ${dim} ${dim}`);
        svg.setAttribute('width', String(sizePx));
        svg.setAttribute('height', String(sizePx));
        svg.setAttribute('role', 'img');
        svg.setAttribute('aria-label', `QR code for ${text}`);
        svg.setAttribute('shape-rendering', 'crispEdges');

        const bg = document.createElementNS(svgNS, 'rect');
        bg.setAttribute('width', String(dim));
        bg.setAttribute('height', String(dim));
        bg.setAttribute('rx', '2');
        bg.setAttribute('fill', '#ffffff');
        svg.appendChild(bg);

        const fg = document.createElementNS(svgNS, 'path');
        fg.setAttribute('d', paths.join(''));
        fg.setAttribute('fill', '#0a0a12');
        svg.appendChild(fg);

        return svg;
    }

    global.QRLite = { renderSvg };
})(window);
