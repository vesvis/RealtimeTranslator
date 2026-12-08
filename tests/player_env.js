'use strict';
// A fake browser audio stack for running the real AdaptiveAudioPlayer (static/js/audio-utils.js) in a
// Node vm on a fake clock. Used by tests/listener_reconnect_harness.js (createPage({ realPlayer: true })).
//
// A "clip" is a tiny JSON payload, {"id": ..., "dur": seconds}, sent as a Blob or as base64 (as the
// server's frames carry audio):
// - Blobs keep their bytes, so an audio element knows the clip it plays and how long it lasts;
// - the AudioContext "decodes" a clip to a buffer of that duration, too short for the player's silence
//   trimming, so the player keeps the clip as it is with durationSec = dur ({"undecodable": true}
//   makes decoding fail, as with an unsupported codec);
// - an audio element plays a clip for dur / playbackRate on the clock (its currentTime moving with it),
//   then fires `ended`.
// Every play is recorded: { id, at, rate, endedAt }.

const BaseBlob = Blob;

// The page's code runs in the vm's realm: its ArrayBuffers fail `instanceof ArrayBuffer` here.
const isArrayBuffer = (value) => Object.prototype.toString.call(value) === '[object ArrayBuffer]';

function bytesOf(parts) {
    const chunks = [];
    for (const part of parts || []) {
        if (typeof part === 'string') chunks.push(Buffer.from(part, 'utf8'));
        else if (isArrayBuffer(part)) chunks.push(Buffer.from(new Uint8Array(part)));
        else if (ArrayBuffer.isView(part)) chunks.push(Buffer.from(part.buffer, part.byteOffset, part.byteLength));
        else if (part && part._clipBytes) chunks.push(part._clipBytes);
    }
    return Buffer.concat(chunks);
}

function parseClip(bytes) {
    try {
        const info = JSON.parse(Buffer.from(bytes).toString('utf8'));
        return info && typeof info === 'object' ? info : null;
    } catch {
        return null;
    }
}

class ClipBlob extends BaseBlob {
    constructor(parts = [], options = undefined) {
        super(parts, options);
        this._clipBytes = bytesOf(parts);
    }
}

function clipJson(info) {
    return JSON.stringify(info);
}

// Installs the fake audio stack into a vm sandbox (before audio-utils.js runs in it). clock has
// now(), setTimeout(fn, ms) and clear(id).
function installAudio(sandbox, clock) {
    const urls = new Map();
    let nextUrl = 1;
    const plays = [];

    class FakeAudioElement {
        constructor() {
            this.listeners = {};
            this.attributes = {};
            this.src = '';
            this.preload = '';
            this.playbackRate = 1;
            this.muted = false;
            this.volume = 1;
            this._currentTime = 0;
            this._playedFrom = null; // { at, rate } while playing: currentTime moves with the clock
            this.duration = NaN;
            this.paused = true;
            this.style = {};
            this.parentNode = null;
            this._endTimer = null;
            this._play = null;
        }
        get currentTime() {
            if (!this._playedFrom) return this._currentTime;
            const sec = this._currentTime + ((clock.now() - this._playedFrom.at) / 1000) * this._playedFrom.rate;
            return Math.min(Number.isFinite(this.duration) ? this.duration : sec, sec);
        }
        set currentTime(value) {
            this._currentTime = Number(value) || 0;
            if (this._playedFrom) this._playedFrom.at = clock.now();
        }
        addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
        setAttribute(name, value) { this.attributes[name] = String(value); }
        removeAttribute(name) { if (name === 'src') this.src = ''; delete this.attributes[name]; }
        load() { this._stop(); }
        pause() { this._stop(); }
        _stop() {
            if (this._endTimer !== null) clock.clear(this._endTimer);
            this._endTimer = null;
            this._currentTime = this.currentTime;
            this._playedFrom = null;
            this.paused = true;
        }
        play() {
            this._stop();
            if (String(this.src).startsWith('data:')) return Promise.resolve(); // the unlock's silent WAV
            const blob = urls.get(this.src);
            const info = blob ? parseClip(blob._clipBytes) : null;
            if (!info || !(Number(info.dur) > 0)) return Promise.reject(new Error(`no playable clip at ${this.src}`));
            const rate = this.playbackRate || 1;
            const record = { id: info.id, at: clock.now(), rate, endedAt: null };
            plays.push(record);
            this.paused = false;
            this.duration = Number(info.dur);
            this._currentTime = 0; // every play here starts a new clip
            this._playedFrom = { at: clock.now(), rate };
            this._endTimer = clock.setTimeout(() => {
                this._endTimer = null;
                this._currentTime = this.duration;
                this._playedFrom = null;
                this.paused = true;
                record.endedAt = clock.now();
                (this.listeners.ended || []).forEach((fn) => fn({}));
            }, (Number(info.dur) * 1000) / rate);
            return Promise.resolve();
        }
    }

    class FakeAudioContext {
        constructor() { this.state = 'running'; }
        resume() { this.state = 'running'; return Promise.resolve(); }
        close() { this.state = 'closed'; return Promise.resolve(); }
        decodeAudioData(arrayBuffer) {
            const info = parseClip(Buffer.from(new Uint8Array(arrayBuffer)));
            if (!info || info.undecodable || !(Number(info.dur) > 0)) {
                return Promise.reject(new Error('EncodingError: not a clip'));
            }
            const samples = new Float32Array(3); // fewer than 6 frames: the player keeps the clip untrimmed
            return Promise.resolve({
                duration: Number(info.dur), sampleRate: 100, numberOfChannels: 1, length: samples.length,
                getChannelData: () => samples,
            });
        }
    }

    sandbox.Blob = ClipBlob;
    sandbox.AudioContext = FakeAudioContext;
    sandbox.atob = (s) => Buffer.from(String(s), 'base64').toString('binary');
    sandbox.performance = { now: () => clock.now() };
    sandbox.URL = {
        createObjectURL(blob) {
            const url = `blob:clip/${nextUrl++}`;
            urls.set(url, blob);
            return url;
        },
        revokeObjectURL() {},
    };
    return {
        plays,
        createAudioElement: () => new FakeAudioElement(),
        clipBlob: (info) => new ClipBlob([clipJson(info)], { type: 'audio/mpeg' }),
        clipBase64: (info) => Buffer.from(clipJson(info), 'utf8').toString('base64'),
    };
}

module.exports = { installAudio, ClipBlob };
