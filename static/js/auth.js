/**
 * Firebase Authentication & Data Sync Module
 *
 * Handles user authentication (Email/Password, Google Sign-In)
 * and syncs user data (API keys, context profiles) to Firestore.
 */

// ============== Firebase SDK Imports ==============
import { initializeApp } from 'https://www.gstatic.com/firebasejs/10.7.1/firebase-app.js';
import {
    getAuth,
    signInWithEmailAndPassword,
    createUserWithEmailAndPassword,
    signInWithPopup,
    GoogleAuthProvider,
    signOut as firebaseSignOut,
    onAuthStateChanged as firebaseOnAuthStateChanged,
    sendPasswordResetEmail
} from 'https://www.gstatic.com/firebasejs/10.7.1/firebase-auth.js';
import {
    getFirestore,
    doc,
    getDoc,
    setDoc,
    serverTimestamp
} from 'https://www.gstatic.com/firebasejs/10.7.1/firebase-firestore.js';

// ============== Firebase Configuration ==============
const firebaseConfig = {
    apiKey: "AIzaSyBCS_Hw7_yyjrnHAqQgapP7XK_Vde5QS8I",
    authDomain: "realtimetranslator-b89fe.firebaseapp.com",
    projectId: "realtimetranslator-b89fe",
    storageBucket: "realtimetranslator-b89fe.firebasestorage.app",
    messagingSenderId: "569615931004",
    appId: "1:569615931004:web:cb2db21ed265b765825bf9"
};

// ============== Initialize Firebase ==============
const app = initializeApp(firebaseConfig);
const auth = getAuth(app);
const db = getFirestore(app);
const googleProvider = new GoogleAuthProvider();

const LOCAL_SECRET_KEYS = [
    'rt_api_keys',
    'rt_context_profiles',
    'rt_active_profile',
    'rt_context',
    'rt_stt_keywords'
];

// ============== Context Profile Helpers ==============

/**
 * Parse a priority-ordered vocabulary list from an array or newline/comma-separated string.
 */
export function parseKeywordText(raw, maxItems = 400) {
    const items = Array.isArray(raw)
        ? raw.map((item) => (typeof item === 'string' || typeof item === 'number' ? String(item) : ''))
        : (typeof raw === 'string' ? raw.split(/[\r\n,;]+/) : []);

    const out = [];
    const seen = new Set();
    for (const item of items) {
        const cleaned = item
            .replace(/\s+/g, ' ')
            .trim()
            .replace(/:[-+]?\d+(?:\.\d+)?$/, '')
            .replace(/[,;]/g, '')
            .slice(0, 80)
            .trim();
        if (!cleaned) continue;
        const key = cleaned.toLowerCase();
        if (!seen.has(key)) {
            seen.add(key);
            out.push(cleaned);
            if (out.length >= maxItems) break;
        }
    }
    return out;
}

/**
 * Normalize either a legacy string profile or a structured { instructions/context, keywords } profile.
 */
export function normalizeContextProfile(entry) {
    if (typeof entry === 'string') {
        return { context: entry, keywords: [] };
    }
    if (entry && typeof entry === 'object') {
        const context = typeof entry.instructions === 'string'
            ? entry.instructions
            : (typeof entry.context === 'string'
                ? entry.context
                : (typeof entry.prompt === 'string' ? entry.prompt : ''));
        const keywords = parseKeywordText(entry.keywords ?? entry.stt_keywords ?? entry.terms ?? []);
        return { context, keywords };
    }
    return { context: '', keywords: [] };
}

/**
 * Persist profiles and active profile fields to localStorage cleanly.
 */
export function syncActiveContextToLocalStorage(profiles, activeName = '') {
    const safeProfiles = (profiles && typeof profiles === 'object') ? profiles : {};
    const safeActive = (typeof activeName === 'string' && Object.prototype.hasOwnProperty.call(safeProfiles, activeName))
        ? activeName
        : '';
    const norm = safeActive ? normalizeContextProfile(safeProfiles[safeActive]) : { context: '', keywords: [] };
    try {
        localStorage.setItem('rt_context_profiles', JSON.stringify(safeProfiles));
        localStorage.setItem('rt_active_profile', safeActive);
        localStorage.setItem('rt_context', norm.context);
        localStorage.setItem('rt_stt_keywords', JSON.stringify(norm.keywords));
        localStorage.removeItem('rt_soniox_context');
    } catch {
        // Ignore storage quota or private-mode errors
    }
    return norm;
}

/**
 * Read active profile name, domain/style instructions, and key vocabulary from localStorage.
 */
export function getActiveContextConfig() {
    const activeName = localStorage.getItem('rt_active_profile') || '';
    const context = localStorage.getItem('rt_context') || '';
    let keywords = [];
    try {
        const rawKw = localStorage.getItem('rt_stt_keywords');
        if (rawKw) keywords = parseKeywordText(JSON.parse(rawKw));
    } catch {}
    return { activeName, context, keywords };
}

// ============== Local Cache Helpers ==============

/**
 * Clear cached BYOK keys and context profiles from localStorage.
 * Called on explicit sign-out and manual "Clear Local Keys" actions.
 */
export function clearLocalUserData() {
    for (const k of LOCAL_SECRET_KEYS) {
        try {
            localStorage.removeItem(k);
        } catch {
            // Ignore storage errors (private browsing / disabled storage)
        }
    }
}

/**
 * Wait until Firebase finishes resolving the initial auth state.
 */
export async function waitForAuthReady() {
    if (typeof auth.authStateReady === 'function') {
        await auth.authStateReady();
        return auth.currentUser;
    }
    return new Promise((resolve) => {
        const unsub = firebaseOnAuthStateChanged(auth, (user) => {
            unsub();
            resolve(user);
        });
    });
}

// ============== Authentication Functions ==============

/**
 * Sign in with email and password
 */
export async function signInWithEmail(email, password) {
    try {
        const result = await signInWithEmailAndPassword(auth, email, password);
        await updateLastLogin(result.user);
        return { success: true, user: result.user };
    } catch (error) {
        console.error('Email sign-in error:', error.code || error.message);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Create account with email and password
 */
export async function signUpWithEmail(email, password) {
    try {
        const result = await createUserWithEmailAndPassword(auth, email, password);
        await initializeUserDocument(result.user);
        return { success: true, user: result.user };
    } catch (error) {
        console.error('Email sign-up error:', error.code || error.message);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Sign in with Google
 */
export async function signInWithGoogle() {
    try {
        const result = await signInWithPopup(auth, googleProvider);
        const userDoc = await getDoc(doc(db, 'users', result.user.uid));
        if (!userDoc.exists()) {
            await initializeUserDocument(result.user);
        } else {
            await updateLastLogin(result.user);
        }
        return { success: true, user: result.user };
    } catch (error) {
        console.error('Google sign-in error:', error.code || error.message);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Sign out current user and clear cached local BYOK keys/profiles
 */
export async function signOut() {
    try {
        await firebaseSignOut(auth);
        clearLocalUserData();
        return { success: true };
    } catch (error) {
        console.error('Sign-out error:', error.message);
        return { success: false, error: error.message };
    }
}

/**
 * Send password reset email
 */
export async function resetPassword(email) {
    try {
        await sendPasswordResetEmail(auth, email);
        return { success: true };
    } catch (error) {
        console.error('Password reset error:', error.code || error.message);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Listen for auth state changes
 */
export function onAuthStateChanged(callback) {
    return firebaseOnAuthStateChanged(auth, callback);
}

/**
 * Get current user
 */
export function getCurrentUser() {
    return auth.currentUser;
}

/**
 * Check if user is authenticated, redirect to login if not
 */
export function requireAuth(redirectUrl = '/login') {
    return new Promise((resolve) => {
        const unsubscribe = firebaseOnAuthStateChanged(auth, (user) => {
            unsubscribe();
            if (!user) {
                const target = `${window.location.pathname}${window.location.search}${window.location.hash}`;
                sessionStorage.setItem('authRedirect', target);
                window.location.replace(redirectUrl);
                resolve(null);
            } else {
                resolve(user);
            }
        });
    });
}

/**
 * Get validated relative redirect URL after login (if any)
 */
export function getAuthRedirect() {
    const redirect = sessionStorage.getItem('authRedirect');
    sessionStorage.removeItem('authRedirect');
    if (
        !redirect ||
        !redirect.startsWith('/') ||
        redirect.startsWith('//') ||
        redirect === '/login' ||
        redirect.startsWith('/login?') ||
        redirect.startsWith('/login#')
    ) {
        return '/';
    }
    return redirect;
}

/**
 * Peek at saved auth redirect without consuming it (for contextual login messaging)
 */
export function peekAuthRedirect() {
    const redirect = sessionStorage.getItem('authRedirect');
    if (!redirect || !redirect.startsWith('/') || redirect.startsWith('//')) {
        return null;
    }
    return redirect;
}

// ============== Firestore Data Functions ==============

/**
 * Safely initialize user document without overwriting existing keys/profiles
 */
async function initializeUserDocument(user) {
    const userRef = doc(db, 'users', user.uid);
    const snap = await getDoc(userRef);
    const baseData = {
        email: user.email,
        displayName: user.displayName || null,
        photoURL: user.photoURL || null,
        lastLogin: serverTimestamp()
    };
    if (!snap.exists()) {
        baseData.createdAt = serverTimestamp();
    }
    // Always merge so concurrent migrations never get clobbered with empty keys
    await setDoc(userRef, baseData, { merge: true });
}

/**
 * Update last login timestamp (creates minimal doc if missing)
 */
async function updateLastLogin(userOrUid) {
    const uid = typeof userOrUid === 'string' ? userOrUid : userOrUid.uid;
    const userRef = doc(db, 'users', uid);
    const payload = { lastLogin: serverTimestamp() };
    if (typeof userOrUid === 'object' && userOrUid) {
        payload.email = userOrUid.email || null;
        payload.displayName = userOrUid.displayName || null;
        payload.photoURL = userOrUid.photoURL || null;
    }
    await setDoc(userRef, payload, { merge: true });
}

/**
 * Get user data from Firestore
 */
export async function getUserData() {
    const user = auth.currentUser;
    if (!user) return null;

    try {
        const userDoc = await getDoc(doc(db, 'users', user.uid));
        if (userDoc.exists()) {
            return userDoc.data();
        }
        return null;
    } catch (error) {
        console.error('Error fetching user data:', error.message);
        return null;
    }
}

/**
 * Save API keys to Firestore
 */
export async function saveApiKeys(apiKeys) {
    const user = auth.currentUser;
    if (!user) return { success: false, error: 'Not authenticated' };

    try {
        const userRef = doc(db, 'users', user.uid);
        await setDoc(userRef, { apiKeys }, { merge: true });
        return { success: true };
    } catch (error) {
        console.error('Error saving API keys:', error.message);
        return { success: false, error: error.message };
    }
}

/**
 * Get API keys from Firestore
 */
export async function getApiKeys() {
    const userData = await getUserData();
    return userData?.apiKeys || null;
}

/**
 * Save context profiles to Firestore
 */
export async function saveContextProfiles(profiles, activeProfile = '') {
    const user = auth.currentUser;
    if (!user) return { success: false, error: 'Not authenticated' };

    try {
        const userRef = doc(db, 'users', user.uid);
        await setDoc(userRef, {
            contextProfiles: profiles,
            activeProfile: activeProfile
        }, { merge: true });
        return { success: true };
    } catch (error) {
        console.error('Error saving context profiles:', error.message);
        return { success: false, error: error.message };
    }
}

/**
 * Get context profiles from Firestore
 */
export async function getContextProfiles() {
    const userData = await getUserData();
    return {
        profiles: userData?.contextProfiles || {},
        activeProfile: userData?.activeProfile || ''
    };
}

/**
 * Save UI appearance preference (direction + surface) to Firestore
 */
export async function saveUiTheme(uiTheme) {
    const user = auth.currentUser;
    if (!user) return { success: false, error: 'Not authenticated' };

    try {
        const userRef = doc(db, 'users', user.uid);
        await setDoc(userRef, { uiTheme }, { merge: true });
        return { success: true };
    } catch (error) {
        console.error('Error saving UI theme:', error.message);
        return { success: false, error: error.message };
    }
}

/**
 * Get UI appearance preference from Firestore
 */
export async function getUiTheme() {
    const userData = await getUserData();
    return userData?.uiTheme || null;
}

/**
 * Sync local storage to Firestore independently for keys and context profiles
 */
export async function migrateLocalDataToCloud() {
    const user = auth.currentUser;
    if (!user) return;

    const userData = await getUserData();

    // 1. Migrate API keys only if cloud has none yet
    const hasCloudKeys = Boolean(
        userData?.apiKeys && Object.values(userData.apiKeys).some((v) => Boolean(v))
    );
    if (!hasCloudKeys) {
        const localKeysRaw = localStorage.getItem('rt_api_keys');
        if (localKeysRaw) {
            try {
                const keys = JSON.parse(localKeysRaw);
                const payload = {
                    deepgram: keys.deepgram || '',
                    openai: keys.openai || '',
                    elevenlabs: keys.elevenlabs || '',
                    inworld: keys.inworld || '',
                    soniox: keys.soniox || ''
                };
                if (Object.values(payload).some((v) => Boolean(v))) {
                    await saveApiKeys(payload);
                }
            } catch (e) {
                console.error('Error migrating API keys:', e.message);
            }
        }
    }

    // 2. Migrate context profiles independently if cloud has none yet
    const hasCloudProfiles = Boolean(
        userData?.contextProfiles && Object.keys(userData.contextProfiles).length > 0
    );
    if (!hasCloudProfiles) {
        const localProfilesRaw = localStorage.getItem('rt_context_profiles');
        const activeProfile = localStorage.getItem('rt_active_profile') || '';
        if (localProfilesRaw) {
            try {
                const profiles = JSON.parse(localProfilesRaw);
                if (profiles && Object.keys(profiles).length > 0) {
                    await saveContextProfiles(profiles, activeProfile);
                }
            } catch (e) {
                console.error('Error migrating context profiles:', e.message);
            }
        }
    }
}

// ============== Helper Functions ==============

function getErrorMessage(errorCode) {
    const errorMessages = {
        'auth/email-already-in-use': 'Email is already registered. Try signing in.',
        'auth/invalid-email': 'Invalid email address.',
        'auth/operation-not-allowed': 'Sign-in method not enabled.',
        'auth/weak-password': 'Password is too weak. Use at least 6 characters.',
        'auth/user-disabled': 'This account has been disabled.',
        'auth/user-not-found': 'No account found with this email.',
        'auth/wrong-password': 'Incorrect password.',
        'auth/invalid-credential': 'Invalid email or password.',
        'auth/too-many-requests': 'Too many attempts. Please try again later.',
        'auth/popup-closed-by-user': 'Sign-in popup was closed.',
        'auth/cancelled-popup-request': 'Sign-in was cancelled.',
        'auth/popup-blocked': 'Sign-in popup was blocked. Please allow popups.'
    };
    if (errorCode === 'auth/unauthorized-domain') {
        const host = window.location.hostname;
        return `This domain (${host}) is not authorized for sign-in. Use an authorized domain or add it in Firebase Auth settings.`;
    }
    return errorMessages[errorCode] || `An error occurred (${errorCode || 'unknown'}). Please try again.`;
}

/**
 * Safely render user info / login link using DOM nodes (no innerHTML XSS)
 */
export function createAuthUI(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return () => {};

    return onAuthStateChanged((user) => {
        container.textContent = '';
        if (user) {
            const wrapper = document.createElement('div');
            wrapper.className = 'user-info';

            if (user.photoURL && /^https:\/\//i.test(user.photoURL)) {
                const img = document.createElement('img');
                img.src = user.photoURL;
                img.alt = '';
                img.className = 'user-avatar';
                img.referrerPolicy = 'no-referrer';
                wrapper.appendChild(img);
            }

            const emailSpan = document.createElement('span');
            emailSpan.className = 'user-email';
            emailSpan.textContent = user.displayName || user.email || 'Signed in';
            wrapper.appendChild(emailSpan);

            const logoutBtn = document.createElement('button');
            logoutBtn.type = 'button';
            logoutBtn.className = 'logout-btn';
            logoutBtn.textContent = 'Sign out';
            logoutBtn.addEventListener('click', async () => {
                logoutBtn.disabled = true;
                await signOut();
                window.location.href = '/';
            });
            wrapper.appendChild(logoutBtn);

            container.appendChild(wrapper);
        } else {
            const loginLink = document.createElement('a');
            loginLink.href = '/login';
            loginLink.className = 'auth-btn';
            loginLink.textContent = 'Sign in';
            container.appendChild(loginLink);
        }
    });
}

export { auth, db };
