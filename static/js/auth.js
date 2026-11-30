/**
 * Firebase Authentication & Data Sync Module
 * 
 * Handles user authentication (Email/Password, Google Sign-In)
 * and syncs user data (API keys, preferences) to Firestore.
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
    updateDoc,
    serverTimestamp
} from 'https://www.gstatic.com/firebasejs/10.7.1/firebase-firestore.js';

// ============== Firebase Configuration ==============
// Your web app's Firebase configuration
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

// ============== Authentication Functions ==============

/**
 * Sign in with email and password
 */
export async function signInWithEmail(email, password) {
    try {
        const result = await signInWithEmailAndPassword(auth, email, password);
        await updateLastLogin(result.user.uid);
        return { success: true, user: result.user };
    } catch (error) {
        console.error('Email sign-in error:', error);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Create account with email and password
 */
export async function signUpWithEmail(email, password) {
    try {
        const result = await createUserWithEmailAndPassword(auth, email, password);
        // Initialize user document in Firestore
        await initializeUserDocument(result.user);
        return { success: true, user: result.user };
    } catch (error) {
        console.error('Email sign-up error:', error);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Sign in with Google
 */
export async function signInWithGoogle() {
    try {
        const result = await signInWithPopup(auth, googleProvider);
        // Check if user document exists, if not create it
        const userDoc = await getDoc(doc(db, 'users', result.user.uid));
        if (!userDoc.exists()) {
            await initializeUserDocument(result.user);
        } else {
            await updateLastLogin(result.user.uid);
        }
        return { success: true, user: result.user };
    } catch (error) {
        console.error('Google sign-in error:', error);
        return { success: false, error: getErrorMessage(error.code) };
    }
}

/**
 * Sign out current user
 */
export async function signOut() {
    try {
        await firebaseSignOut(auth);
        return { success: true };
    } catch (error) {
        console.error('Sign-out error:', error);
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
        console.error('Password reset error:', error);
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
 * Call this on protected pages
 */
export function requireAuth(redirectUrl = '/login') {
    return new Promise((resolve) => {
        const unsubscribe = firebaseOnAuthStateChanged(auth, (user) => {
            unsubscribe();
            if (!user) {
                // Save intended destination
                sessionStorage.setItem('authRedirect', window.location.pathname);
                window.location.href = redirectUrl;
                resolve(null);
            } else {
                resolve(user);
            }
        });
    });
}

/**
 * Get redirect URL after login (if any)
 */
export function getAuthRedirect() {
    const redirect = sessionStorage.getItem('authRedirect');
    sessionStorage.removeItem('authRedirect');
    // Never redirect back to login page
    if (!redirect || redirect === '/login' || redirect.includes('/login')) {
        return '/';
    }
    return redirect;
}

// ============== Firestore Data Functions ==============

/**
 * Initialize user document in Firestore
 */
async function initializeUserDocument(user) {
    const userRef = doc(db, 'users', user.uid);
    await setDoc(userRef, {
        email: user.email,
        displayName: user.displayName || null,
        photoURL: user.photoURL || null,
        apiKeys: {
            deepgram: '',
            openai: '',
            elevenlabs: '',
            fishAudio: ''
        },
        contextProfiles: {},
        activeProfile: '',
        createdAt: serverTimestamp(),
        lastLogin: serverTimestamp()
    });
}

/**
 * Update last login timestamp
 */
async function updateLastLogin(uid) {
    const userRef = doc(db, 'users', uid);
    await updateDoc(userRef, {
        lastLogin: serverTimestamp()
    });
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
        console.error('Error fetching user data:', error);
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
        // Use setDoc with merge to create document if it doesn't exist
        await setDoc(userRef, { apiKeys }, { merge: true });
        console.log('API keys saved to Firestore');
        return { success: true };
    } catch (error) {
        console.error('Error saving API keys:', error);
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
        // Use setDoc with merge to create document if it doesn't exist
        await setDoc(userRef, {
            contextProfiles: profiles,
            activeProfile: activeProfile
        }, { merge: true });
        console.log('Context profiles saved to Firestore');
        return { success: true };
    } catch (error) {
        console.error('Error saving context profiles:', error);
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
 * Sync local storage to Firestore (migration helper)
 * Call this once when user first logs in to migrate existing data
 */
export async function migrateLocalDataToCloud() {
    const user = auth.currentUser;
    if (!user) return;

    // Check if user already has data in Firestore
    const userData = await getUserData();
    if (userData && userData.apiKeys && Object.values(userData.apiKeys).some(k => k)) {
        // User already has cloud data, don't overwrite
        return;
    }

    // Migrate API keys from localStorage
    const localKeys = localStorage.getItem('rt_api_keys');
    if (localKeys) {
        try {
            const keys = JSON.parse(localKeys);
            await saveApiKeys({
                deepgram: keys.deepgram || '',
                openai: keys.openai || '',
                elevenlabs: keys.elevenlabs || '',
                fishAudio: keys.fish_audio || ''
            });
        } catch (e) {
            console.error('Error migrating API keys:', e);
        }
    }

    // Migrate context profiles from localStorage
    const localProfiles = localStorage.getItem('rt_context_profiles');
    const activeProfile = localStorage.getItem('rt_active_profile') || '';
    if (localProfiles) {
        try {
            const profiles = JSON.parse(localProfiles);
            await saveContextProfiles(profiles, activeProfile);
        } catch (e) {
            console.error('Error migrating context profiles:', e);
        }
    }
}

// ============== Helper Functions ==============

/**
 * Convert Firebase error codes to user-friendly messages
 */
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
        return 'This address is not allowed to sign in. Open the app at http://localhost:8000 (not 127.0.0.1 or 0.0.0.0).';
    }
    return errorMessages[errorCode] || `An error occurred (${errorCode || 'unknown'}). Please try again.`;
}

/**
 * Show the signed-in user's photo, name and a Logout button inside `container`.
 *
 * Built from DOM elements with textContent - never innerHTML - because the name and
 * photo URL come from the user's account and could contain HTML.
 */
export function renderUserInfo(container, user, onLogout) {
    const wrapper = document.createElement('div');
    wrapper.className = 'user-info';

    // Only show https photo URLs (blocks javascript:, data: and similar)
    if (user.photoURL && /^https:\/\//i.test(user.photoURL)) {
        const img = document.createElement('img');
        img.src = user.photoURL;
        img.alt = '';
        img.className = 'user-avatar';
        img.referrerPolicy = 'no-referrer';
        wrapper.appendChild(img);
    }

    const name = document.createElement('span');
    name.className = 'user-email';
    name.textContent = user.displayName || user.email || '';
    wrapper.appendChild(name);

    const button = document.createElement('button');
    button.id = 'logoutBtn';
    button.className = 'logout-btn';
    button.type = 'button';
    button.textContent = 'Logout';
    button.addEventListener('click', onLogout);
    wrapper.appendChild(button);

    container.replaceChildren(wrapper);
}

/**
 * Create auth UI elements (for use in page headers)
 */
export function createAuthUI(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    onAuthStateChanged((user) => {
        if (user) {
            // Logged in state
            renderUserInfo(container, user, async () => {
                await signOut();
                window.location.href = '/';
            });
        } else {
            // Logged out state
            container.innerHTML = `
                <a href="/login" class="login-btn">Login</a>
            `;
        }
    });
}

// Export auth and db for advanced usage
export { auth, db };
