# Firebase Setup Guide

Follow these steps to set up Firebase for your Realtime Translator app.

## Step 1: Create a Firebase Project

1. Go to [Firebase Console](https://console.firebase.google.com)
2. Click **"Create a project"** (or "Add project")
3. Enter a project name (e.g., "realtime-translator")
4. Disable Google Analytics (not needed) → Click **Create Project**
5. Wait for the project to be created, then click **Continue**

## Step 2: Add a Web App

1. On the project overview page, click the **Web icon** (`</>`)
2. Enter an app nickname (e.g., "realtime-translator-web")
3. **Skip** "Firebase Hosting" → Click **Register app**
4. You'll see a config object. **Copy the values** and save them — you'll need them in Step 5:

```javascript
const firebaseConfig = {
  apiKey: "AIza...",
  authDomain: "your-project.firebaseapp.com",
  projectId: "your-project",
  storageBucket: "your-project.appspot.com",
  messagingSenderId: "123456789",
  appId: "1:123456789:web:abc123"
};
```

5. Click **Continue to console**

## Step 3: Enable Authentication

1. In the left sidebar, click **Build** → **Authentication**
2. Click **Get started**
3. Under "Sign-in providers", enable:

   **Email/Password:**
   - Click **Email/Password** → Toggle **Enable** → Click **Save**

   **Google:**
   - Click **Google** → Toggle **Enable**
   - Enter a **Support email** (your email)
   - Click **Save**

## Step 4: Enable Firestore Database

1. In the left sidebar, click **Build** → **Firestore Database**
2. Click **Create database**
3. Select **Start in test mode** (we'll add security rules later)
4. Choose a location closest to your users → Click **Enable**

## Step 5: Add Your Config to the App

1. Open `static/js/auth.js` in your project
2. Find the `firebaseConfig` object at the top
3. Replace the placeholder values with your actual config from Step 2

```javascript
const firebaseConfig = {
  apiKey: "YOUR_API_KEY",           // ← Replace
  authDomain: "YOUR_PROJECT.firebaseapp.com",
  projectId: "YOUR_PROJECT_ID",     // ← Replace
  storageBucket: "YOUR_PROJECT.appspot.com",
  messagingSenderId: "YOUR_SENDER_ID",
  appId: "YOUR_APP_ID"              // ← Replace
};
```

## Step 6: Set Firestore Security Rules

1. In Firebase Console, go to **Firestore Database** → **Rules** tab
2. Replace the default rules with:

```javascript
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    // Users can only read/write their own data
    match /users/{userId} {
      allow read, write: if request.auth != null && request.auth.uid == userId;
    }
  }
}
```

3. Click **Publish**

## Step 7: (Later) Add Your Production Domain

When you deploy to Render:

1. Go to **Authentication** → **Settings** tab
2. Scroll to **Authorized domains**
3. Click **Add domain**
4. Enter your Render URL (e.g., `realtime-translator.onrender.com`)
5. Click **Add**

---

## Done! 🎉

Your Firebase project is now configured. The app will work on:
- `localhost` (development)
- Your Render domain (once added)

If you have issues, check the browser console for error messages.
