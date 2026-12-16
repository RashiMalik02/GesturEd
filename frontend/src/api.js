import axios from 'axios';

const api = axios.create({
    baseURL: import.meta.env.VITE_API_URL || '/api',
    withCredentials: true,
    headers: {
        'ngrok-skip-browser-warning': 'true' // skip ngrok's interstitial page when tunnelling a local demo
    }
});

// In-memory copy of the CSRF token, populated by primeCsrf() on app start.
// Needed for cross-domain deployments (Vercel frontend + Render backend)
// where document.cookie cannot read the backend's csrftoken cookie.
let csrfToken = null;

export async function primeCsrf() {
    try {
        const { data } = await api.get('/accounts/csrf/');
        if (data?.csrfToken) csrfToken = data.csrfToken;
    } catch { /* backend not up yet — interceptor falls back to cookie */ }
}

function getCookie(name) {
    const match = document.cookie.match(new RegExp(`(?:^|; )${name}=([^;]*)`));
    return match ? decodeURIComponent(match[1]) : null;
}

// Echo the CSRF token back as a header on state-changing requests, per
// Django's double-submit scheme. Prefer the in-memory token (works cross-
// domain); fall back to the cookie (same-origin local dev).
api.interceptors.request.use((config) => {
    const method = (config.method || 'get').toLowerCase();
    if (!['get', 'head', 'options'].includes(method)) {
        const token = csrfToken || getCookie('csrftoken');
        if (token) config.headers['X-CSRFToken'] = token;
    }
    return config;
});

export default api;
