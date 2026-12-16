# Deploying GesturEd

Architecture: **Vercel** serves the static React frontend; **Render** runs the
Django/Channels backend (HTTP + WebSockets on one daphne port) with managed
Redis and Postgres. The two talk cross-origin over HTTPS/WSS.

```
Browser ──HTTPS──▶ Vercel (static React app)
   │
   ├──HTTPS──▶ Render web service  /api/...   (Django REST)
   └──WSS────▶ Render web service  /ws/lab/   (Channels + mediapipe)
                     │
                     ├─▶ Render Key Value (Redis) — shared state, rate limits
                     └─▶ Render Postgres — user accounts
```

## 1. Push to GitHub

The repo must be on GitHub (or GitLab/Bitbucket) for both platforms.

```bash
git remote add origin git@github.com:<you>/gestured.git
git push -u origin main
```

## 2. Backend on Render

1. Render dashboard → **New → Blueprint** → pick the repo. Render reads
   `render.yaml` and creates the web service, Redis, and Postgres together.
2. Wait for the first deploy (the Docker build compiles mediapipe deps —
   expect ~10 minutes the first time).
3. Note the service URL, e.g. `https://gestured-backend.onrender.com`.
4. Sanity check: `curl https://<backend-host>/api/reactions/current/` → JSON.

`DJANGO_SECRET_KEY` is auto-generated, `DEBUG=False` — cookies switch to their
production settings (`Secure`, `SameSite=None`) automatically. Render also sets
`RENDER_EXTERNAL_HOSTNAME`, which settings.py adds to `ALLOWED_HOSTS`.

## 3. Frontend on Vercel

1. Vercel → **Add New Project** → import the repo → set **Root Directory**
   to `frontend`. Framework preset: Vite.
2. Add environment variables (see `frontend/.env.production.example`):
   - `VITE_API_URL` = `https://<backend-host>/api`
   - `VITE_WS_HOST` = `<backend-host>` (bare host, no scheme)
3. Deploy, note your URL, e.g. `https://gestur-ed.vercel.app`.

## 4. Point them at each other

On Render, set the backend's `FRONTEND_URL` env var to the exact Vercel URL
(scheme included, no trailing slash) and let it redeploy. That URL feeds both
`CORS_ALLOWED_ORIGINS` and `CSRF_TRUSTED_ORIGINS`.

## 5. Verify

- Register + login on the deployed site (password rules: 8+ chars, not
  common, not all-numeric; 5 failed logins = 5-minute lockout).
- Enter the lab, allow camera, status pill should read **Live Stream**.
- Pick `HCl` + Blue Litmus, tilt your hand — paper turns red.

## Smoothness knobs

Frame rate is bounded by `server CPU + network round trip`, in that order:

| Lever | Effect |
|---|---|
| Render plan (`render.yaml` → `plan`) | Biggest one. `standard` (1 CPU) ≈ smooth demo; `starter` ≈ acceptable; `free` ≈ slideshow + sleeps when idle. |
| Region (`render.yaml` → `region`) | Put it near your demo audience; every frame pays the round trip. |
| JPEG quality (`Lab.jsx`, `toBlob(..., 0.6)`) | Lower = smaller frames = faster upload on weak networks. |
| Frame size (`Lab.jsx`, `FRAME_W/H`) | 480×360 roughly halves mediapipe time vs 640×480 if you need more headroom. |

The frontend already paces itself off the real round trip, so an overloaded
server shows as lower fps, never as growing lag.

## Notes / gotchas

- **Free Postgres on Render expires after 30 days** — upgrade or expect the
  DB to be deleted (accounts only; the demo itself works without them until
  you log out).
- The lab is intentionally **single-user at a time** (session lock in
  `stream_state`); a second visitor gets rejected until the first leaves.
- Local dev is unchanged: `backend/.env` has `DEBUG=True`, Vite proxies
  `/api` and `/ws`, no cross-origin anything.
