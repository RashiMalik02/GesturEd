# GesturEd

> **Learning you can touch.** A virtual chemistry lab you control with your bare hand through a webcam. No mouse, no keyboard.

Students pick a chemical and a litmus paper, then **tilt their real hand** to tilt a virtual test tube and pour. If the pair reacts (an acid on blue litmus, or a base on red litmus), the paper changes colour, and the app explains why in terms of H⁺ and OH⁻ ions.

Under the hood, the browser streams webcam frames over a **WebSocket**. A **Django Channels** backend runs **MediaPipe** hand tracking and an **OpenCV** physics and rendering step on every frame, then sends the composited frame back in real time.

```text
 Browser (React 19 + Vite)                           Backend (Django 4.2 + Channels, served by Daphne / ASGI)
 ┌───────────────────────────┐                       ┌──────────────────────────────────────────────────────┐
 │ getUserMedia webcam       │  JPEG frame (binary)  │ LabConsumer (AsyncWebsocketConsumer)                  │
 │   └► 640×480 canvas ──────┼──────── WSS ─────────►│   decode ─► mirror ─► MediaPipe Hands (21 landmarks) │
 │                           │                       │   wrist→fingertip angle ─► EMA smoothing             │
 │ round-trip-paced pump     │  composited JPEG      │   TestTube physics (tilt, pour, liquid level)        │
 │   (≤30 fps, no backlog) ◄─┼───────────────────────┤   LitmusPaper colour + wet spots ─► encode JPEG      │
 │                           │                       │   is_reactive_pair(litmus, chemical) ──┐             │
 │ JSON control messages ────┼──────── WSS ─────────►│   set_chemical / set_reaction          │             │
 │ reaction reveal panel   ◄─┼── reaction_complete ──┤◄───────────────────────────────────────┘             │
 │                           │                       │                                                      │
 │ REST (axios, CSRF header) ┼──────── HTTPS ───────►│ DRF views: auth, chemicals, start/stop, status       │
 └───────────────────────────┘                       └────────────┬───────────────────────┬─────────────────┘
                                                                  ▼                       ▼
                                                        Redis (shared lab state,   Postgres / SQLite
                                                        login rate limits)         (user accounts)
```

## Tech stack

| Layer | Tech |
|---|---|
| Frontend | React 19, Vite, React Router, Axios |
| Realtime | WebSockets with Django Channels 4, Daphne (ASGI), Redis channel layer |
| Computer vision | MediaPipe Hands, OpenCV, NumPy |
| Backend | Django 4.2, Django REST Framework, session auth with CSRF protection |
| State / data | Redis (django-redis), Postgres in production (dj-database-url), SQLite locally |
| Deployment | Multi-stage Docker image (Node builds the React app → Python image serves it with the API), Render Blueprint (`render.yaml`: web service, Redis, Postgres) |

## What's in it

**The lab**
- **13 chemicals**: 5 acids (HCl, H₂SO₄, HNO₃, citric, acetic), 5 bases (NaOH, KOH, NH₃, Ca(OH)₂, baking soda) and 3 neutral solutions. Each can be tested with red or blue litmus.
- **Hand-angle detection.** The tilt is the angle from the wrist (landmark 0) to the middle fingertip (landmark 12). It's smoothed with an exponential moving average (α = 0.2) so webcam jitter doesn't make the tube shake.
- **Pour physics.** The tube eases toward the target angle, starts pouring past 25°, and drains its liquid level while pouring.
- **Explanations before and after.** A hint panel tells students whether the pair will react before they pour, and a reveal panel explains the result afterwards, including why the wrong litmus shows no change.

**Engineering**
- **Round-trip-paced frame pump.** The client sends a new frame only after the previous processed frame comes back, capped at about 30 fps. An earlier version sent frames on a fixed timer, and whenever MediaPipe was slower than that timer, frames queued up and latency kept growing. With pacing, a slow server just lowers the frame rate and the lag never builds up.
- **Two layers of state sync.** Lab controls (`set_chemical`, `set_reaction`) travel as JSON on the same WebSocket as the video, so the consumer updates them instantly. A Redis-backed state store keeps the REST `/status/` endpoint consistent across worker processes. REST polling stays as a fallback in case a WebSocket event is lost.
- **One student at a time, without getting stuck.** A session-owner lock means a second visitor gets a `409 Conflict` from REST or WebSocket close code `4403`, instead of two people fighting over the same simulation. The lock is released as soon as the owner's WebSocket closes, and it expires after 15 seconds without a heartbeat, so a closed tab or sleeping laptop never locks everyone else out.
- **Clear failure states.** The lab tells the user exactly what's wrong: waiting for camera permission, camera blocked, no camera found, camera busy in another app, lab in use, or connection lost.
- **One origin in production.** Django serves the built React app (WhiteNoise, with an `index.html` fallback for client-side routes) next to the API and WebSocket. That removes CORS and cross-site cookies, which browsers like Safari block, and which had broken the session-based lab lock. A split frontend/backend deployment still works: the CSRF token is also returned in the response body so a frontend on another domain can echo it in the `X-CSRFToken` header.
- **Brute-force protection.** After 5 failed logins for the same IP and username, that pair is locked out for 5 minutes (counters live in Redis). Passwords go through Django's validators.

## Debugging notes

Most of the work on this project went into tracking down why things that worked locally broke in the real pipeline:

1. **"The chemical is always neutral."** The chemical was chosen through a REST call but read by the WebSocket consumer. In a multi-worker deployment those run in **separate processes**, so the consumer never saw a module-level dict changed by the HTTP worker. **Fix:** a dict-like `_StateProxy` backed by Redis (`reactions/stream_state.py`), plus sending control messages directly over the WebSocket so the hot path has no cross-process read at all.
2. **"Reactions never fire over the network, but work in the desktop demo."** The pour hit-test checked whether the liquid's landing point fell inside the paper's bounding box. After JPEG encoding, transmission and decoding, the computed coordinates landed just outside that box on every frame, so the reaction never fired. The standalone `main_demo.py` never used that check. **Fix:** fire on `is_pouring && is_reactive_pair` to match the demo. The landing point is now used only to draw wet spots on the paper.
3. **Latency that kept growing**: solved by the round-trip-paced pump described above.
4. **"The demo says the lab is in use, but nobody is using it."** The release-on-exit request used a relative URL, so in production it went to the frontend host instead of the API, and the heartbeat timeout was defined but never checked. One closed tab held the lock until its 1-hour cache TTL ran out. **Fix:** release the lock when the owner's WebSocket disconnects, expire it after 15 seconds of silence, and send the release request to the API's base URL. Covered by tests in [`backend/reactions/tests.py`](backend/reactions/tests.py).
5. **Where the server's time actually goes.** Profiling showed MediaPipe is about 85% of each frame's server time, and its cost barely changes with frame size, so shrinking frames wouldn't help. Switching to MediaPipe's lite landmark model (`model_complexity=0`) made it about 18% faster even with no hand in view. With a CPU limit applied, the production image went from about 39 fps at 2 cores to about 2–3 fps at 0.1 core. That's what decides the hosting plan (see [`DEPLOYMENT.md`](DEPLOYMENT.md)).

## API

| Kind | Path | What it does |
|---|---|---|
| GET | `/api/accounts/csrf/` | Set the CSRF cookie and return the token |
| POST | `/api/accounts/register/`, `/login/`, `/logout/` | Session auth |
| GET | `/api/accounts/check-session/` | Who am I |
| GET | `/api/reactions/chemicals/` | Chemical catalogue (id, label, type, formula) |
| POST | `/api/reactions/start/`, `/stop/` | Claim or release the lab for this session |
| POST | `/api/reactions/set-chemical/` | REST fallback for chemical selection |
| GET | `/api/reactions/current/`, `/status/` | Active reaction; polling fallback for completion |
| WS | `/ws/lab/` | Binary JPEG frames ⇄ composited frames, plus JSON control and `reaction_complete` events |

## Project structure

```text
backend/
├── config/              settings (env-driven), ASGI routing for HTTP + WebSocket
├── accounts/            register / login / logout, CSRF, rate limiting
├── reactions/
│   ├── consumers.py     LabConsumer: the per-frame pipeline
│   ├── stream_state.py  Redis-backed shared state + chemical catalogue
│   └── views.py         REST endpoints and the lab lock
└── opencv_modules/
    ├── hand_tracker.py  MediaPipe wrapper + angle smoothing
    ├── test_tube.py     tube physics + rendering
    ├── litmus_paper.py  paper colour transitions + wet spots
    ├── reaction_engine.py  reactive pairs, colours, pour geometry
    └── main_demo.py     standalone desktop demo (plain OpenCV window)
frontend/src/
├── components/Auth.jsx, Dashboard.jsx, Lab.jsx
└── api.js               axios client with CSRF interceptor
```

## Run it locally

**Backend** (Python 3.11):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # set DJANGO_SECRET_KEY; DEBUG=True for local
python manage.py migrate
daphne -b 0.0.0.0 -p 8000 config.asgi:application
```

Without `REDIS_URL`, the backend falls back to in-memory cache and channel layers, so you don't need Redis locally.

Run the tests with `python manage.py test reactions`.

**Frontend**:

```bash
cd frontend
npm install
npm run dev                     # Vite proxies /api and /ws to :8000
```

Open the app, register, pick **Blue Litmus** and **HCl**, allow camera access, and tilt your hand to pour.

**No browser?** `python backend/opencv_modules/main_demo.py` runs the same simulation in a native OpenCV window.

## Deploying

One multi-stage Docker image holds everything. Node builds the React app, and the Python image serves it alongside the API, with Daphne handling HTTP and WebSockets on one port. Migrations run on container start. `render.yaml` is a Render Blueprint that creates the web service, Redis and Postgres together.

```bash
docker build --platform linux/amd64 -t gestured .
docker run --rm -p 8091:8000 -e DJANGO_SECRET_KEY=local-only -e DEBUG=False \
  -e RENDER_EXTERNAL_URL=http://localhost:8091 gestured      # → http://localhost:8091
```

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for the step-by-step guide and measured frame rates for each plan.

## Roadmap

- More experiments beyond litmus: titration, flame tests, simple physics labs.
