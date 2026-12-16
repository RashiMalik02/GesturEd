# GesturEd: one container serves the React app, the REST API and the
# WebSocket lab. Same origin for everything, so no CORS, no cross-site
# cookies, and one URL to share.

# ── Stage 1: build the React frontend ─────────────────────────────────────────
FROM node:22-alpine AS frontend

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
# No VITE_API_URL / VITE_WS_HOST: the app defaults to same-origin /api and /ws.
RUN npm run build


# ── Stage 2: Django + Channels + MediaPipe ────────────────────────────────────
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

COPY backend/ ./
COPY --from=frontend /frontend/dist ./frontend_dist

# collectstatic needs a key to import settings; this one never reaches runtime.
RUN DJANGO_SECRET_KEY=build-time-only python manage.py collectstatic --noinput

EXPOSE 8000

# Migrate on start, then Daphne serves HTTP + WebSockets on one port.
# Render injects $PORT; default to 8000 for local `docker run`.
CMD ["sh", "-c", "python manage.py migrate --noinput && daphne -b 0.0.0.0 -p ${PORT:-8000} --proxy-headers config.asgi:application"]
