# accounts/views.py
# This file is inside your `accounts` app folder. REPLACE the existing accounts/views.py with this.

import json
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.http import JsonResponse
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_http_methods
from django.contrib.auth import authenticate, login, logout

# ── Brute-force protection ────────────────────────────────────────────────────
# Keyed on client IP + username so one bad actor can't lock out a real user,
# and one username can't be hammered from a single IP indefinitely.
LOGIN_MAX_ATTEMPTS  = 5
LOGIN_LOCKOUT_SECONDS = 300  # 5 minutes


def _client_ip(request) -> str:
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR", "unknown")


def _attempts_key(request, username: str) -> str:
    return f"login_attempts:{_client_ip(request)}:{username.lower()}"


@ensure_csrf_cookie
@require_http_methods(["GET"])
def csrf_view(request):
    """
    Primes the csrftoken cookie AND returns the token in the body.

    The body copy matters when frontend and backend live on different domains
    (Vercel + Render): document.cookie can't read another domain's cookie, so
    the frontend keeps this value in memory and echoes it as X-CSRFToken.
    Django then validates the header against the cookie sent with the request.
    """
    from django.middleware.csrf import get_token
    return JsonResponse({"detail": "CSRF cookie set.", "csrfToken": get_token(request)})


@require_http_methods(["POST"])
def register_view(request):
    try:
        data = json.loads(request.body)
        username = data.get("username", "").strip()
        email = data.get("email", "").strip()
        password = data.get("password", "")

        if not username or not password:
            return JsonResponse({"error": "Username and password are required."}, status=400)

        if User.objects.filter(username=username).exists():
            return JsonResponse({"error": "Username already taken."}, status=400)

        if email and User.objects.filter(email=email).exists():
            return JsonResponse({"error": "Email already registered."}, status=400)

        try:
            validate_password(password, user=User(username=username, email=email))
        except ValidationError as e:
            return JsonResponse({"error": " ".join(e.messages)}, status=400)

        user = User.objects.create_user(username=username, email=email, password=password)
        return JsonResponse({"message": "Registration successful.", "username": user.username}, status=201)

    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON."}, status=400)


@require_http_methods(["POST"])
def login_view(request):
    try:
        data = json.loads(request.body)
        username = data.get("username", "").strip()
        password = data.get("password", "")

        if not username or not password:
            return JsonResponse({"error": "Username and password are required."}, status=400)

        key = _attempts_key(request, username)
        attempts = cache.get(key, 0)
        if attempts >= LOGIN_MAX_ATTEMPTS:
            return JsonResponse(
                {"error": "Too many failed login attempts. Try again in a few minutes."},
                status=429,
            )

        user = authenticate(request, username=username, password=password)
        if user is None:
            cache.set(key, attempts + 1, LOGIN_LOCKOUT_SECONDS)
            return JsonResponse({"error": "Invalid credentials."}, status=401)

        cache.delete(key)
        login(request, user)
        return JsonResponse({
            "message": "Login successful.",
            "username": user.username,
            "email": user.email,
        })

    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON."}, status=400)


@require_http_methods(["POST"])
def logout_view(request):
    logout(request)
    return JsonResponse({"message": "Logged out successfully."})


@require_http_methods(["GET"])
def check_session_view(request):
    if request.user.is_authenticated:
        return JsonResponse({
            "is_authenticated": True,
            "username": request.user.username,
            "email": request.user.email,
        })
    return JsonResponse({"is_authenticated": False, "username": None, "email": None})
