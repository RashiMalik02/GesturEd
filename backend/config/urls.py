from django.conf import settings
from django.contrib import admin
from django.http import FileResponse, Http404
from django.urls import path, include, re_path


def spa_index(request):
    """
    Serve the built React app for any non-API path (/, /dashboard, /lab ...)
    so client-side routes survive a page refresh. Static assets themselves
    are served by WhiteNoise before the request ever reaches here.
    """
    index = settings.FRONTEND_DIST / "index.html"
    if not index.exists():
        raise Http404("Frontend build not found. Run `npm run build` or use the Vite dev server.")
    return FileResponse(open(index, "rb"), content_type="text/html")


urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/accounts/', include('accounts.urls')),
    path('api/reactions/', include('reactions.urls')),
    re_path(r'^(?!api/|admin/|static/|ws/).*$', spa_index),
]
