// WardGuard service worker: makes the app installable and lets it open with a weak ward signal.
// - The wake-word engine and model (~47 MB) are cached after the first download (cache-first).
// - The app shell (page, scripts, icons) is network-first with a cached fallback.
// - API calls (/api/...) are never cached: patient data always comes live from the server.
const SHELL = 'wardguard-shell-v2', VENDOR = 'wardguard-vendor-v1';
const SHELL_FILES = ['/', '/static/handsfree.js', '/manifest.webmanifest', '/static/icons/icon-192.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(SHELL).then(c => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(
    keys.filter(k => ![SHELL, VENDOR].includes(k)).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin || url.pathname.startsWith('/api/')) return;
  if (url.pathname.startsWith('/static/vendor/')) {
    e.respondWith(caches.open(VENDOR).then(async c => {
      const hit = await c.match(e.request);
      if (hit) return hit;
      const res = await fetch(e.request);
      if (res.ok) c.put(e.request, res.clone());
      return res;
    }));
    return;
  }
  if (url.pathname === '/' || url.pathname.startsWith('/static/') || url.pathname === '/manifest.webmanifest') {
    // cache: 'no-cache' revalidates with the server, so an updated app is never hidden by the HTTP cache
    e.respondWith(fetch(e.request, { cache: 'no-cache' }).then(res => {
      if (res.ok) { const copy = res.clone(); caches.open(SHELL).then(c => c.put(e.request, copy)); }
      return res;
    }).catch(() => caches.match(e.request)));
  }
});
