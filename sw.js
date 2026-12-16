// Offline copy of the project page and demos: after one visit online, index.html, map.html and generator.html open
// with no network. Registered by each page after load. Network first: online, every request goes to the server as
// before and its answer is kept in Cache Storage (SHELL); only when the network fails is the kept copy given.
// The browser tests block it (service_workers='block': Playwright's page.route does not see a request a worker
// answers, so the network faults they inject would not reach the page); tests/sw_offline.py is the one that runs it.
// Handled: GETs for this site's files and for the look shared with the lab's pages (OUTSIDE: fonts, project.css,
// project.js and what it fetches). Left alone, as if there were no worker: HEAD and Range requests, Hugging Face,
// the weights and decoders (lab.js, cachedChunks keeps those itself in 'r3gan2-weights') and videos.
// To switch it off: open any page with ?nosw (unregisters it and deletes SHELL in that browser), or, for everyone,
// publish an sw.js that says only
//   self.addEventListener('install', () => self.skipWaiting());
//   self.addEventListener('activate', (e) => e.waitUntil(caches.delete('r3gan2-shell-v1').then(() => self.registration.unregister())));
// (browsers fetch sw.js again, past their HTTP cache, at least once a day).
const SHELL = 'r3gan2-shell-v1';
const OUTSIDE = ['use.typekit.net', 'p.typekit.net', 'visual.cs.brown.edu'];
const SKIP = /(weights|embed|vae_dec\w*)\.bin$|\.(mp4|webm|mov)$/;
// Fetched when the worker is installed, so a page not yet visited opens offline too. A file missing here is still kept
// once a page asks for it. ponytail: a list by hand; images (10 MB) and the noise directions are kept only once shown.
const FILES = [
  './',
  'index.html',
  'map.html',
  'generator.html',
  'project.css',
  ...'caps config fastgan flux2dec globe globenames globeview globework gpucard input lab labels minimap noiseglobe page path sched showcase tiles timing worklist'
    .split(' ')
    .map((f) => `src/${f}.js`),
  ...'class-square classes preview stageheads imagenet_s_classlayout imagenet_m_classlayout imagenet_l_classlayout imagenet_s_noiseaxes imagenet_m_noiseaxes imagenet_l_noiseaxes'
    .split(' ')
    .map((f) => `data/${f}.json`),
  'https://use.typekit.net/diw5pgv.css',
  'https://visual.cs.brown.edu/projects/shared/project.css',
  'https://visual.cs.brown.edu/projects/shared/project.js',
];

// The name a request's copy is kept under, or null for a request that is not ours. This site's files are kept without
// their query (?v=..., a page's settings), so each has one copy, the latest.
function keyOf(url, req) {
  if (req && (req.method !== 'GET' || req.headers.has('range'))) return null;
  const u = new URL(url, location.href),
    own = u.origin === location.origin;
  if (
    !/^https?:$/.test(u.protocol) ||
    (!own && !OUTSIDE.includes(u.hostname)) ||
    SKIP.test(u.pathname)
  )
    return null;
  return own ? u.origin + u.pathname : u.href;
}
const keep = (r) => r.ok || r.type === 'opaque'; // opaque: a no-cors stylesheet or script from OUTSIDE
// Fetch and keep each of urls that is ours; one that fails is skipped. With CORS where the server allows it (fonts are
// asked for that way), else without.
const add = async (urls) => {
  const cache = await caches.open(SHELL);
  await Promise.allSettled(
    urls.map(async (url) => {
      const k = keyOf(url);
      if (!k) return;
      const r = await fetch(k, { cache: 'no-cache' }).catch(() =>
        fetch(k, { cache: 'no-cache', mode: 'no-cors' }),
      );
      if (keep(r)) await cache.put(k, r);
    }),
  );
};

self.addEventListener('install', (e) => e.waitUntil(add(FILES).then(() => self.skipWaiting())));
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
// A page's first visit: what it loaded before this worker took over (its resource timings)
self.addEventListener('message', (e) => Array.isArray(e.data) && e.waitUntil(add(e.data)));
self.addEventListener('fetch', (e) => {
  const k = keyOf(e.request.url, e.request);
  if (!k) return;
  e.respondWith(
    fetch(e.request).then(
      (r) => {
        if (keep(r)) {
          const copy = r.clone();
          e.waitUntil(
            caches
              .open(SHELL)
              .then((c) => c.put(k, copy))
              .catch(() => {}),
          );
        }
        return r;
      },
      async (err) => (await (await caches.open(SHELL)).match(k)) || Promise.reject(err),
    ),
  );
});
