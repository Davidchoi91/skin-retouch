const CACHE='skin-studio-v11';
const CORE=['./','./index.html','./app.js','./ai-engine.js','./faces.js','./manifest.webmanifest','./icon-192.png','./icon-512.png'];
const CDN=['cdn.jsdelivr.net','storage.googleapis.com'];
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(CORE.map(u=>new Request(u,{cache:'reload'})))).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k!==CACHE&&k.startsWith('skin-studio-')).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
  if(e.request.method!=='GET')return;
  const u=new URL(e.request.url);
  if(u.origin===self.location.origin&&u.pathname.includes('/models/'))return; // AI models are cached by ai-engine.js
  if(u.origin===self.location.origin){
    // app files: network first so updates show up right away, cache when offline
    e.respondWith((async()=>{
      const c=await caches.open(CACHE);
      try{const r=await fetch(e.request,{cache:'no-cache'});if(r.ok)await c.put(e.request,r.clone());return r}
      catch(err){return (await c.match(e.request,{ignoreSearch:true}))||(e.request.mode==='navigate'?c.match('./index.html'):Promise.reject(err))}
    })());
    return;
  }
  if(!CDN.includes(u.hostname))return;
  // face model & library: versioned URLs, cache first
  e.respondWith(caches.open(CACHE).then(async c=>{const hit=await c.match(e.request);if(hit)return hit;const r=await fetch(e.request);if(r.ok||r.type==='opaque')await c.put(e.request,r.clone());return r}));
});
