import { defineConfig } from 'vite';

function legacyStreetsWebPrefixPlugin() {
  const rewriteMiddleware = (req, _res, next) => {
    if (req.url === '/streets/web' || req.url === '/streets/web/') {
      req.url = '/';
    } else if (req.url && req.url.startsWith('/streets/web/')) {
      req.url = req.url.slice('/streets/web'.length);
    }
    next();
  };
  return {
    name: 'legacy-streets-web-prefix',
    configureServer(server) {
      server.middlewares.use(rewriteMiddleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(rewriteMiddleware);
    },
  };
}

export default defineConfig({
  plugins: [legacyStreetsWebPrefixPlugin()],
  build: {
    target: 'esnext',
  },
  assetsInclude: ['**/*.glb', '**/*.lightvol'],
});
