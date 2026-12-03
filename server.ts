import path from 'node:path';
import express from 'express';

import {createLabServerApp} from './src/services/labServerApp.ts';

async function main(): Promise<void> {
  const port = Number(process.env.PORT || 3000);
  const {app, shutdown} = await createLabServerApp();
  const isProd = process.env.NODE_ENV === 'production';

  if (isProd) {
    const distDir = path.resolve('dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const server = app.listen(port, '0.0.0.0', () => {
    console.log(
      `[VIVI-LAB-SERVER] Listening on http://0.0.0.0:${port} (mode=${isProd ? 'production' : 'vite-dev'})`,
    );
  });

  const onStop = async () => {
    await shutdown();
    server.close(() => process.exit(0));
  };
  process.on('SIGINT', () => void onStop());
  process.on('SIGTERM', () => void onStop());
}

void main();
