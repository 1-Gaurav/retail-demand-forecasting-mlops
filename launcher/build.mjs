import { copyFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild-wasm';

const publicBuild = process.argv.includes('--public');
const output = new URL(publicBuild ? '../.launcher/public-ui/' : '../.launcher/ui/', import.meta.url);
await mkdir(output, { recursive: true });
await build({
  entryPoints: [fileURLToPath(new URL('./main.jsx', import.meta.url))],
  bundle: true,
  minify: true,
  format: 'esm',
  jsx: 'automatic',
  target: 'chrome110',
  define: { PUBLIC_DEPLOYMENT: String(publicBuild) },
  outfile: fileURLToPath(new URL('app.js', output)),
  logLevel: 'info',
});
await Promise.all([
  copyFile(new URL('./index.html', import.meta.url), new URL('index.html', output)),
  copyFile(new URL('./public/sigmoid-logo.png', import.meta.url), new URL('sigmoid-logo.png', output)),
]);
