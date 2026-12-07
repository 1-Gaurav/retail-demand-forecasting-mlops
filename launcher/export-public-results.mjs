import { writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';
import { createResults } from './results.mjs';

const results = await createResults(process.cwd()).latest();
if (!results || results.runId !== process.argv[2]) {
  throw new Error('Specify the verified run currently published by the local Control Center.');
}
const { airflowRun, summary, metrics, skus, rows } = results;
const samplesBySku = Object.fromEntries(skus.map(sku => [sku, []]));
for (const { sku_id, date, split, actual, forecast } of rows) {
  samplesBySku[sku_id].push({ date, split, actual, forecast });
}
const snapshot = {
  airflowRun,
  skus,
  summary: { trained_skus: summary.trained_skus, unique_ray_workers: summary.unique_ray_workers,
    pipeline_seconds: summary.pipeline_seconds },
  metrics: metrics.map(({ split, rows, mae, rmse, mape, wape }) => ({ split, rows, mae, rmse, mape, wape })),
  samplesBySku,
};
const bytes = gzipSync(JSON.stringify(snapshot));
const target = 'results/render-history.json.gz';
await writeFile(target, bytes);
console.log(`${target} (${bytes.length} bytes), SHA-256 ${createHash('sha256').update(bytes).digest('hex')}`);
