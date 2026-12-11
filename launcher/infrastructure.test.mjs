import assert from 'node:assert/strict';
import { test } from 'node:test';
import { planRayWorkers } from './infrastructure.mjs';

test('Ray limits requested workers to the Docker CPU and memory budget', () => {
  const MiB = 1048576;
  assert.equal(planRayWorkers(4, 3834 * MiB).workers, 2);
  assert.equal(planRayWorkers(4, 4400 * MiB).workers, 2);
  assert.equal(planRayWorkers(5, 4419 * MiB).workers, 2);
  assert.equal(planRayWorkers(5, 4420 * MiB).workers, 3);
  assert.equal(planRayWorkers(8, 8000 * MiB, '1').workers, 1);
  assert.equal(planRayWorkers(8, 8000 * MiB, '0').workers, 0);
  assert.throws(() => planRayWorkers(5, 4600 * MiB, 'half'), /non-negative integer/);
});
