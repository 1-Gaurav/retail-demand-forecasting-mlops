import { existsSync } from 'node:fs';
import { loadEnvFile } from 'node:process';

const envFile = new URL('../.env.local', import.meta.url);
if (existsSync(envFile)) loadEnvFile(envFile);

export const launcherVersion = 16;
