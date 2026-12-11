import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 30000,
  expect: {
    timeout: 5000
  },
  fullyParallel: true,
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 1 : undefined,
  reporter: 'html',
  use: {
    actionTimeout: 0,
    trace: 'on-first-retry',
    baseURL: 'http://127.0.0.1:5174',
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  webServer: [
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 5174 --strictPort',
      url: 'http://127.0.0.1:5174',
      reuseExistingServer: false,
      env: { VITE_API_BASE_URL: 'http://127.0.0.1:8010' },
    },
    {
      command: 'venv/bin/python tests/pilot_server.py',
      url: 'http://127.0.0.1:8010/health/live',
      reuseExistingServer: false,
      cwd: '..',
      timeout: 120000,
      env: {
        AUTH_BEARER_TOKENS: 'invited_traveler:fake-pilot-invite-token-not-real',
        ALLOWED_ORIGINS: 'http://127.0.0.1:5174',
        TESTING: '1',
        AUTH_DISABLE: '0',
        PLANNER_PREWARM: '0',
        LLM_MODE: 'ollama_only',
        USE_CLOUD_LLM: '0',
      },
    },
  ]
});
