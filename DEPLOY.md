# Deploying the Scout docs backend to Render

1. Push this folder to a GitHub/GitLab repo (the folder contents must be at the repo root).
2. Render dashboard -> New -> Blueprint -> pick the repo. Render reads render.yaml.
3. Fill in the prompted values: GEMINI_API_KEY and CORS_ORIGINS (your Liferay site origins,
   comma-separated, no trailing slash).
4. Deploy. The first start downloads the embedding model and builds the indexes, so it can
   take several minutes. Later restarts reuse the disk and are fast.
5. Open https://<your-service>.onrender.com/api/v1/health : each portal should show documents > 0.
6. Copy PORTAL_KEY_PUBLIC / CLIENT / ADMIN from Render -> Environment into the matching
   frontend/.env.<portal> files (VITE_PORTAL_KEY) and set VITE_API_BASE to the Render URL.

After you change docs: push the new .mdx files and redeploy (AUTO_SYNC re-indexes on start),
or call POST /api/v1/sync with header X-Sync-Key.

Not included on purpose: frontend/ (built and deployed through Liferay), tests/, .env, data/, logs/.
