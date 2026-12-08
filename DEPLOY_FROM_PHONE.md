# Deploy Zero-Cost Telugu Reel Worker from Phone (Google Cloud Shell)

Run this one-liner in [Google Cloud Shell](https://shell.cloud.google.com):

```bash
git clone https://github.com/Subb7/telugu-reel-worker.git && cd telugu-reel-worker && pip install modal && modal setup && modal deploy modal_reel_worker.py
```

Paste the printed `https://...modal.run` URL into your n8n `AI Content Factory — pipeline` -> **`Zero-Cost Stack Config`** node (`renderWorkerUrl`).
