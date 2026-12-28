cd "$(dirname "$0")/../.."
uv run python -m scripts.huggingface.deploy_backend
npm ci --prefix demo/frontend
npm run build --prefix demo/frontend
uv run python -m scripts.huggingface.deploy_frontend
uv run python -m scripts.huggingface.deploy_model_card
