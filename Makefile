# ============================================================================
# URRIS v3.5 — Makefile
# Quick commands for development, training, and deployment
# ============================================================================

.PHONY: setup run-api run-dashboard train train-kaggle test lint format docker-up docker-down clean

# ── Environment Setup ──────────────────────────────────────────────────────
setup:
	@echo "🔧 Installing dependencies with Poetry..."
	poetry install
	@echo "📋 Setting up pre-commit hooks..."
	poetry run pre-commit install
	@echo "✅ Setup complete!"

# ── API Server ─────────────────────────────────────────────────────────────
run-api:
	@echo "🚀 Starting FastAPI server..."
	poetry run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# ── Dashboard ──────────────────────────────────────────────────────────────
run-dashboard:
	@echo "📊 Starting Streamlit dashboard..."
	poetry run streamlit run dashboard/app.py --server.port 8501

# ── Model Training ─────────────────────────────────────────────────────────
train:
	@echo "🧠 Starting model training pipeline (synthetic data)..."
	poetry run python -m src.models.run_training

train-kaggle:
	@echo "🧠 Starting model training pipeline (Kaggle data)..."
	poetry run python -m src.models.run_training --data-source kaggle

# ── Testing ────────────────────────────────────────────────────────────────
test:
	@echo "🧪 Running test suite..."
	poetry run pytest tests/ -v --tb=short

# ── Code Quality ───────────────────────────────────────────────────────────
lint:
	@echo "🔍 Running linters..."
	poetry run ruff check src/ tests/
	poetry run black --check src/ tests/

format:
	@echo "✨ Formatting code..."
	poetry run black src/ tests/
	poetry run isort src/ tests/

# ── Docker ─────────────────────────────────────────────────────────────────
docker-up:
	@echo "🐳 Starting Docker services..."
	docker compose up -d

docker-down:
	@echo "🛑 Stopping Docker services..."
	docker compose down

# ── Cleanup ────────────────────────────────────────────────────────────────
clean:
	@echo "🧹 Cleaning build artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "✅ Clean complete!"
