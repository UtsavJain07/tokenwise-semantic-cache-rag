.PHONY: up down ps ingest serve test test-unit test-integration lint fmt smoke bench

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps

ingest:
	uv run python -m tokenwise.ingest

serve:
	uv run python -m tokenwise serve

test:
	uv run pytest -q

test-unit:
	uv run pytest -q -m "not integration and not live"

test-integration:
	uv run pytest -q -m integration

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff format . && uv run ruff check --fix .

smoke:
	uv run python scripts/smoke_test.py

bench:
	uv run python -m eval.run_benchmark --all
