.PHONY: up gpu down test dev-api dev-model logs clean

## Docker (deployable)
up:            ## start api+model (CPU)
	docker compose up --build

gpu:           ## start api+model on datalab GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

down:
	docker compose down

logs:
	docker compose logs -f

## Local dev (no Docker)
dev-api:       ## run the api service on :8000
	cd backend && uvicorn app.main:app --reload --port 8000

dev-model:     ## run the model service on :9000 (needs torch installed)
	cd model && uvicorn app.main:app --reload --port 9000

## Quality
test:
	cd backend && pytest -q

clean:
	rm -rf data/annotate.db data/images/* && echo "cleared local data"
