.PHONY: setup check test audit data train eval report serve docker
setup:   ; uv sync --extra serve --extra judge
check:   ; uv run ruff check src tests scripts && uv run ruff format --check src tests scripts && uv run mypy
test:    ; uv run pytest -m "not slow" --cov
audit:   ; uv run bandit -q -r src -c pyproject.toml && uv export --frozen --no-hashes --no-emit-project --extra serve -o /tmp/req.txt && uv run pip-audit -r /tmp/req.txt --disable-pip --no-deps
data:    ; uv run northstar inspect-data
train:   ; uv run northstar calibrate && uv run northstar train
eval:    ; uv run northstar evaluate
serve:   ; uv run northstar serve
docker:  ; docker build -t northstar-rag:1.0.0 .
