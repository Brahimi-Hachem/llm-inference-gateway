param([Parameter(Position=0)][ValidateSet("setup","lint","test","run")][string]$Task = "test")
switch ($Task) {
  "setup" { py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -r requirements-dev.txt }
  "lint"  { .\.venv\Scripts\ruff check . }
  "test"  { .\.venv\Scripts\ruff check .; .\.venv\Scripts\python -m pytest -q }
  "run"   {
    if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env from .env.example" }
    .\.venv\Scripts\python -m uvicorn app.main:app --port 8000
  }
}
