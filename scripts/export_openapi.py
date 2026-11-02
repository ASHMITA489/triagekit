"""Write the FastAPI OpenAPI schema to frontend/openapi.json (input for `npm run gen-types`)."""

from __future__ import annotations

import json

from app.main import create_app
from app.paths import ROOT


def main() -> int:
    schema = create_app(frontend_dist=None).openapi()
    out = ROOT / "frontend" / "openapi.json"
    out.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(schema['paths'])} paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
