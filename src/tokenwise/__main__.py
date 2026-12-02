"""CLI: `python -m tokenwise serve [--host H] [--port P] [--profile full]`."""

from __future__ import annotations

import argparse
import asyncio


async def _serve(profile: str | None, host: str | None, port: int | None) -> None:
    import uvicorn

    from tokenwise.api.app import create_app
    from tokenwise.container import build_container, close_container
    from tokenwise.core.config import load_settings
    from tokenwise.observability.logging import configure_logging

    settings = load_settings(profile)
    configure_logging(json=settings.observability.log_json)
    container = await build_container(settings)
    models = sorted(
        {t.model for t in settings.router.tiers} | {m for c in settings.failover.chains.values() for m in c}
    )

    async def _shutdown() -> None:
        await close_container(container)

    app = create_app(
        settings,
        container.pipeline,
        metrics=container.metrics,
        request_log=container.request_log,
        quota=container.quota,
        models_for_stats=models,
        on_shutdown=_shutdown,
    )
    config = uvicorn.Config(
        app,
        host=host or settings.api.host,
        port=port or settings.api.port,
        workers=1,
        log_config=None,
        loop="asyncio",
    )
    await uvicorn.Server(config).serve()


def main() -> None:
    p = argparse.ArgumentParser(prog="tokenwise")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the API + web UI")
    s.add_argument("--profile", default=None)
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    args = p.parse_args()
    if args.cmd == "serve":
        asyncio.run(_serve(args.profile, args.host, args.port))


if __name__ == "__main__":
    main()
