"""CLI for offline language routing and contrast audits."""

import argparse
import json
import sys

from .core import ConfigError, Router, load_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Local NLP intent routing with abstention")
    parser.add_argument("--config", default="nuancegate.json", help="JSON training examples and rules")
    sub = parser.add_subparsers(dest="command", required=True)
    route = sub.add_parser("route", help="Classify one request or lines from standard input")
    route.add_argument("text", nargs="?", help="request text; omit to read one request per line from stdin")
    sub.add_parser("audit", help="Leave-one-out and contrast-pair audit")
    args = parser.parse_args(argv)
    try:
        engine = Router(load_config(args.config))
        if args.command == "audit":
            report = engine.audit()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["passed"] else 1
        if args.text is not None:
            print(json.dumps(engine.route(args.text), ensure_ascii=False))
            return 0
        for line in sys.stdin:
            if line.strip():
                print(json.dumps(engine.route(line.strip()), ensure_ascii=False))
        return 0
    except (ConfigError, ValueError) as exc:
        print(f"NuanceGate error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
