"""Command-line interface.

    python -m imgret.cli serve            # launch the web UI
    python -m imgret.cli index            # scan folders & index new images
    python -m imgret.cli retrain          # rebuild vocabulary + re-encode all
    python -m imgret.cli status           # print index stats
    python -m imgret.cli query --image path.jpg --method vlad --top-k 10
    python -m imgret.cli query --text "a dog on the beach" --top-k 10
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import Config
from .index import IndexManager
from .search import Searcher


def _progress(info: dict) -> None:
    msg = info.get("message", "")
    cur, tot = info.get("current"), info.get("total")
    if cur and tot:
        print(f"\r[{info.get('stage','')}] {msg}", end="", flush=True)
    else:
        print(f"[{info.get('stage','')}] {msg}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="imgret", description="Local image retrieval (BoW / VLAD / captions)")
    p.add_argument("--config", default=None, help="path to config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="print index status")
    sub.add_parser("index", help="scan & incrementally index new images")
    sub.add_parser("retrain", help="rebuild vocabulary and re-encode all images")

    sp = sub.add_parser("serve", help="run the web UI")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)

    q = sub.add_parser("query", help="run a one-off query")
    q.add_argument("--image", help="query image path")
    q.add_argument("--text", help="query text (CLIP)")
    q.add_argument("--method", default="clip",
                   choices=["bow", "vlad", "clip", "text", "fusion"])
    q.add_argument("--top-k", type=int, default=12)
    q.add_argument("--alpha", type=float, default=0.5,
                   help="fusion: text weight (0=image .. 1=text)")

    args = p.parse_args(argv)
    cfg = Config.load(args.config)

    if args.cmd == "serve":
        import uvicorn
        from .app import create_app
        print(f"→ http://{args.host}:{args.port}")
        uvicorn.run(create_app(args.config), host=args.host, port=args.port)
        return 0

    mgr = IndexManager(cfg)

    if args.cmd == "status":
        print(json.dumps(mgr.status(), indent=2))
        return 0

    if args.cmd == "index":
        res = mgr.build(progress=_progress)
        print("\n" + json.dumps(res, indent=2))
        return 0

    if args.cmd == "retrain":
        res = mgr.retrain(progress=_progress)
        print("\n" + json.dumps(res, indent=2))
        return 0

    if args.cmd == "query":
        searcher = Searcher(mgr)
        method = args.method
        if method == "text":
            if not args.text:
                print("error: --text required for text query", file=sys.stderr)
                return 2
            results = searcher.query_clip_text(args.text, args.top_k)
        elif method == "fusion":
            if not (args.text and args.image):
                print("error: fusion needs both --text and --image", file=sys.stderr)
                return 2
            results = searcher.query_fusion(args.text, args.image, args.top_k, alpha=args.alpha)
        elif method == "clip":
            if not args.image:
                print("error: --image required for clip query", file=sys.stderr)
                return 2
            results = searcher.query_clip_image(args.image, args.top_k)
        else:  # bow / vlad
            if not args.image:
                print("error: --image required for bow/vlad query", file=sys.stderr)
                return 2
            results = searcher.query_image(args.image, method, args.top_k)
        for r in results:
            print(f"{r['score']:>8}  {r['path']}"
                  + (f"   — {r['caption']}" if r.get('caption') else ""))
        if not results:
            print("(no results)")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
