import argparse
import json
from pathlib import Path
from guandan._engine import stress


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=100000)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, nargs="+", default=[4])
    args = p.parse_args()
    for w in args.workers:
        data = json.loads(stress(args.start, args.games, w))
        print(json.dumps(data), flush=True)
        if data["failures"]:
            Path("failed-seed.json").write_text(json.dumps(data["failures"][0]))
            raise RuntimeError("see failed-seed.json")


if __name__ == "__main__":
    main()
