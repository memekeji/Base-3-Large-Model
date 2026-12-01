import argparse
from pathlib import Path

import uvicorn

from trivita.api import create_app
from trivita.model.checkpoint import load_model


def main():
    parser = argparse.ArgumentParser(description="Trivita video generation API")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    model, encoder = load_model(args.checkpoint, args.device, fp16=not args.fp32)
    uvicorn.run(create_app(model, encoder), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
