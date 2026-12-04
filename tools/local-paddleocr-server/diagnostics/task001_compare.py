"""Compare traced/ordinary bounded outputs and inspect watched-frame evidence."""
import argparse
import json
from pathlib import Path


def matching(rows, at, tokens):
    for row in rows:
        if "first" in row and not row["first"] <= at <= row["last"]:
            continue
        if tokens and not any(t in row["text"] for t in tokens):
            continue
        yield (row["text"], row.get("id"), row.get("first"), row.get("last"),
               row.get("bbox"), row.get("sources"))


def inspect_events(events, at, tokens):
    for event in events:
        name = event["event"]
        if event.get("frame") == at:
            if name == "paddle_raw":
                print(name, event["callers"], event["input_shape"], [
                    (t, c, polygon) for polygon, (t, c) in zip(
                        event.get("polygons") or [], event.get("pre_drop_readings") or [])
                    if not tokens or any(s in t for s in tokens)
                ])
                continue
            if name == "frame_decision":
                print(name, "reuse=", event["can_reuse_previous_ocr"], "shot=", event["shot"],
                      list(matching(event["rows"], at, tokens)))
                continue
            if name == "assignment":
                print(name, event["shot"], [(m["track"], m["detection"]["text"])
                      for m in event["matches"] if not tokens or any(
                          t in m["detection"]["text"] for t in tokens)])
                continue
        elif "frame" in event:
            continue
        before = list(matching(event.get("before", []), at, tokens))
        after = list(matching(event.get("after", []), at, tokens))
        if before != after:
            print(name, "before=", before, "after=", after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary", type=Path)
    parser.add_argument("traced", type=Path)
    parser.add_argument("--frame", type=int)
    parser.add_argument("--contains", nargs="+", default=[])
    args = parser.parse_args()
    a = json.loads(args.ordinary.read_text(encoding="utf-8-sig"))
    b = json.loads((args.traced / "timeline.json").read_text(encoding="utf-8-sig"))
    equal = a == b
    print("Exact parsed timeline match:", equal)
    if args.frame is not None:
        with (args.traced / "trace.jsonl").open(encoding="utf-8") as f:
            inspect_events(map(json.loads, f), args.frame, args.contains)
    return 0 if equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
