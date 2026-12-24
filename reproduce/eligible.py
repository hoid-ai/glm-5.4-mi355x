"""Print eligible session IDs from the original traces.jsonl (Python 3)."""
import hashlib
import json
import sys

EXPECTED = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def lengths(session):
    for entry in session["requests"]:
        if entry["type"] == "subagent":
            requests = entry["requests"]
        elif entry["type"] in ("n", "s"):
            requests = [entry]
        else:
            raise ValueError("Unknown request type")
        for turn in requests:
            yield turn["in"] + max(1, turn["out"])


def select(path):
    digest = hashlib.sha256()
    peaks = {}
    with open(path, "rb") as traces:
        for line in traces:
            digest.update(line)
            session = json.loads(line)
            peaks[session["id"]] = max(lengths(session), default=0)
    if digest.hexdigest() != EXPECTED or len(peaks) != 393:
        raise ValueError("Expected the exact 393-session snapshot in README.md")
    return sorted(key for key, peak in peaks.items() if peak <= 128000)


if __name__ == "__main__":
    for session_id in select(sys.argv[1]):
        print(session_id)
