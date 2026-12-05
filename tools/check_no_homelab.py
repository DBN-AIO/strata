#!/usr/bin/env python3
"""Fail when a change ADDS a private address or a site-specific name to this PUBLIC repository.

  python3 tools/check_no_homelab.py --base origin/main          # added lines (and commit metadata) of BASE...HEAD
  python3 tools/check_no_homelab.py --stdin < some.diff          # a unified diff on stdin (the test uses this)

Only ADDED lines are checked, so text that already exists upstream does not trip it.  What is refused:
  * private / link-local IPv4 addresses (documentation addresses 192.0.2.x, 198.51.100.x, 203.0.113.x are fine),
  * real GPU UUIDs (the all-zero placeholder is fine),
  * home directories of a named user (/home/<user> is fine),
  * site-specific words: the list is stored as SHA-256 prefixes (SITE_HASHES) so this file does not itself name them;
    a word is a lower-case run of [a-z0-9]; each single word and each pair of neighbouring words is hashed.
A line that truly needs a match carries `homelab-ok` in the same line.  Real machine settings belong in an untracked
local file (tools/win_server/local.json, tools/dsv41/fleet.json: copy the .example files).
"""
import argparse
import hashlib
import re
import subprocess
import sys

PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3})\b")
GPU_UUID = re.compile(r"\bGPU-(?!0{8}-0{4}-0{4}-0{4}-0{12})[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
HOME_DIR = re.compile(r"(?:/home|/Users)/(?!<user>|\$|USER\b|user\b|runner\b)[A-Za-z0-9_.-]+")
WORD = re.compile(r"[a-z0-9]+")
SITE_HASHES = frozenset("""
0ecd5e1b72572ba12a7f 151148e8f62b34a22008 2a5de4aad8e3220af660 2dbf0ef01cdc216cb82e 340a1b9ddb84da55a3fa
422332977c41eb77f40c 4bf1e30201e36b40c544 722825a5235883edff5d 72293174bc22e722a783 739ec77b846ad913811c
7a4e79b4c3c40e092a84 8517b64a7dfada982abd 95eea46b8f4a03b563e6 aad5804a6814916f1b82 baa720351a3abc5bf152
c00ae0a63348054ecc83 cf4930bbfc534e08660f d08cf78dab961695e6ef e1ff7d9997726782d0c2 e4d8e2c97976e3e0ddea
eb8bff7a00ba4c11dd9b f005ed64dbdc065568f2
""".split())
SKIP_FILES = ("tools/check_no_homelab.py", "tools/test_check_no_homelab.py")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def site_words(line):
    """Every word or word pair of `line` whose hash is in SITE_HASHES."""
    words = WORD.findall(line.lower())
    hits = [w for w in words if digest(w) in SITE_HASHES]
    hits += [a + " " + b for a, b in zip(words, words[1:]) if digest(a + " " + b) in SITE_HASHES]
    return hits


def check_line(line):
    found = []
    for what, rx in (("private address", PRIVATE_IP), ("real GPU uuid", GPU_UUID), ("home directory", HOME_DIR)):
        m = rx.search(line)
        if m:
            found.append((what, m.group(0)))
    for w in site_words(line):
        found.append(("site-specific word", w))
    return found


def added_lines(diff):
    path = None
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[4:].strip()
            path = path[2:] if path.startswith("b/") else path
        elif raw.startswith("+") and not raw.startswith("+++"):
            yield path, raw[1:]


def scan(diff):
    bad = []
    for path, line in added_lines(diff):
        if path in SKIP_FILES or "homelab-ok" in line:
            continue
        for what, hit in check_line(line):
            bad.append((path, what, hit))
    return bad


def scan_metadata(text):
    return [(what, hit) for line in text.splitlines() for what, hit in check_line(line)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--stdin", action="store_true")
    a = ap.parse_args()
    meta = []
    if a.stdin:
        diff = sys.stdin.read()
    else:
        diff = subprocess.run(["git", "diff", "-U0", "--no-color", a.base + "...HEAD"], capture_output=True, text=True, check=True).stdout
        log = subprocess.run(["git", "log", "--format=%an%n%ae%n%cn%n%ce%n%B", a.base + "..HEAD"], capture_output=True, text=True, check=True).stdout
        meta = scan_metadata(log)
    bad = scan(diff)
    for path, what, hit in bad:
        print("%s: %s added: %s" % (path, what, hit))
    for what, hit in meta:
        print("commit metadata: %s: %s" % (what, hit))
    if bad or meta:
        print("%d site-specific item(s). Use 192.0.2.x / <model-dir> / <user> placeholders and keep real values in an untracked "
              "local file (see tools/win_server/local.example.json)." % (len(bad) + len(meta)))
        return 1
    print("no site-specific text in the added lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
