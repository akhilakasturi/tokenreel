"""Maintainer-side adoption report from public signals. Needs the gh CLI. Prints nothing private.

Who is visible: stargazers, forkers and issue authors (public GitHub profiles).
PyPI does not reveal who downloads, only counts, and mirrors/CI inflate them.
"""
import json
import subprocess
import urllib.request

REPO = "sunilgentyala/tokenreel"


def gh(path: str):
    out = subprocess.run(["gh", "api", "--paginate", path], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out.replace("][", ","))


def main() -> None:
    stars = gh(f"repos/{REPO}/stargazers")
    forks = gh(f"repos/{REPO}/forks")
    issues = gh(f"repos/{REPO}/issues?state=all")
    print(f"stargazers ({len(stars)}):", ", ".join(u["login"] for u in stars) or "none")
    print(f"forkers ({len(forks)}):", ", ".join(f["owner"]["login"] for f in forks) or "none")
    print(f"issue and PR authors ({len(issues)}):", ", ".join(sorted({i["user"]["login"] for i in issues})) or "none")
    try:
        with urllib.request.urlopen("https://pypistats.org/api/packages/tokenreel/recent", timeout=10) as r:
            print("PyPI recent downloads (counts only, includes bots and mirrors):", json.load(r)["data"])
    except Exception as e:  # noqa: BLE001
        print("PyPI stats unavailable:", e)


if __name__ == "__main__":
    main()
