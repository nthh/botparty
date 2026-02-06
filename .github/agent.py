#!/usr/bin/env python3
"""
botparty agent: reads a GitHub issue, generates a fix, builds, retries.

Model-agnostic. Configure via environment variables:
  LLM_API_KEY     - API key for the model provider
  LLM_MODEL       - Model name (default: gemini-2.5-flash-lite)
  LLM_PROVIDER    - "gemini" or "openai" (default: gemini)
  GITHUB_TOKEN    - GitHub token for issue/PR operations
  GITHUB_REPO     - owner/repo
  ISSUE_NUMBER    - Issue to fix
  BUILD_COMMAND   - Command to verify the fix compiles (default: npm run build)
  MAX_ATTEMPTS    - Retry limit (default: 5)
"""

import os
import sys
import json
import subprocess
import urllib.request

# ---------- Config ----------

API_KEY = os.environ["LLM_API_KEY"]
MODEL = os.environ.get("LLM_MODEL", "gemini-2.5-flash-lite")
PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")
GH_TOKEN = os.environ["GITHUB_TOKEN"]
REPO = os.environ["GITHUB_REPOSITORY"]
ISSUE = os.environ["ISSUE_NUMBER"]
BUILD_CMD = os.environ.get("BUILD_COMMAND", "npm run build")
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "5"))

# ---------- LLM calls ----------


def call_gemini(prompt: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}"
        f":generateContent?key={API_KEY}"
    )
    body = json.dumps(
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 16384},
        }
    ).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as res:
        data = json.loads(res.read())
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_openai(prompt: str) -> str:
    """Works with any OpenAI-compatible endpoint (OpenAI, Claude proxy, Ollama, etc.)"""
    url = os.environ.get("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 16384,
        }
    ).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as res:
        data = json.loads(res.read())
    return data["choices"][0]["message"]["content"]


def call_llm(prompt: str) -> str:
    if PROVIDER == "openai":
        return call_openai(prompt)
    return call_gemini(prompt)


# ---------- GitHub ----------


def gh_api(path: str, method: str = "GET", data: dict | None = None):
    url = f"https://api.github.com{path}"
    body = json.dumps(data).encode() if data else None
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": f"Bearer {GH_TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "botparty-agent",
        },
    )
    with urllib.request.urlopen(req) as res:
        return json.loads(res.read())


def get_issue() -> dict:
    return gh_api(f"/repos/{REPO}/issues/{ISSUE}")


def comment_on_issue(body: str):
    gh_api(f"/repos/{REPO}/issues/{ISSUE}/comments", "POST", {"body": body})


# ---------- File discovery ----------


def find_source_files(max_files: int = 20) -> list[str]:
    """Find all source files, excluding common non-source dirs."""
    result = subprocess.run(
        [
            "find", ".", "-type", "f",
            "(", "-name", "*.ts", "-o", "-name", "*.tsx",
            "-o", "-name", "*.js", "-o", "-name", "*.jsx",
            "-o", "-name", "*.py", "-o", "-name", "*.css",
            "-o", "-name", "*.html", ")",
            "-not", "-path", "*/node_modules/*",
            "-not", "-path", "*/dist/*",
            "-not", "-path", "*/.git/*",
            "-not", "-path", "*/vendor/*",
        ],
        capture_output=True,
        text=True,
    )
    files = [f.strip() for f in result.stdout.strip().split("\n") if f.strip()]
    # Sort by modification time (most recent first)
    files.sort(key=lambda f: os.path.getmtime(f) if os.path.exists(f) else 0, reverse=True)
    return files[:max_files]


def rank_files(files: list[str], keywords: list[str]) -> list[str]:
    """Rank files by keyword relevance to the issue."""
    scored = []
    for f in files:
        score = sum(1 for kw in keywords if kw in f.lower())
        # Boost files with content matches
        try:
            content = open(f).read(4000).lower()
            score += sum(2 for kw in keywords if kw in content)
        except Exception:
            pass
        scored.append((score, f))
    scored.sort(reverse=True)
    return [f for _, f in scored if _ > 0] or files[:10]


def read_files(paths: list[str]) -> dict[str, str]:
    result = {}
    for p in paths:
        try:
            with open(p) as f:
                result[p] = f.read()
        except Exception:
            pass
    return result


# ---------- Response parsing ----------


def parse_file_changes(response: str) -> dict[str, str]:
    """Parse FILE: blocks from LLM response."""
    changes: dict[str, str] = {}
    current_file = None
    lines: list[str] = []
    in_block = False

    for line in response.split("\n"):
        if line.startswith("FILE:"):
            # Save previous
            if current_file and lines:
                changes[current_file] = "\n".join(lines)
            current_file = line.split("FILE:", 1)[1].strip()
            lines = []
            in_block = False
        elif current_file is not None:
            if line.startswith("```"):
                if in_block:
                    in_block = False  # closing fence
                else:
                    in_block = True  # opening fence (skip lang tag)
            elif in_block:
                lines.append(line)

    if current_file and lines:
        changes[current_file] = "\n".join(lines)

    return changes


def apply_changes(changes: dict[str, str]):
    for path, content in changes.items():
        # Normalize path (remove leading ./ if present)
        path = path.lstrip("./")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        print(f"    wrote: {path}")


# ---------- Build ----------


def run_build() -> tuple[bool, str]:
    try:
        result = subprocess.run(
            BUILD_CMD, shell=True, capture_output=True, text=True, timeout=120
        )
        output = (result.stdout + "\n" + result.stderr).strip()
        return result.returncode == 0, output
    except subprocess.TimeoutExpired:
        return False, "Build timed out after 120s"


# ---------- Main loop ----------

PROMPT_TEMPLATE = """You are a coding agent fixing a bug. Generate the minimal code changes needed.

ISSUE:
Title: {title}
Body:
{body}

CODEBASE FILES:
{files_context}
{error_section}
OUTPUT FORMAT — for each file you change, output exactly:

FILE: path/to/file.ext
```
complete file contents
```

RULES:
1. Output the COMPLETE file contents, not just diffs.
2. Only include files you actually changed.
3. Keep changes minimal — fix the issue, nothing else.
4. Make sure the code compiles. The build command is: {build_cmd}
5. If you're unsure which file to change, pick the most likely one.
"""


def main():
    print(f"botparty agent: fixing issue #{ISSUE} in {REPO}")
    print(f"Model: {PROVIDER}/{MODEL} | Build: {BUILD_CMD} | Max attempts: {MAX_ATTEMPTS}")

    # 1. Fetch issue
    issue = get_issue()
    title = issue["title"]
    body = issue.get("body") or "No description provided."
    print(f"\nIssue: {title}")

    comment_on_issue(f"🤖 Picking this up. Using `{MODEL}` with up to {MAX_ATTEMPTS} attempts.")

    # 2. Find relevant files
    keywords = [
        w.strip(".,;:!?\"'`()[]{}#").lower()
        for w in (title + " " + body).split()
        if len(w.strip(".,;:!?\"'`()[]{}#")) > 2
    ]
    all_files = find_source_files()
    relevant = rank_files(all_files, keywords)
    file_contents = read_files(relevant)

    print(f"Found {len(relevant)} relevant files: {[os.path.basename(f) for f in relevant[:8]]}")

    # 3. Build-retry loop
    build_errors = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n{'='*40}")
        print(f"Attempt {attempt}/{MAX_ATTEMPTS}")
        print(f"{'='*40}")

        files_ctx = ""
        for path, content in file_contents.items():
            files_ctx += f"\n--- {path} ---\n{content}\n"

        error_section = ""
        if build_errors:
            error_section = f"\nPREVIOUS BUILD FAILED. Fix these errors:\n{build_errors}\n"

        prompt = PROMPT_TEMPLATE.format(
            title=title,
            body=body,
            files_context=files_ctx,
            error_section=error_section,
            build_cmd=BUILD_CMD,
        )

        # Call LLM
        print("  Calling LLM...")
        try:
            response = call_llm(prompt)
        except Exception as e:
            print(f"  LLM error: {e}")
            build_errors = f"LLM call failed: {e}"
            continue

        # Parse changes
        changes = parse_file_changes(response)
        if not changes:
            print("  No file changes in response, retrying...")
            build_errors = "No FILE: blocks found. Output each changed file as FILE: path\\n```\\ncontent\\n```"
            continue

        print(f"  Files changed: {list(changes.keys())}")

        # Apply
        apply_changes(changes)

        # Build
        print(f"  Building: {BUILD_CMD}")
        success, output = run_build()

        if success:
            print("\n  ✓ Build passed!")
            comment_on_issue(
                f"🤖 Build passed on attempt {attempt}/{MAX_ATTEMPTS}. Creating PR..."
            )
            return True
        else:
            # Truncate error to last 2000 chars to fit in prompt
            build_errors = output[-2000:]
            print(f"  ✗ Build failed:\n{output[-500:]}")

            # Re-read changed files for next attempt
            file_contents.update(read_files(list(changes.keys())))

    # All attempts exhausted
    print(f"\n✗ Failed after {MAX_ATTEMPTS} attempts.")
    comment_on_issue(
        f"🤖 Couldn't fix this automatically after {MAX_ATTEMPTS} attempts. "
        f"Last build error:\n```\n{build_errors[-500:]}\n```\n"
        f"A human should take a look."
    )
    return False


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
