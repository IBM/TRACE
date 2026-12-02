# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path
import os

THIS_FILE = Path(__file__).resolve()
TEST_DIR = THIS_FILE.parent

EXAMPLES_DIR = (TEST_DIR / ".." / "examples").resolve()

SCRIPT_NAME = "compile_model.py"
MAX_WORKERS = min(8, os.cpu_count() or 1)

SKIP_EXAMPLES = {"MobileBERT", "Mixtral", "Llama", "mixtral"}
KNOWN_FAIL = {"BERT"}


def run_script(script_path: Path):
    """
    Run a compile_model.py script in its own directory.
    Returns (script_path, returncode, stdout, stderr)
    """
    result = subprocess.run(
        [sys.executable, script_path],
        cwd=script_path.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    return (
        script_path,
        result.returncode,
        result.stdout,
        result.stderr,
    )


def main():
    scripts = [
        s
        for s in sorted(EXAMPLES_DIR.rglob(SCRIPT_NAME))
        if str(s.parent.relative_to(EXAMPLES_DIR)) not in SKIP_EXAMPLES
    ]

    for s in SKIP_EXAMPLES:
        print(f"⏭ Skipped: {s}")

    if not scripts:
        print("❌ No compile_model.py scripts found.")
        sys.exit(1)

    print(f"Found {len(scripts)} compile_model.py scripts")
    # print(f"Running in parallel with up to {MAX_WORKERS} workers\n")

    failures = []
    # with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    # futures = {executor.submit(run_script, s): s for s in scripts}

    for s in scripts:
        script, returncode, stdout, stderr = run_script(s)
        rel_path = script.relative_to(EXAMPLES_DIR)
        if returncode == 0:
            print(f"✅ PASSED: {rel_path}")
        else:
            print(f"❌ FAILED: {rel_path}")
            print("---- stdout ----")
            print(stdout)
            print("---- stderr ----")
            print(stderr)
            failures.append(script.parent)

    print("\n====================")
    print("Test Summary")
    print("====================")
    print(f"Total:  {len(scripts)}")
    print(f"Passed: {len(scripts) - len(failures)}")
    print(f"Failed: {len(failures)}")

    if failures:
        print("\nFailed scripts:")
        has_regressed = False
        for f in failures:
            print(f" - {f.relative_to(EXAMPLES_DIR)}")
            if f.name not in KNOWN_FAIL:
                has_regressed = True
                print(f"Regression found - {f.relative_to(EXAMPLES_DIR)}")
        if has_regressed:
            sys.exit(1)


if __name__ == "__main__":
    main()
    sys.exit(0)
