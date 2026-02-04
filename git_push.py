import subprocess
import os

os.chdir(r"d:\Agentic RAG Chatbot")

def run_git(args):
    result = subprocess.run(["git"] + args, capture_output=True, text=True)
    print(f"\n=== git {' '.join(args)} ===")
    if result.stdout:
        print("STDOUT:", result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    print("Return code:", result.returncode)
    return result

# Check current status
run_git(["status"])
run_git(["remote", "-v"])
run_git(["branch"])

# Check tracked files
result = run_git(["ls-files"])
print(f"Tracked files count: {len(result.stdout.splitlines()) if result.stdout else 0}")

# Check untracked files
result = run_git(["ls-files", "--others", "--exclude-standard"])
print(f"Untracked files count: {len(result.stdout.splitlines()) if result.stdout else 0}")

# Add all files
run_git(["add", "-A"])

# Check what's staged
run_git(["status", "--short"])

# Commit
run_git(["commit", "-m", "Initial commit: Agentic RAG Chatbot with backend"])

# Push to GitHub
run_git(["push", "-u", "origin", "master"])
