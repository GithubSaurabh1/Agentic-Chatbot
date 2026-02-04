import subprocess
import os

os.chdir(r"d:\Agentic RAG Chatbot")

with open("git_result.txt", "w") as f:
    def run_git(args, f=f):
        result = subprocess.run(["git"] + args, capture_output=True, text=True)
        f.write(f"\n=== git {' '.join(args)} ===\n")
        f.write(f"STDOUT: {result.stdout}\n")
        f.write(f"STDERR: {result.stderr}\n")
        f.write(f"Return code: {result.returncode}\n")
        return result

    run_git(["status"])
    run_git(["remote", "-v"])
    run_git(["ls-files"])
    run_git(["add", "-A"])
    run_git(["status", "--short"])
    run_git(["commit", "-m", "Initial commit: Agentic RAG Chatbot"])
    run_git(["push", "-u", "origin", "master"])

print("Done! Check git_result.txt")
