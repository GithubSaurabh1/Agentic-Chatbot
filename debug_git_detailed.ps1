# Debug Git Repository Status
Write-Host "=== Current Directory ===" -ForegroundColor Cyan
Get-Location

Write-Host "`n=== Python Files Count ===" -ForegroundColor Cyan
(Get-ChildItem -Path . -Recurse -Filter "*.py" -File | Measure-Object).Count

Write-Host "`n=== Git Remote ===" -ForegroundColor Cyan
git remote -v

Write-Host "`n=== Current Branch ===" -ForegroundColor Cyan
git branch

Write-Host "`n=== Files Tracked ===" -ForegroundColor Cyan
$tracked = git ls-files
if ($tracked) {
    $tracked.Count
    $tracked | Select-Object -First 10
}
else {
    Write-Host "NO FILES TRACKED!" -ForegroundColor Red
}

Write-Host "`n=== Unstaged Files ===" -ForegroundColor Cyan
git ls-files --others --exclude-standard | Select-Object -First 20

Write-Host "`n=== Git Status ===" -ForegroundColor Cyan
git status --short

Write-Host "`n=== Last 3 Commits ===" -ForegroundColor Cyan
git log --oneline -3

Write-Host "`n=== Staging All Files ===" -ForegroundColor Yellow
git add -A -v 2>&1 | Select-Object -First 50

Write-Host "`n=== Checking Staged Files ===" -ForegroundColor Cyan
git diff --cached --name-only | Select-Object -First 20
