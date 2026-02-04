Write-Host "=== Git Status ===" -ForegroundColor Green
git status

Write-Host "`n=== Files Tracked by Git ===" -ForegroundColor Green
git ls-files | Measure-Object -Line

Write-Host "`n=== Last Commit ===" -ForegroundColor Green
git log -1 --stat

Write-Host "`n=== Remote Info ===" -ForegroundColor Green
git remote -v

Write-Host "`n=== Branch Info ===" -ForegroundColor Green
git branch -a
