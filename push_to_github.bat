@echo off
echo === CHECKING GIT STATUS === > git_check.log
git status >> git_check.log 2>&1

echo. >> git_check.log
echo === FILES IN REPO === >> git_check.log
git ls-files >> git_check.log 2>&1

echo. >> git_check.log
echo === UNSTAGED FILES === >> git_check.log
git ls-files --others --exclude-standard >> git_check.log 2>&1

echo. >> git_check.log
echo === ADDING ALL FILES === >> git_check.log
git add -A >> git_check.log 2>&1

echo. >> git_check.log
echo === CHECKING WHAT'S STAGED === >> git_check.log
git status --short >> git_check.log 2>&1

echo. >> git_check.log  
echo === COMMITTING === >> git_check.log
git commit -m "Add all Agentic RAG Chatbot files" >> git_check.log 2>&1

echo. >> git_check.log
echo === PUSHING TO GITHUB === >> git_check.log
git push origin master >> git_check.log 2>&1

echo Done! Check git_check.log
