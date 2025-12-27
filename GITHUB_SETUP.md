# GitHub Setup Guide

## Quick Steps to Push to GitHub

### 1. Initialize Git Repository (if not already done)

```bash
git init
```

### 2. Add All Files

```bash
git add .
```

This will add all files EXCEPT those listed in `.gitignore` (including the `compare-code` folder).

### 3. Verify What Will Be Committed

```bash
git status
```

Make sure `compare-code/`, `venv/`, `outputs/`, and `temp/` are NOT listed.

### 4. Create Initial Commit

```bash
git commit -m "Initial commit: Cricket bowling biomechanics analysis API"
```

### 5. Create GitHub Repository

1. Go to [GitHub](https://github.com)
2. Click "New Repository" (+ icon in top right)
3. Name it: `cricket-bowling-analysis` (or your preferred name)
4. **DO NOT** initialize with README (we already have one)
5. Click "Create Repository"

### 6. Link Local Repo to GitHub

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name.

### 7. Push to GitHub

```bash
git branch -M main
git push -u origin main
```

## Verify Exclusions

To double-check that certain folders are excluded:

```bash
# This should show "compare-code/" is ignored
git check-ignore compare-code/

# This should show "venv/" is ignored
git check-ignore venv/

# This should show "outputs/" is ignored
git check-ignore outputs/
```

## What Gets Pushed

✅ **WILL be pushed:**
- `cricket_/` - Main application code
- `dashboard.py` - Streamlit dashboard
- `requirements.txt` - Dependencies
- `README.md` - Documentation
- `.gitignore` - Git ignore rules
- `input-videos/` - Example videos (optional, can exclude if too large)

❌ **WILL NOT be pushed:**
- `compare-code/` - Reference code
- `venv/` - Virtual environment
- `outputs/` - Generated output files
- `temp/` - Temporary files
- `__pycache__/` - Python cache
- `.env` files - Environment variables

## Optional: Exclude Input Videos

If the input videos are large and you don't want to push them:

1. Add to `.gitignore`:
```
input-videos/
```

2. Remove from git if already tracked:
```bash
git rm -r --cached input-videos/
git commit -m "Remove input videos from tracking"
```

## Update Repository Later

After making changes:

```bash
git add .
git commit -m "Your commit message describing the changes"
git push
```

## Clean Up Before Pushing (Optional)

Remove any unnecessary files:

```bash
# Remove all __pycache__ directories
find . -type d -name "__pycache__" -exec rm -rf {} +

# Remove test codec file if exists
rm -f test_codec.mp4

# Remove any .pyc files
find . -type f -name "*.pyc" -delete
```

## Troubleshooting

### If compare-code folder is still being tracked:

```bash
git rm -r --cached compare-code/
git commit -m "Remove compare-code folder from tracking"
```

### If outputs folder is still being tracked:

```bash
git rm -r --cached outputs/
git commit -m "Remove outputs folder from tracking"
```

### Force push (use with caution):

```bash
git push -f origin main
```

**Note:** Only use force push if you're certain and it's your personal repository!

