# Publish VoiceGit on GitHub

Target account: `nasimanbano75-oss`. Suggested repository name: `voicegit`.

This folder contains application source, tests, and documentation. Model weights, voice recordings, and generated WAVs are not needed in the public repository. Review the changes and run the tests before publishing.

## Browser route

1. Sign in to GitHub as `nasimanbano75-oss`.
2. Create a new repository named `voicegit` and choose **Public**. If that name already exists, inspect the existing repository before reusing it.
3. Upload the **contents** of this project folder, preserving the `tests/` and `.github/workflows/` directories. Include `.gitignore`; exclude `.git/`, virtual environments, `outputs/`, and cache folders.
4. Commit the upload to the default branch. Open the repository's Actions tab to see whether the workflow passes. No remote CI result is claimed until it has actually run.

## Git / GitHub CLI route

Extract the project, open a terminal in that folder, and authenticate with the official GitHub CLI:

```bash
gh auth login
gh api user --jq .login
```

The reported account should be `nasimanbano75-oss`. If it is another account, switch accounts before publishing.

Configure the commit email using an address verified on **your** GitHub account or the exact GitHub-provided noreply address from your email settings. Replace the placeholder below; do not leave it as-is.

```bash
git init -b main
git config user.name "nasimanbano75-oss"
git config user.email "REPLACE_WITH_YOUR_GITHUB_VERIFIED_OR_NOREPLY_EMAIL"
git add .
git diff --cached --stat
git commit -m "Add VoiceGit local Hinglish voiceover studio"
gh repo create nasimanbano75-oss/voicegit --public --source . --remote origin --push
```

If `voicegit` already exists, stop at the create error and inspect it rather than overwriting its history.

GitHub links commit contributions to the commit email and qualifying branches. See [the official contribution reference](https://docs.github.com/en/account-and-profile/reference/profile-contributions-reference). A new public project demonstrates current work; acceptance into any subscription or sponsorship program is decided by that program.
