## Action lockfile

`actions.lock` records the commit each action used by these workflows resolves to, and GitHub Actions runs those commits. After adding a workflow or changing a `uses:` line, regenerate it with the `gh actions-lock` GitHub CLI extension and commit it with the change:

```bash
gh extension install github/gh-actions-lock  # once
gh actions-lock
```
