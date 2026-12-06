# Pull Request Guidelines

## 1. Open a Pull Request

Once changes are committed and pushed to the feature branch:

1. Open a Pull Request targeting `main`.
2. Fill out the PR description template (summary of changes, related ticket, testing steps).
3. Ensure all automated CI/CD checks (linters, unit tests, builds) pass.
4. Request at least **1–2 code reviews** from teammates.

## 2. CI Checks

If CI checks are configured, they are performed automatically on every push to the PR branch. All checks must pass before the PR can be merged:

- Linting passes
- Unit tests pass
- Builds succeed

## 3. Review Process

A reviewer reviews the changes:

- **Approved and tests pass** → The PR is ready to be merged.
- **Reviewer requests changes** → Implement the requested fixes, push updates, and repeat the review process.
- **CI fails** → Fix the failing checks, push updates, and repeat the review process.

The review cycle continues until the PR is approved and all checks pass.

## 4. Merge and Cleanup

Once approved and all checks pass:

1. **Squash and Merge** (recommended) or **Merge Commit** into `main`.
2. Delete the remote feature branch via GitHub/GitLab UI.
3. Clean up your local branch:

```bash
git checkout main
git pull origin main
git branch -d feature/<ticket-id>-<short-description>
```

## 5. Branch Protection Rules (`main`)

- **Require a pull request before merging** (minimum 1 approval).
- **Require status checks to pass** before merging (CI tests must be green).
- **Require branches to be up to date** before merging.
- **Block force pushes** to `main`.
