# Git Feature Branching Strategy

Our repository follows a **Feature Branch Workflow** (also known as GitHub Flow) to keep `main` stable, clean, and always deployable. All new development, bug fixes, and experiments happen in isolated branches before being merged via Pull Request (PR).

---

## 1. Branch Types & Lifecycle

| Branch      | Base Source | Merge Target | Lifetime  | Description                                          |
| :---------- | :---------- | :----------- | :-------- | :--------------------------------------------------- |
| `main`      | —           | —            | Permanent | Production-ready code. Direct pushes are prohibited. |
| `feature/*` | `main`      | `main`       | Temporary | New features and enhancements. Deleted after merge.  |
| `fix/*`     | `main`      | `main`       | Temporary | Non-urgent bug fixes. Deleted after merge.           |
| `hotfix/*`  | `main`      | `main`       | Temporary | Urgent production patches. Deleted after merge.      |
| `chore/*`   | `main`      | `main`       | Temporary | Maintenance, dependency updates, or refactoring.     |

---

## 2. Naming Conventions

Use **lowercase** and **kebab-case** (hyphens) for readability, following the format: `<type>/<ticket-id>-<short-description>`.

- **Good:** `feature/PROJ-104-user-authentication`
- **Good:** `fix/PROJ-210-header-alignment`
- **Good:** `hotfix/payment-gateway-timeout`
- **Avoid:** `johns-branch`, `feature/new_stuff`, `fix123`

---

## 3. Step-by-Step Workflow

### Step 1: Sync and Create a Branch

Always branch off the latest version of `main`.

```bash
git checkout main
git pull origin main
git checkout -b feature/PROJ-123-short-description
```

### Step 2: Develop & Commit

Make small, atomic commits following the [commit guidelines](commit-guidelines.md). Push your branch regularly to back up your work.

### Step 3: Stay Up to Date with `main`

If `main` has moved forward while you are working, update your branch to avoid merge conflicts later:

```bash
git fetch origin
git rebase origin/main
# Resolve any conflicts, then force-push safely:
git push --force-with-lease
```

### Step 4: Open a Pull Request (PR)

1. Open a Pull Request targeting `main`.
2. Fill out the PR description template (summary of changes, related ticket, testing steps).
3. Ensure all automated CI/CD checks (linters, unit tests, builds) pass.
4. Request at least **1–2 code reviews** from teammates.

### Step 5: Merge and Cleanup

Once approved and all checks pass:

1. **Squash and Merge** (recommended) or **Merge Commit** into `main`.
2. Delete the remote feature branch via GitHub/GitLab UI.
3. Clean up your local branch:

```bash
git checkout main
git pull origin main
git branch -d feature/PROJ-123-short-description
```

---

## 4. Branch Protection Rules (`main`)

- **Require a pull request before merging** (minimum 1 approval).
- **Require status checks to pass** before merging (CI tests must be green).
- **Require branches to be up to date** before merging.
- **Block force pushes** to `main`.
