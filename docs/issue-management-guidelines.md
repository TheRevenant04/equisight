# Issue Management Guidelines

This document defines how issues are created, triaged, assigned, implemented, and closed in the Equisight repository. It complements the [Git Feature Branching Strategy](git-workflow.md), [Commit Guidelines](commit-guidelines.md), and [Pull Request Guidelines](pr-guidelines.md).

## 1. Issue Lifecycle

| Stage | Owner | Action |
| :--- | :--- | :--- |
| **Open** | Reporter / Maintainer | Issue created with a clear title, description, and labels. |
| **Triaged** | Maintainer | Labels confirmed, priority set, linked to a milestone or project board if applicable. |
| **Assigned** | Maintainer / Contributor | Issue assigned to the person who will implement it. |
| **In Progress** | Assignee | A feature branch is created off `main`; implementation begins. |
| **Review** | Assignee + Reviewer | Pull Request opened; review and CI checks performed. |
| **Done** | Maintainer | PR merged to `main`; issue closed. |

## 2. Creating an Issue

Use the appropriate issue type for the work. Every issue must include:

- A concise, descriptive title.
- A clear description of the problem or proposal.
- Acceptance criteria (a checklist of what "done" looks like).
- Relevant labels for categorization.
- A link to any related issue, PR, or external specification.

### Example feature-request structure

```markdown
## Objective
Brief statement of what should be achieved and why.

## Scope
### In scope
- ...

### Out of scope
- ...

## Technical approach
Sketch of the implementation, files to create/modify, and any new dependencies.

## Documentation updates
List of docs/README sections that must be updated.

## Acceptance criteria
- [ ] Criterion 1
- [ ] Criterion 2

## References
- Link to related issue / spec / external docs
```

## 3. Labels

Apply labels that describe the kind of work (e.g., bug, enhancement, documentation, tests, data-source) and, where used, a priority label. Use only labels that exist in the repository; do not invent labels that are not configured.

## 4. Linking Issues to Branches and PRs

Follow the naming convention from the [Git Feature Branching Strategy](git-workflow.md):

- Branch name format: `<type>/<ticket-id>-<short-description>` (e.g., `feature/23-add-nse-datasource`).
- Include the issue number in the branch name where possible.
- Reference the issue in every commit message and PR description (e.g., `Closes #23` or `Refs #23`).

## 5. Closing an Issue

An issue is closed only when:

- The linked PR has been merged to `main`, **or**
- The issue is resolved by other means and the maintainer confirms, **or**
- The issue is deemed invalid/duplicate and closed with a comment explaining why.

Do not close an issue while its implementation branch is still open or its PR is pending review.
