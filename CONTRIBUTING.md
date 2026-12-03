# Contributing Guidelines

## 1. Project Overview

This project is developed by a team of four members. We use Git and GitHub to collaborate, manage code changes, and integrate different modules.

## 2. Branching Strategy

The `main` branch contains the stable version of the project.

Each member should create a separate feature branch for their assigned task.

Suggested branches:

- `feature/data-pipeline`
- `feature/model-training`
- `feature/traffic-routing`
- `feature/monitoring`

## 3. Contribution Workflow

Follow these steps before making changes:

1. Clone the GitHub repository.
2. Switch to the latest `main` branch.
3. Create your own feature branch.
4. Implement your assigned functionality.
5. Test your changes.
6. Commit your changes with a meaningful message.
7. Push your feature branch to GitHub.
8. Create a Pull Request to merge your changes into `main`.

## 4. Useful Git Commands

```bash
git clone <repository-url>
git checkout main
git pull origin main
git checkout -b feature/your-feature
git add .
git commit -m "Add your feature"
git push -u origin feature/your-feature
```

## 5. Commit Message Guidelines

Use clear and meaningful commit messages.

Examples:

- `Add data preprocessing module`
- `Train baseline logistic regression model`
- `Implement canary traffic routing`
- `Add KL divergence drift detection`
- `Implement automated rollback`

## 6. Important Rules

- Do not directly push unfinished work to `main`.
- Always pull the latest changes before starting new work.
- Test your code before creating a Pull Request.
- Do not upload datasets, virtual environments, passwords, or secret keys.
- Coordinate with team members before modifying shared files.

## 7. Code Integration

All completed features must be reviewed and merged into the `main` branch through Pull Requests.