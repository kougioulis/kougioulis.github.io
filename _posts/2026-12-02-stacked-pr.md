---
layout: distill
title: A guide to stacked PRs
date: 2026-12-02 10:00:00
description: Facilitating code reviews with stacked pull requests
tags: git pr stack
thumbnail: assets/img/80cc41ff.png
categories: comments
giscus_comments: true
related_posts: true 
featured: false
citation: true
bibliography: 2026-12-02.bib
mermaid:
  enabled: true
  zoomable: false 
toc:

  - name: "What a stack looks like"
  - name: "Building the stack"
  - name: "Applying changes somewhere lower in the stack"
---

Large pull requests with thousands of modified lines are inherently hard to review: remaining open for days, skimmed over by reviewers instead of checked, and increasingly prone to conflicts as `main` moves forward in the history tree. GitHub's **stacked** pull requests address this by splitting one big change into a chain of small PRs, each built on top of the previous one <d-cite key="github2026stacked"></d-cite>.

Each PR shows only its own diff, so reviewers can go through them one at a time, bottom to top, while you keep working on your next batch of changes. If there is a way to develop features in a sequential manner, where the next set of changes depends on the previous, this approach becomes ideal.


## What a stack looks like

Each branch in the stack starts from the branch directly below it, not from `main`. The following mermaid diagram shows this explicitly:

```mermaid
gitGraph TB:
    commit id: "main1"
    commit id: "main2"

    branch "stack/a"
    checkout "stack/a"
    commit id: "a1"
    commit id: "a2"

    branch "stack/b"
    checkout "stack/b"
    commit id: "b1"

    branch "stack/c"
    checkout "stack/c"
    commit id: "c1"
    commit id: "c2"

    checkout main
    commit id: "main3"
```

The bottom branch of the stack (`stack/a`) directly targets `main`. Then, the second branch (`stack/b`) targets `stack/a`, the third (`stack/c`) targets `stack/b` and so on.


## Building the stack

<aside><p>Building a stack is easier using the <a href="https://docs.github.com/en/pull-requests/get-started/stacked-prs-quickstart">GitHub CLI (<code>gh</code>) tool</a>. For completeness, we employ vanilla git commands.</p></aside>

The first step is to create each new branch directly from the current one, so the current branch becomes its base branch:

```bash
git checkout main
git checkout -b stack/a
git add . && git commit -m "feat: add data model"
git push -u origin stack/a
```

```bash
git checkout -b stack/b      # branches off stack/a
git add . && git commit -m "feat: add API endpoints"
git push -u origin stack/b
```

```bash
git checkout -b stack/c      # branches off stack/b
git add . && git commit -m "feat: add UI"
git push -u origin stack/c
```

Then, GitHub offers the option to open the PRs as a stack, setting each PR's base branch to the branch below it. For example, in this stack with three branches:

- `stack/a` → `main`
- `stack/b` → `stack/a`
- `stack/c` → `stack/b`

See GitHub's guide to [stacked pull requests](https://docs.github.com/en/pull-requests/how-tos/stacked-pull-requests) for the details <d-cite key="github2026stacked"></d-cite>.


## Applying changes somewhere lower in the stack

Let's say that review feedback lands on `stack/a`. Commit the fix there, then rebase every branch above it onto its new base, **from the bottom up**:

```bash
git checkout stack/a
git add . && git commit -m "fix: address review comments"
git push
```

```bash
git checkout stack/b
git rebase stack/a
git push --force-with-lease
```

```bash
git checkout stack/c
git rebase stack/b
git push --force-with-lease
```

Rebasing rewrites history, so a force push is needed in this case. Exactly the same idea works for updating from the main branch: rebase the bottom of the stack onto it and then work the way up. The same principle applies for merging.

<aside><p>Use <code>--force-with-lease</code> rather than <code>--force</code>, as it refuses to push if someone else has pushed to the branch since the last fetch, so work is not overwritten by accident.</p></aside>

<aside><p><b>Tip:</b> with Git 2.38 or newer, a single rebase from the top branch moves every branch in the stack at once <d-cite key="git2026rebase"></d-cite>.</p></aside>

Or, in one go:

```bash
git checkout stack/c
git rebase --update-refs origin/main
git push --force-with-lease origin stack/a stack/b stack/c
```
