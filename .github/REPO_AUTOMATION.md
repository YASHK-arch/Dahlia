# Repository Automation, Labels & Roadmap Setup

This guide documents the GitHub automation rules configured for **YASHK-arch/Dahlia**.

---

## 1. Label Taxonomy

The repository uses consistent prefixed labels synced with `.github/labeler.yml` and `.github/ISSUE_TEMPLATE/`:

- **Type:** `type: bug`, `type: feature`, `type: docs`, `type: chore`
- **Priority:** `priority: low`, `priority: medium`, `priority: high`, `priority: critical`
- **Status:** `status: triage`, `status: in-progress`, `status: blocked`, `status: review-needed`, `status: stale`
- **Size:** `size: XS`, `size: S`, `size: M`, `size: L`, `size: XL`
- **Area:** `area: combined-layer`, `area: assembly`, `area: facial-tuning`, `area: im2haircut`, `area: mcp-pipeline`, `area: docs`, `area: ci/cd`
- **Community:** `good first issue`, `help wanted`, `question`, `announcement`

---

## 2. Recommended Branch Protection (`main`)

As additional contributors join the project, configure **Settings > Branches > Add rule** for `main`:

- Require a pull request before merging (`1` approving review)
- Require status checks to pass (`Build & Verify Dahlia Studio Extension` from `.github/workflows/ci.yml`)
- Require linear history
- Block force pushes and branch deletions

---

## 3. GitHub Projects Roadmap Configuration

Create a **GitHub Project (Roadmap template)** under `https://github.com/YASHK-arch/Dahlia/projects` with:

- **Views:**
  - **Board:** Grouped by Status (`Todo`, `In Progress`, `In Review`, `Done`)
  - **Roadmap / Timeline:** Quarterly milestones (`Q1: Stage 3 FashionCraft & Asset Search`, `Q2: Stage 0 Deep RL Auto-Solve`, `Q3: Stage 4B Hybrid Groom & Stage 5 MCP QA`)
  - **Table:** Sorted by Priority and Target Stage (`stage0`..`stage5`)
- **Built-in Project Workflows:**
  - Auto-add new issues labeled `type: feature` or `type: bug`
  - Auto-set status to `In Progress` when linked PR is opened and `Done` when merged
