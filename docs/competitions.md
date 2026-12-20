# Competitions and build logs

Create `content/competitions/<slug>/index.md` for a competition and sibling Markdown files for its build-log entries. The build discovers them automatically; no route or navigation edits are needed.

```text
content/competitions/my-challenge/index.md  → /competitions/my-challenge
content/competitions/my-challenge/week-1.md → /competitions/my-challenge/week-1
```

## Competition frontmatter

```yaml
---
title: My challenge
description: What I am building and measuring.
platform: Kaggle
host: Example host
type: Hackathon
url: https://example.com/competition
start: 2026-11-09
deadline: 2027-01-05
prize: "$10,000"
status: active
my_status: "Building; first submission pending."
best_score: "0.108 on four development tasks"
reference_score: "0.491 on the full development set"
topics: [Agents, Evals]
accent: "#7fb0ff"
order: 1
---

Write the overview here in Markdown.
```

Supported fields: `title`, `description`, `platform`, `host`, `type`, `url`, `start`, `deadline`, `prize`, `status`, `my_status`, `best_score`, `reference_score`, `topics`, `accent`, `order`. `status` accepts `active` (default) or `finished`. Scores can be numbers or quoted text; zero is preserved. Keep context such as model, task set and metric in the score text because the site does not assume scores are directly comparable.

Use `YYYY-MM-DD` dates. Active cards calculate calendar days left in the reader's local timezone when rendered, showing “Due today” or “Deadline passed” at the boundary. A deadline does not automatically mark a competition finished. Set `status: finished`, put the final result in `my_status`, and update `best_score` when the result is known.

`order` sorts competitions ascending, with natural slug order as the tie-breaker. Missing fields have neutral placeholders. Titles fall back to a leading H1 or the filename; descriptions fall back to the first prose paragraph.

## Log-entry frontmatter

```yaml
---
title: "Week 1: First runs"
description: The baseline, the failures, and the next experiment.
date: 2026-11-18
order: 1
tags: [agents, evals]
motif: graph
accent: "#7fb0ff"
---

Write the full article here in Markdown.
```

Entries support `title`, `description`, `date`, `order`, `tags`, `motif`, `accent`, and the shared optional `cover` field. `motif` and `cover` are retained as article metadata; the entry layout uses a scoreboard strip above the article. An optional `slug` overrides the filename and must contain lowercase letters, digits and single hyphens. Entry slugs must be unique within a competition.

Entries sort by ascending `order`, then ascending `date`, then natural filename/slug order. Entries with an explicit order come before entries without one. The timeline and previous/next links use this same order. Files must sit beside `index.md`; nested folders are not log entries. Relative Markdown links such as `[Overview](./index.md)` and `[Next entry](./week-2.md)` are rewritten to site routes.

Both index and entry files accept `date` and `updated` for publication/revision dates, `draft: true` to exclude them in production, and `hidden: true` to exclude them in every build. Hiding or drafting the index excludes its entries too. Folders/files beginning with `.` or `_` are ignored. Sitemap modification dates use Git source history and explicit publication/revision dates, including the latest entry for a competition overview; deadlines and the build clock are never revision dates.

The body uses the existing article renderer: tables, Mermaid, inline SVG figures, images, callouts, highlighted code and display maths work as in writings. The build generates canonical HTML and client SEO metadata, JSON-LD, sitemap entries, RSS items (overviews and entries), `llms.txt` links, Markdown alternatives and searchable article sections. Unknown competition or entry URLs use the existing noindex page.

After adding content, run:

```sh
npm run typecheck
npm run build
npm run check:seo
```
