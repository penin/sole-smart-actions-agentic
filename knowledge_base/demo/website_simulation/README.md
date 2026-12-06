# Simulated Sole website (synthetic)

Local fixtures for the **clearly labelled** website-monitoring simulation (Scenario D) and the automated tests.
All content is synthetic and written by the project team; it is **not** Sole's real website.

* `v1/` - the baseline: an FAQ page with two questions and a PDF guide.
* `v2/` - after a simulated update: one answer changed, one new question ("Can I schedule a recurring transfer?"),
  and a cosmetic footer change (ignored because headers, footers and navigation are stripped before hashing).

`manifest.json` maps `https://sole-fintech.com/...` URLs to files, so the monitor runs through the same URL
validation, robots.txt, sitemap discovery, extraction, hashing and review-queue code as the real website.
