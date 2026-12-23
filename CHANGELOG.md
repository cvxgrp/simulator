# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com),
and entries are generated from [Conventional Commits](https://www.conventionalcommits.org).

## [1.6.0] - 2026-12-23

### New Features
- Add ClusterFuzzLite fuzzing scaffold for cvx.simulator (#770)
- Add Portfolio.trade_volume, the total traded value per timestamp (#364) (#848)

### Bug Fixes
- *(portfolio)* Correct Raises docstring and split __post_init__ concerns (#781)
- Add PyPI classifiers and drop TRY003 noqa on exceptions (#791)
- *(fuzzing)* Bundle scipy into frozen fuzz targets (#798)
- Enforce 100% coverage and document the test-layout opt-out (#814)
- Guard State.weights against a degenerate NAV (#844) (#847)
- *(ci)* Exempt scipy from the license scan (#868)

### Documentation
- Add runnable examples to the public API and run doctests in CI (#815)
- Describe the cvx.simulator package as it actually is (#816)
- Add CLAUDE.md (#825)
- Drop the Renovate entry from SECURITY.md (#831)
- Fix dead README links (#833)
- Link the private vulnerability report form in SECURITY.md (#874)
- Add a contact address to SECURITY.md (#877)
- Describe SECURITY.md as locally owned (#879) (#881)
- Accept the maintainability index of portfolio.py and state.py (#878) (#882)

### Dependencies
- *(deps)* Use rhiza's downstream dependabot config (#863)

### Maintenance
- Chore(deps-dev)(deps-dev): bump the python-dependencies group with 4 updates (#769)
- Chore(deps)(deps): bump the github-actions group with 3 updates (#773)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#772)
- Update rhiza to v1.0.0 (#775)
- Chore(deps)(deps): bump polars in the python-dependencies group (#776)
- Chore(deps)(deps): bump the github-actions group with 12 updates (#777)
- Chore(deps-dev)(deps-dev): bump marimo in the python-dependencies group (#778)
- Update rhiza to v1.1.1 (#782)
- *(portfolio)* Extract analytics surface into PortfolioAnalytics mixin (#784)
- Update rhiza to v1.1.2 (#785)
- *(utils)* Dedupe pandas/polars interpolation variants (#787)
- Update rhiza to v1.1.3 (#788)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#792)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#794)
- Chore(deps)(deps): bump the github-actions group with 13 updates (#793)
- Chore(deps)(deps): bump docker/login-action in the github-actions group (#795)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#796)
- Update rhiza to v1.2.5 (#797)
- Chore(deps)(deps): bump the github-actions group with 4 updates (#800)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#801)
- Update rhiza to v1.3.2 (#803)
- Move bumpversion config into pyproject.toml (#804)
- Chore(deps)(deps): bump pymdown-extensions from 10.21.3 to 11.0.1 (#805)
- Update rhiza to v1.3.3 (#808)
- Chore(deps)(deps): bump the github-actions group with 3 updates (#806)
- Chore(deps)(deps): bump polars in the python-dependencies group (#807)
- *(tests)* Group the interpolation tests by behaviour (#817)
- Pin the PyPI publish action and drop the duplicate CodeQL workflow (#818)
- Chore(deps)(deps): bump actions/checkout in the github-actions group (#819)
- Migrate rhiza to v1.4.2 and recover the make layer's settings (#820)
- Update rhiza to v1.5.0 (#821)
- Prune exclude entries the template no longer ships (#822)
- Drop the exclude entries for the retired mutation/fuzzing workflows (#823)
- Remove the orphaned fuzz harness (#824)
- Chore(deps-dev)(deps-dev): bump marimo in the python-dependencies group (#827)
- Update rhiza to v1.6.0 (#828)
- Update rhiza to v1.7.0 (#830)
- Update rhiza to v1.7.1 (#832)
- Chore(deps)(deps): bump polars in the python-dependencies group (#834)
- Update rhiza to v1.7.2 (#835)
- Chore(deps)(deps): bump jquantstats in the python-dependencies group (#837)
- Update rhiza to v1.8.0 (#838)
- Derive the project version from the newest git tag (#839)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#840)
- Chore(deps)(deps): bump anyio from 4.12.1 to 4.14.2 (#841)
- Chore(deps)(deps): bump pandas in the python-dependencies group (#842)
- Chore(deps-dev)(deps-dev): bump the python-dependencies group with 2 updates (#843)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#850)
- Chore(deps)(deps): bump the github-actions group with 9 updates (#851)
- Chore(deps)(deps): bump the github-actions group with 7 updates (#852)
- Chore(deps)(deps): bump jquantstats (#853)
- Chore(deps)(deps): bump the github-actions group with 9 updates (#854)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#855)
- Chore(deps-dev)(deps-dev): bump pytest (#856)
- Update rhiza to v1.12.0 (#857)
- Chore(deps)(deps): bump the github-actions group with 5 updates (#859)
- Chore(deps)(deps): bump step-security/harden-runner (#860)
- Chore(deps)(deps): bump pandas (#858)
- Chore(deps-dev)(deps-dev): bump loguru (#861)
- Chore(deps)(deps): bump step-security/harden-runner (#862)
- Update rhiza to v1.14.0 (#864)
- Update rhiza to v1.14.2 (#865)
- Skip github.com blob links in the weekly link check (#866)
- Update rhiza to v1.14.3 (drop rhiza_sync) (#867)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#869)
- Chore(deps-dev)(deps-dev): bump marimo (#870)
- Release from release.yml on the tag, and drop rhiza_release.yml (#871)
- Chore(deps)(deps): bump docutils from 0.22.4 to 0.23.1 (#872)
- Update rhiza to v1.15.4 (#873)
- Match the main branch ruleset file to the live setting (#876)
- Delete the unused devcontainer startup script (#875)

### Other Changes
- Sync Rhiza template v0.19.3 → v0.19.4 (#768)
- Sync Rhiza template v0.19.4 → v0.19.6 (#771)
- Sync Rhiza template v0.19.6 → v0.19.9 (#774)
- Report coverage from the book, not coveralls (#799)
- Remove the lint dependency group (#802)
- Delete .clusterfuzzlite directory
- Delete rhiza_fuzzing.yml
- Delete .rhiza/history (#829)

## [1.5.3] - 2026-06-17

### Maintenance
- Update rhiza to v0.18.8 (#759)
- Chore(deps)(deps): bump the github-actions group with 8 updates (#760)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#761)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#764)
- Chore(deps)(deps): bump starlette from 1.0.1 to 1.3.1 (#765)
- Chore(deps)(deps): bump the github-actions group with 8 updates (#763)
- Add Rhiza Claude commands (/rhiza_quality, /rhiza_update) (#762)
- Chore(deps)(deps): bump python-multipart from 0.0.29 to 0.0.31 (#766)

### Other Changes
- Sync Rhiza template v0.18.8 → v0.19.3 (#767)
- Bump version 1.5.2 → 1.5.3

## [1.5.2] - 2026-06-04

### Bug Fixes
- Set minimum pytest>=7.0 to avoid legacy build failure in lowest-dep CI

### Dependencies
- *(deps)* Bump python-dotenv in /.rhiza/requirements (#738)

### Maintenance
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#737)
- Chore(deps)(deps): bump the python-dependencies group with 4 updates (#740)
- Chore(deps-dev)(deps-dev): bump marimo in the python-dependencies group (#741)
- Chore(deps)(deps): bump mako from 1.3.11 to 1.3.12 (#742)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#743)
- Chore(deps)(deps): bump the python-dependencies group with 4 updates (#744)
- Chore(deps)(deps): bump idna from 3.11 to 3.15 (#745)
- Chore(deps)(deps): bump pymdown-extensions from 10.21.2 to 10.21.3 (#746)
- Bump rhiza template to v0.11.0 (#747)
- Sync .github/workflows and .rhiza/tests from cvxrisk (#748)
- Update via rhiza (#749)
- Update rhiza to v0.15.2 (#751)
- Remove stale .rej files from rhiza template sync
- Bump rhiza to v0.15.3
- Update rhiza to v0.17.0 (#752)
- Update rhiza to v0.18.4 (#753)
- Chore(deps)(deps): bump the python-dependencies group with 5 updates (#755)
- Chore(deps)(deps): bump the github-actions group with 8 updates (#754)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#757)
- Chore(deps)(deps): bump the github-actions group with 8 updates (#756)
- Chore(deps)(deps): bump starlette from 0.52.1 to 1.0.1 (#758)

### Other Changes
- Bump version 1.5.1 → 1.5.2

## [1.5.1] - 2026-04-16

### Other Changes
- Include local.mk to enable local target and hook overrides
- Bump version 1.5.0 → 1.5.1

## [1.5.0] - 2026-04-16

### Maintenance
- Chore(deps-dev)(deps-dev): bump the python-dependencies group with 2 updates (#713)
- Chore(deps)(deps): bump astral-sh/setup-uv in the github-actions group (#712)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#715)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#718)
- Chore(deps)(deps): bump pygments from 2.19.2 to 2.20.0 (#726)
- Chore(deps)(deps): bump astral-sh/setup-uv (#724)
- Chore(deps)(deps): bump the python-dependencies group with 5 updates (#723)
- Chore(deps)(deps): bump the python-dependencies group with 2 updates (#727)
- Chore(deps)(deps): bump the python-dependencies group with 3 updates (#730)
- Chore(deps)(deps): bump docker/login-action in the github-actions group (#729)
- Chore(deps-dev)(deps-dev): bump marimo from 0.22.4 to 0.23.0 (#731)
- Chore(deps)(deps): bump the github-actions group with 2 updates (#733)
- Chore(deps)(deps): bump the python-dependencies group with 4 updates (#734)
- Sync rhiza templates to v0.9.5 (#735)

### Other Changes
- Update template branch to v0.8.16 (#721)
- Update template.yml
- Update jquantstats
- Update mkdocs.yml
- Remove custom ADR target and related configurations
- Bump version 1.4.6 → 1.5.0

## [1.4.6] - 2026-02-28

### Other Changes
- Update project version to 1.4.5
- Lock file
- Bump version 1.4.5 → 1.4.6

## [1.4.5] - 2026-02-28

### Bug Fixes
- Fixing path in notebooks
- Fixing path in notebooks
- Fixing the notebooks
- Fixing fmt
- Add real release.yml and prevent duplicate PyPI publishing

### Dependencies
- *(deps)* Update tschm/cradle action to v0.3.04 (#30)
- *(deps)* Lock file maintenance
- *(deps)* Update tschm/.config-templates action to v0.2.0
- *(deps)* Update tschm/cradle action to v0.3.06
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.7
- *(deps)* Lock file maintenance (#35)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.8 (#36)
- *(deps)* Update actions/checkout action to v5
- *(deps)* Update actions/download-artifact action to v5
- *(deps)* Update pre-commit hook pre-commit/pre-commit-hooks to v6
- *(deps)* Update pre-commit hook crate-ci/typos to v1.35.3
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.9
- *(deps)* Lock file maintenance
- *(deps)* Lock file maintenance (#615)
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.13 (#616)
- *(deps)* Update mcr.microsoft.com/devcontainers/python docker tag to v3.14
- *(deps)* Update jebel-quant/sync_template action to v0.4.2 (#617)
- *(deps)* Lock file maintenance (#621)
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.14 (#623)
- *(deps)* Update softprops/action-gh-release action to v2.5.0
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.14.7
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.16 (#626)
- *(deps)* Lock file maintenance
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.14.8
- *(deps)* Lock file maintenance (#635)
- *(deps)* Lock file maintenance (#637)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.36.0 (#638)
- *(deps)* Lock file maintenance (#639)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.14.10 (#640)
- *(deps)* Lock file maintenance (#641)
- *(deps)* Update dependency astral-sh/uv to v0.9.20 (#643)
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.20 (#644)
- *(deps)* Lock file maintenance (#647)
- *(deps)* Lock file maintenance (#649)
- *(deps)* Lock file maintenance (#651)
- *(deps)* Update dependency astral-sh/uv to v0.9.26 (#655)
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.26 (#656)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.14.13 (#657)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.36.1 (#661)
- *(deps)* Update dependency astral-sh/uv to v0.9.27 (#662)
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.27 (#663)
- *(deps)* Lock file maintenance (#664)
- *(deps)* Update pre-commit hook abravalheri/validate-pyproject to v0.25 (#667)
- *(deps)* Update github/codeql-action action to v4.32.1 (#666)
- *(deps)* Lock file maintenance (#668)
- *(deps)* Update ghcr.io/astral-sh/uv docker tag to v0.9.30 (#672)
- *(deps)* Update github/codeql-action action to v4.32.2 (#673)
- *(deps)* Update astral-sh/setup-uv action to v7.3.0 (#674)
- *(deps)* Update dependency astral-sh/uv to v0.10.0 (#675)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.15.0 (#677)
- *(deps)* Lock file maintenance (#678)
- *(deps)* Update dependency astral-sh/uv to v0.10.3 (#681)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.36.2 (#683)
- *(deps)* Update pre-commit hook rhysd/actionlint to v1.7.11 (#684)
- *(deps)* Update pre-commit hook astral-sh/uv-pre-commit to v0.10.3 (#682)
- *(deps)* Update actions/download-artifact action to v7 (#686)
- *(deps)* Update dependency jebel-quant/rhiza to v0.8.0 (#685)
- *(deps)* Update dependency astral-sh/uv to v0.10.4 (#687)
- *(deps)* Update pre-commit hook astral-sh/uv-pre-commit to v0.10.4 (#688)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.36.2 (#689)
- *(deps)* Update actions/download-artifact action to v7 (#690)
- *(deps)* Update github/codeql-action action to v4.32.4 (#691)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.15.2 (#692)
- *(deps)* Lock file maintenance (#693)
- *(deps)* Update dependency astral-sh/uv to v0.10.5 (#696)
- *(deps)* Update dependency jebel-quant/rhiza to v0.8.3 (#697)
- *(deps)* Update dependency astral-sh/uv to v0.10.6 (#698)
- *(deps)* Update pre-commit hook astral-sh/uv-pre-commit to v0.10.6 (#699)
- *(deps)* Update pre-commit hook pycqa/bandit to v1.9.4 (#700)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.15.4 (#701)
- *(deps)* Update actions/attest-build-provenance action to v4 (#702)
- *(deps)* Update dependency astral-sh/uv to v0.10.7 (#703)
- *(deps)* Update actions/attest-sbom action to v4 (#706)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.37.0 (#705)
- *(deps)* Update github artifact actions (#707)
- *(deps)* Update astral-sh/setup-uv action to v7.3.1 (#710)
- *(deps)* Update dependency jebel-quant/rhiza to v0.8.5 (#711)

### Maintenance
- Sync config files from .config-templates
- Sync config files from .config-templates
- Sync config files from .config-templates
- Sync config files from .config-templates
- Sync template files (#65)
- Sync template files
- Sync template files (#611)
- Sync template from tschm/.config-templates@main (#613)
- Sync template files
- Sync template files
- Sync template from jebel-quant/rhiza@main (#636)
- Chore(deps)(deps): bump actions/checkout from 4 to 6 (#646)
- Sync with rhiza (#648)
- Update via rhiza (#650)
- Sync with rhiza (#659)
- Chore(deps-dev)(deps-dev): bump marimo in the python-dependencies group (#660)
- Sync with rhiza (#665)
- Chore(deps)(deps): bump jquantstats in the python-dependencies group (#695)

### Other Changes
- Merge pull request #599 from tschm/main
- Merge pull request #34 from tschm/renovate/lock-file-maintenance
- Merge pull request #33 from tschm/renovate/tschm-.config-templates-0.x
- Merge pull request #32 from tschm/renovate/tschm-cradle-0.x
- Merge pull request #31 from tschm/renovate/astral-sh-ruff-pre-commit-0.x
- Merge pull request #600 from tschm/main
- Update sync.yml
- Merge pull request #39 from tschm/renovate/actions-checkout-5.x
- Merge pull request #41 from tschm/renovate/major-github-artifact-actions
- Merge pull request #42 from tschm/renovate/pre-commit-pre-commit-hooks-6.x
- Merge pull request #37 from tschm/renovate/crate-ci-typos-1.x
- Merge pull request #601 from tschm/main
- Merge branch 'main' into sync/update-configs
- Delete .env
- Moving tests out
- Remove python-dotenv
- Remove test_env
- Update test_docs.py
- Delete src/tests directory
- Merge pull request #43 from tschm/sync/update-configs
- Remove old book traces
- Merge pull request #45 from tschm/remove_book_traces
- Merge pull request #47 from tschm/46-fix-the-path-issue
- Merge pull request #603 from tschm/main
- Merge pull request #48 from tschm/renovate/astral-sh-ruff-pre-commit-0.x
- Merge pull request #49 from tschm/renovate/lock-file-maintenance
- Merge pull request #604 from tschm/main
- Update README.md
- Merge pull request #605 from cvxgrp/sync/update-configs
- Merge pull request #606 from cvxgrp/sync/update-configs
- Delete .github/taskfiles directory
- Delete .github/CONTRIBUTING.md
- Delete .github/CODE_OF_CONDUCT.md
- Merge pull request #607 from cvxgrp/sync/update-configs
- Create template file for GitHub repository
- Refactor sync workflow to use jebel-quant action
- Add GitHub template YAML file
- Change token from GITHUB_TOKEN to PAT_TOKEN
- Merge pull request #608 from tschm/main
- Merge pull request #609 from cvxgrp/template-updates
- Prepare for 3.14 (#610)
- Update from tschm (#614)
- Merge branch 'main' into renovate/mcr.microsoft.com-devcontainers-python-3.x
- Merge pull request #619 from cvxgrp/template-updates
- Merge branch 'main' into renovate/mcr.microsoft.com-devcontainers-python-3.x
- Merge pull request #618 from cvxgrp/renovate/mcr.microsoft.com-devcontainers-python-3.x
- Delete taskfiles directory
- Delete Taskfile.yml
- Delete tests/test_taskfile.py
- Merge pull request #620 from cvxgrp/tasks
- Remove copyright
- Move to cvx/simulator
- Fmt
- Update template.yml
- Remove docker flow
- Merge pull request #625 from cvxgrp/renovate/softprops-action-gh-release-2.x
- Merge pull request #624 from cvxgrp/renovate/astral-sh-ruff-pre-commit-0.x
- Add pytest.ini to template.yml
- Delete tests/test_makefile.py
- Delete tests/test_readme.py
- Merge pull request #628 from cvxgrp/renovate/lock-file-maintenance
- Merge pull request #627 from cvxgrp/renovate/astral-sh-ruff-pre-commit-0.x
- Merge pull request #629 from cvxgrp/template-updates
- Update template.yml
- Update LICENSE
- Update template.yml to use list format for include
- Rhiza
- Delete tests/test_rhiza/test_sync_script.py
- Delete .github/scripts/sync.sh
- Rhiza
- Rhiza
- Add CodeQL analysis workflow configuration
- Materialize
- Renovate.json
- Remove dependabot
- Missing .rhiza.env
- Missing plotly dependency
- Update pyproject.toml
- Rhiza sync
- Delete .rhiza.env
- Configure deptry package_module_name_map to suppress assumption warnings (#654)
- Delete tests/test_rhiza directory (#671)
- Update template.yml to include and exclude files (#670)
- Update template.yml to modify included templates
- Update template repository and branch version (#680)
- Sync
- Delete .github/workflows/structure.yml (#709)

## [1.4.4] - 2025-07-22

### Dependencies
- *(deps)* Update pre-commit hook crate-ci/typos to v1.33.1
- *(deps)* Update tschm/cradle action to v0.1.72
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.13
- *(deps)* Lock file maintenance (#5)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.0 (#6)
- *(deps)* Lock file maintenance (#7)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.33.1 (#8)
- *(deps)* Lock file maintenance (#9)
- *(deps)* Update jebel-quant/marimushka action to v0.1.2 (#10)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.1 (#11)
- *(deps)* Lock file maintenance
- *(deps)* Update pre-commit hook crate-ci/typos to v1.34.0
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.33.2
- *(deps)* Update jebel-quant/marimushka action to v0.1.3 (#12)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.2
- *(deps)* Lock file maintenance (#18)
- *(deps)* Update tschm/cradle action to v0.1.80
- *(deps)* Update jebel-quant/marimushka action to v0.1.4
- *(deps)* Lock file maintenance
- *(deps)* Update tschm/cradle action to v0.2.1
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.3 (#22)
- *(deps)* Update tschm/cradle action to v0.3.01 (#23)
- *(deps)* Lock file maintenance (#24)

### Maintenance
- Sync config files from .config-templates

### Other Changes
- Merge pull request #3 from tschm/renovate/crate-ci-typos-1.x
- Merge pull request #2 from tschm/renovate/tschm-cradle-0.x
- Merge pull request #1 from tschm/renovate/astral-sh-ruff-pre-commit-0.x
- Merge pull request #592 from tschm/main
- Update book.yml
- Merge pull request #593 from tschm/main
- Update book.yml
- Merge pull request #17 from tschm/renovate/lock-file-maintenance
- Merge pull request #16 from tschm/renovate/crate-ci-typos-1.x
- Merge pull request #14 from tschm/renovate/python-jsonschema-check-jsonschema-0.x
- Merge pull request #13 from tschm/renovate/astral-sh-ruff-pre-commit-0.x
- Update ci.yml
- Merge pull request #15 from tschm/renovate/tschm-cradle-0.x
- Update book.yml
- Update book.yml
- Fmt
- Merge pull request #19 from tschm/renovate/jebel-quant-marimushka-0.x
- Merge pull request #21 from tschm/renovate/lock-file-maintenance
- Merge pull request #20 from tschm/renovate/tschm-cradle-0.x
- Merge pull request #595 from tschm/main
- Python-dotenv and python 3.11
- Makefile
- Linting
- Merge pull request #27 from tschm/26-support-python-311
- Sync job
- Merge pull request #28 from tschm/25-towards-sync
- Merge pull request #29 from tschm/sync/update-configs
- Merge pull request #598 from tschm/main

## [1.4.3] - 2025-06-10

### Other Changes
- Release broken?

## [1.4.2] - 2025-06-10

### Other Changes
- Release permissions

## [1.4.1] - 2025-06-09

### Bug Fixes
- Fixing notebooks (#591)

## [1.4.0] - 2025-06-09

### Other Changes
- Refactor marimo notebook export to use cradle action
- Comment out unused `contents: read` permissions
- Potential fix for code scanning alert no. 15: Workflow does not contain permissions (#589)
- Move to cvxsimulator (#588)

## [1.3.16] - 2025-06-07

### Maintenance
- Test coverage
- Test coverage
- Test coverage

### Other Changes
- Release job

## [1.3.15] - 2025-06-07

### Bug Fixes
- Fix notebooks (#582)

### Other Changes
- Potential fix for code scanning alert no. 14: Workflow does not contain permissions (#565)
- Potential fix for code scanning alert no. 12: Workflow does not contain permissions (#564)
- Update book.yml (#566)
- 567 move to cradle (#568)
- 569 fixing notebooks (#570)
- Comments
- Remove marimo document
- Ignore __marimo__
- Ignore __marimo__
- 571 move to polars (#572)
- Remove drawdown and high-water (#574)
- 575 testing with polars (#576)
- Test polars (#577)
- Test polars (#578)
- Check with ty
- Check with ty (#579)
- Micro (#580)
- 583 load with polars (#584)
- Ruff (#585)

## [1.3.14] - 2025-05-31

### Other Changes
- Towards wasm compatibility

## [1.3.13] - 2025-05-29

### Dependencies
- *(deps)* Update pre-commit hook asottile/pyupgrade to v3.20.0 (#557)
- *(deps)* Lock file maintenance (#559)

### Other Changes
- Emojis in README (#558)
- Potential fix for code scanning alert no. 13: Workflow does not contain permissions (#560)
- Potential fix for code scanning alert no. 11: Workflow does not contain permissions (#561)
- Version (#562)

## [1.3.12] - 2025-05-23

### Dependencies
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.10 (#549)
- *(deps)* Lock file maintenance (#550)
- *(deps)* Update pre-commit hook crate-ci/typos to v1.32.0 (#551)
- *(deps)* Update pre-commit hook igorshubovych/markdownlint-cli to v0.45.0 (#552)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.11 (#553)

### Other Changes
- Update __init__.py (#556)
- 554 update jquantstats (#555)

## [1.3.11] - 2025-05-18

### Dependencies
- *(deps)* Lock file maintenance (#535)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.3 (#536)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.4 (#537)
- *(deps)* Lock file maintenance (#538)
- *(deps)* Lock file maintenance (#540)
- *(deps)* Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.5 (#539)
- *(deps)* Lock file maintenance (#542)
- *(deps)* Update pre-commit hook python-jsonschema/check-jsonschema to v0.33.0 (#543)

### Maintenance
- *(config)* Migrate config .github/renovate.json (#541)

### Other Changes
- Update renovate.json (#534)
- Update renovate.json
- Update README.md
- Update month.py (#544)
- Update metric.py (#545)
- Update Makefile
- Update Makefile
- Makefile installing all extras
- Install polars and jquantstats (#548)
- Update README.md

## [1.3.10] - 2025-04-01

### Other Changes
- Lock file maintenance (#514)
- Update cvxgrp/.github action to v2.2.5 (#515)
- Lock file maintenance (#516)
- Lock file maintenance (#517)
- Update pre-commit hooks (#518)
- Lock file maintenance (#519)
- Update cvxgrp/.github action to v2.2.6 (#520)
- Update pre-commit hooks (#521)
- Lock file maintenance (#522)
- Update cvxgrp/.github action to v2.2.7 (#523)
- Lock file maintenance (#524)
- Lock file maintenance (#525)
- Lock file maintenance (#526)
- Update cvxgrp/.github action to v2.2.8 (#527)
- Lock file maintenance (#528)
- Lock file maintenance (#529)
- Lock file maintenance (#530)
- Update pre-commit hooks (#531)
- Update pyproject.toml (#532)
- Update pre-commit hook crate-ci/typos to v1.31.1 (#533)

## [1.3.9] - 2025-02-20

### Other Changes
- Add renovate.json (#466)
- Delete .python-version
- Rename renovate.json to .github/renovate.json
- Update release.yml
- Delete .python-version (#471)
- Update mcr.microsoft.com/devcontainers/python Docker tag to v3.13 (#467)
- Update pre-commit.yml (#470)
- Delete .github/dependabot.yml
- Update cvxgrp/.github action to v2.0.13 (#474)
- Update renovate.json
- Update pre-commit hook crate-ci/typos to v1 (#476)
- Update pre-commit hooks (#475)
- Release only by dispatch
- Update .pre-commit-config.yaml (#477)
- Update cvxgrp/.github action to v2.0.16 (#478)
- Update cvxgrp/.github action to v2.0.17 (#479)
- Update ci.yml (#481)
- Update pre-commit.yml (#482)
- Update book.yml (#480)
- Update release.yml (#483)
- Update pre-commit.yml (#484)
- Update pre-commit.yml (#488)
- Update release.yml (#490)
- Update book.yml (#489)
- Lock file maintenance (#491)
- Introduce Makefile (#492)
- Update cvxgrp/.github action to v2.1.1 (#485)
- Update release.yml (#493)
- Update cvxgrp/.github action to v2.1.2 (#494)
- Update pre-commit.yml (#496)
- Update release.yml (#497)
- Update ci.yml (#498)
- Update book.yml (#499)
- Update cvxgrp/.github action to v2.2.1 (#495)
- Lock file maintenance (#500)
- Update cvxgrp/.github action to v2.2.3 (#501)
- Update ci.yml (#502)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.9.5 (#503)
- Lock file maintenance (#504)
- Lock file maintenance (#505)
- Update cvxgrp/.github action to v2.2.4 (#506)
- Update pre-commit hooks (#508)
- Lock file maintenance (#509)
- Update README.md
- Update ci.yml (#507)
- Update pre-commit hooks (#510)
- 511 move to src structure (#512)

## [1.3.8] - 2025-01-30

### Other Changes
- Update book.yml (#465)

## [1.3.7] - 2025-01-30

### Other Changes
- Bump cvxgrp/.github from 2.0.11 to 2.0.12 (#464)

## [1.3.6] - 2025-01-29

### Other Changes
- Update release.yml
- Rename CODE_OF_CONDUCT.md to .github/CODE_OF_CONDUCT.md
- Rename CONTRIBUTING.md to .github/CONTRIBUTING.md

## [1.3.5] - 2025-01-29

### Other Changes
- Bump cvxgrp/.github from 2.0.9 to 2.0.11 (#463)

## [1.3.4] - 2025-01-28

### Other Changes
- Bump cvxgrp/.github from 2.0.8 to 2.0.9 (#462)

## [1.3.3] - 2025-01-28

### Other Changes
- Update release.yml
- Fmt
- Update book.yml
- Bump cvxgrp/.github from 2.0.6 to 2.0.8 (#458)
- [pre-commit.ci] pre-commit autoupdate (#459)
- Release following push to main (#461)

## [1.3.2] - 2025-01-21

### Other Changes
- Simplified book
- Update ci.yml
- Update book.yml (#444)
- Update pre-commit.yml (#445)
- Update release.yml (#446)
- Update dependabot.yml
- Update .pre-commit-config.yaml (#447)
- Update startup.sh
- Fmt
- Fmt
- Typos
- More devcontainer (#449)
- Explicit workflow version 2.0.0
- Testing GitHub (#450)
- Bump cvxgrp/.github from 2.0.0 to 2.0.1 (#451)
- Update pre-commit.yml
- Bump cvxgrp/.github from 2.0.1 to 2.0.3 (#452)
- [pre-commit.ci] pre-commit autoupdate (#453)
- Update .pre-commit-config.yaml
- Update marimo.md (#454)
- Bump cvxgrp/.github from 2.0.3 to 2.0.5 (#455)
- Bump cvxgrp/.github from 2.0.5 to 2.0.6 (#456)
- [pre-commit.ci] pre-commit autoupdate (#457)

## [1.3.1] - 2024-12-17

### Other Changes
- 440 update devcontainer (#442)
- 440 update devcontainer (#443)
- Link to repo in project.urls

## [1.3.0] - 2024-12-07

### Other Changes
- Bump ipython from 8.29.0 to 8.30.0 (#433)
- Tschm patch 1 (#434)
- Towards uv and marimo (#436)
- Marimo file (#437)
- Towards uv and marimo (#438)
- Towards uv and marimo
- Pdoc
- Startup installing uv (#441)

## [1.2.1] - 2024-11-23

### Other Changes
- Bump tornado from 6.4.1 to 6.4.2 (#432)

## [1.2.0] - 2024-11-13

### Other Changes
- Bump cvxpy-base from 1.5.3 to 1.6.0 (#430)
- Update ci.yml (#431)

## [1.1.1] - 2024-11-09

### Other Changes
- Update test_grid.py (#426)
- Address log warnings
- Sharpe for constant series (#428)

## [1.1.0] - 2024-11-07

### Other Changes
- 424 update sharpe ratio (#425)

## [1.0.2] - 2024-11-06

### Other Changes
- Bring in deptry (#420)
- Bump pytest-cov from 5.0.0 to 6.0.0 (#421)
- Remove jsonschema (#423)

## [1.0.1] - 2024-10-26

### Other Changes
- Bump pre-commit from 4.0.0 to 4.0.1 (#416)
- Update pyproject.toml (#419)

## [1.0.0] - 2024-10-07

### Other Changes
- Bump ipykernel from 6.29.4 to 6.29.5 (#397)
- Bump certifi from 2024.2.2 to 2024.7.4 (#398)
- Bump zipp from 3.18.1 to 3.19.1 (#400)
- Bump jsonschema from 4.22.0 to 4.23.0 (#399)
- Bump setuptools from 69.5.1 to 70.0.0 (#401)
- Bump pytest from 8.2.2 to 8.3.1 (#403)
- Bump pyarrow from 16.1.0 to 17.0.0 (#402)
- Bump numpy from 2.0.0 to 2.0.1 (#404)
- Bump plotly from 5.22.0 to 5.23.0 (#405)
- Bump pytest from 8.3.1 to 8.3.2 (#406)
- Bump pre-commit from 3.7.1 to 3.8.0 (#407)
- Bump cvxpy-base from 1.5.2 to 1.5.3 (#408)
- Bump numpy from 2.0.1 to 2.0.2 (#410)
- Bump plotly from 5.23.0 to 5.24.0 (#411)
- Bump pytest from 8.3.2 to 8.3.3 (#412)
- Bump plotly from 5.24.0 to 5.24.1 (#413)
- Bump pandas from 2.2.2 to 2.2.3 (#414)
- Bump pre-commit from 3.8.0 to 4.0.0 (#415)

## [0.9.19] - 2024-06-25

### Other Changes
- Update dependabot.yml
- Bump pre-commit from 3.7.0 to 3.7.1 (#381)
- Bump cvxpy-base from 1.5.0 to 1.5.1 (#380)
- Bump pyarrow from 16.0.0 to 16.1.0 (#382)
- --- (#384)
- Bump pytest from 8.2.0 to 8.2.1 (#383)
- --- (#385)
- Bump pytest from 8.2.1 to 8.2.2 (#387)
- Bump clarabel from 0.8.1 to 0.9.0 (#386)
- Bump tornado from 6.4 to 6.4.1 (#388)
- Update basic.yml (#389)
- Update book.yml (#390)
- Bump fastjsonschema from 2.19.1 to 2.20.0 (#393)
- Bump urllib3 from 2.2.1 to 2.2.2 (#394)
- Bump cvxpy-base from 1.5.1 to 1.5.2 (#395)
- Bump numpy from 1.26.4 to 2.0.0 (#392)
- Update ci.yml (#396)

## [0.9.18] - 2024-05-09

### Other Changes
- Initial_cash -> initial_aum (#363)
- Bump pytest from 8.0.2 to 8.1.1 (#368)
- Bump pytest-cov from 4.1.0 to 5.0.0 (#369)
- Bump pre-commit from 3.6.2 to 3.7.0 (#365)
- Bump pyarrow from 15.0.0 to 15.0.2 (#367)
- Bump plotly from 5.19.0 to 5.20.0 (#366)
- Bump pillow from 10.2.0 to 10.3.0 (#370)
- Bump idna from 3.6 to 3.7 (#371)
- Bump cvxpy from 1.4.2 to 1.4.3 (#376)
- Bump pandas from 2.2.1 to 2.2.2 (#375)
- Bump plotly from 5.20.0 to 5.21.0 (#374)
- Ipykernel and revisit devcontainer
- Updates (#377)
- Update startup.sh
- Update devcontainer.json
- 378 nbformat issue (#379)

## [0.9.17] - 2024-03-19

### Other Changes
- Bump pre-commit from 3.6.1 to 3.6.2 (#360)
- Bump pytest from 8.0.0 to 8.0.2 (#359)
- Bump pandas from 2.2.0 to 2.2.1 (#357)
- Bump plotly from 5.18.0 to 5.19.0 (#358)
- Update pyproject.toml
- Update README.md
- Update README.md (#361)

## [0.9.16] - 2024-02-26

### Other Changes
- 355 two digits for sharpe ratio (#356)

## [0.9.15] - 2024-02-25

### Other Changes
- Update README.md
- Delete shifter (#353)
- 348 shift weights (#351)

## [0.9.14] - 2024-02-18

### Other Changes
- Bump pytest from 7.4.4 to 8.0.0 (#333)
- Pyarrow (#337)
- Notebooks (#338)
- Update basic.yml (#339)
- New portfolio.png (#341)
- Add files via upload (#342)
- Update README.md
- Add files via upload
- Update README.md
- Delete new_portfolio.png
- Delete portfolio.png
- Rename newplot-4.png to newplot.png (#343)
- Updated notebooks (#345)
- Update dependabot.yml (#346)
- Update dependabot.yml (#347)
- Shift portfolio in sep module to avoid cyclic dependency (#349)

## [0.9.13] - 2024-01-23

### Other Changes
- 331 simple sharpe ratio in portfolio (#332)

## [0.9.12] - 2024-01-22

### Bug Fixes
- Fix pandas to at least 2.2.0 (#330)

## [0.9.11] - 2024-01-15

### Other Changes
- Backtest (#328)

## [0.9.10] - 2024-01-15

### Other Changes
- Update README.md
- Update README.md
- Update basic.yml
- 323 aggregate daily returns and rename them (#324)
- Table (#326)

## [0.9.9] - 2024-01-14

### Other Changes
- 318 remove quantstats (#319)
- With quantstats (#321)

## [0.9.8] - 2024-01-14

### Maintenance
- Test new snapshot (#313)

### Other Changes
- 316 remove matplotlib and seaborn (#317)

## [0.9.7] - 2024-01-14

### Other Changes
- README without reporting coverage (#311)

## [0.9.6] - 2024-01-14

### Other Changes
- 307 move quantstats in (#308)

## [0.9.5] - 2024-01-13

### Other Changes
- Relative turnover in portfolio class (#304)
- Benchmark in snapshot (#306)

## [0.9.4] - 2024-01-08

### Other Changes
- 1/n extended
- Merge pull request #283 from cvxgrp/282-more-cvxpy-in-the-1n-example
- Quantstats as folder
- IPython dependency
- Add files via upload
- Rename report-2.html to report.html
- Remove matplotlib?
- Yfinance
- Matplotlib and seaborn
- Remove boilerplate
- Cleaning setup.py
- Notebooks
- Merge pull request #285 from cvxgrp/284-bring-in-zip-file-of-quantstats
- Update setup.py
- Update setup.py
- Update setup.py
- Update setup.py
- Fmt
- Remove the vanilla LICENSE file
- Remove the vanilla LICENSE file
- Remove the vanilla LICENSE file
- Remove the vanilla LICENSE file
- Remove the vanilla LICENSE file
- MANIFEST.in
- Remove the vanilla LICENSE file
- Remove the vanilla LICENSE file
- Remove the vanilla LICENSE file
- Merge pull request #287 from cvxgrp/286-revisit-quantstats-structure
- Update pyproject.toml (#288)
- Delete quantstats-main/.gitignore (#289)
- Update requirements.txt (#290)
- Update setup.py (#291)
- 292 move the template up (#293)
- Delete tests/resources/report.html
- Create comments.txt (#294)
- 295 revisit docstrings and create pdoc (#296)
- Update requirements.txt (#297)
- Update api.md (#298)
- Corrected notebook (#301)

## [0.9.3] - 2024-01-06

### Other Changes
- 1/n portfolios
- Merge pull request #281 from cvxgrp/280-make-1n-notebook

## [0.9.2] - 2024-01-02

### Maintenance
- Testing

### Other Changes
- Reference test
- Reference test
- Merge pull request #271 from cvxgrp/270-reference-example
- Shortening data for state test
- Cleaning conftest
- Cleaning conftest
- Revisit state
- State testing
- Merge pull request #273 from cvxgrp/272-revisit-tests
- Bump pytest from 7.4.3 to 7.4.4
- Merge pull request #275 from cvxgrp/dependabot/pip/pytest-7.4.4
- Exposed state
- Merge pull request #277 from cvxgrp/276-expose-state
- Update tinycta
- Merge pull request #279 from cvxgrp/278-no-upper-limit-on-python

## [0.9.01] - 2023-12-20

### Bug Fixes
- Fixing tests
- Fixing notebooks

### Other Changes
- Aum series
- Remove equities
- Introducing _state module
- Introducing _state module
- Cleaning
- Cleaning
- Cleaning
- Slick import
- Merge pull request #265 from cvxgrp/264-update-cash-in-equitybuilder
- Naming a series
- Naming a series
- Naming series
- README link
- Update Makefile
- Update pyproject.toml
- Update pyproject.toml
- Lock file
- Merge pull request #269 from cvxgrp/267-add-name-to-nav-series

## [0.8.18] - 2023-12-19

### Bug Fixes
- Fixing builder

### Maintenance
- Testing experiments

### Other Changes
- Tinycta
- Data for test for talk
- Experiment 5
- Merge pull request #259 from cvxgrp/258-make-tinycta-a-dev-dependency
- Experiment 5
- Merge pull request #260 from cvxgrp/258-make-tinycta-a-dev-dependency
- Remove Futures state
- Downbuilding state
- Update state.py
- Assets coming and going
- Cleaning builder
- Cleaning tests
- Cleaning tests
- Merge pull request #263 from cvxgrp/262-futures-on-subgrid

## [0.8.17] - 2023-12-17

### Other Changes
- Towards mask
- Towards mask
- Merge pull request #257 from cvxgrp/256-establish-mask-in-state

## [0.8.16] - 2023-12-17

### Maintenance
- Test from cashpos

### Other Changes
- Merge pull request #255 from cvxgrp/254-from-cashpos-matrix

## [0.8.15] - 2023-12-16

### Maintenance
- Test_cta

### Other Changes
- Move interpolation to utils
- Move interpolation to utils
- Merge pull request #253 from cvxgrp/252-bring-in-month

## [0.8.14] - 2023-12-16

### Maintenance
- Test against 3.12
- Testing equity
- Testing equity

### Other Changes
- Update pyproject.toml
- Without mock
- Merge pull request #245 from cvxgrp/no_mock
- Update supporting 3.12
- Futures and stocks
- Cashflow
- Coverage issue
- Abstract portfolio class
- Abstract portfolio class
- Towards futures
- Merge pull request #249 from cvxgrp/246-documentation-sprint
- Moving to Builder rather than builder
- Abstract portfolio class
- Pairs
- More tests
- More tests
- More tests
- Nav series for tests
- _abc
- No kw_only
- Notebooks update
- README
- Merge pull request #251 from cvxgrp/250-fix-notebooks

## [0.8.13] - 2023-12-13

### Maintenance
- Build with timeseries data

### Other Changes
- Timeseries
- Coverage issue
- Merge pull request #243 from cvxgrp/242-trading-cost-model-for-markowitz-test
- Remove trading costs from state
- Remove trading costs from state
- Remove trading costs from state
- Remove trading costs from state
- Merge pull request #244 from cvxgrp/242-trading-cost-model-for-markowitz-test

## [0.8.12] - 2023-12-10

### Bug Fixes
- Fixing tests

### Maintenance
- Test data from markowitz reference
- Test data from markowitz reference
- Testing markowitz
- Test data from markowitz reference
- Test data from markowitz reference
- Build down Portfolio
- Test data from markowitz reference

### Other Changes
- Notebooks
- Merge pull request #233 from cvxgrp/231-organisation-notebooks
- Riskfree rate
- Riskfree rate
- Riskfree rate
- Riskfree rate
- Merge pull request #235 from cvxgrp/234-experiment-with-interest-rate
- Shorting fee
- Borrow rate test
- Merge pull request #237 from cvxgrp/236-interest-on-short-position
- Merge pull request #239 from cvxgrp/238-make-quantities-like-cashpl-observable
- Union
- Union
- Union
- Union
- Union
- Merge pull request #241 from cvxgrp/240-enhance-builder

## [0.8.11] - 2023-12-03

### Other Changes
- Update index.md
- Notebooks
- Notebook
- Merge pull request #232 from cvxgrp/231-organisation-notebooks

## [0.8.10] - 2023-12-03

### Other Changes
- Update README.md

## [0.8.9] - 2023-12-03

### Other Changes
- Remove time as argument for set_weights etc
- Remove time as argument for set_weights etc
- More testing
- Notebook corrections
- Merge pull request #230 from cvxgrp/229-expose-position-and-cashposition-in-state

## [0.8.8] - 2023-12-01

### Maintenance
- Testing a complete case

### Other Changes
- Less pandas
- Valid and intervals
- Notebook cleaning
- Merge pull request #228 from cvxgrp/227-add-valid

## [0.8.7] - 2023-12-01

### Other Changes
- Little cash bug
- Merge pull request #226 from cvxgrp/225-fix-portfolio-weight-issue

## [0.8.6] - 2023-12-01

### Other Changes
- Update README.md

## [0.8.5rc1] - 2023-12-01

### Other Changes
- Less pandas
- Less pandas
- Notebooks
- Merge pull request #224 from cvxgrp/223-give-assets-and-data-instead-of-pandas-series

## [0.8.5] - 2023-12-01

### Other Changes
- Interpolate
- Interpolate
- Merge pull request #222 from cvxgrp/221-interpolate-inner-points

## [0.8.4] - 2023-11-29

### Other Changes
- Assets in state
- Updates in notebooks
- State.assets
- Remove pandas stubs
- One asset fading out
- Fmt
- Merge pull request #214 from cvxgrp/213-state-asset
- Bump ipython from 8.18.0 to 8.18.1
- Merge pull request #216 from cvxgrp/dependabot/pip/ipython-8.18.1
- Assets coming and going
- Adding and removing assets
- Adding and removing assets
- Fmt
- State with trade
- Merge pull request #217 from cvxgrp/215-iterate-through-extra-data
- Cleaning boxing
- Delete test resources
- Delete test resources
- Merge pull request #219 from cvxgrp/218-delete-boxing

## [0.8.3] - 2023-11-26

### Other Changes
- NaNs in prices
- Merge pull request #210 from cvxgrp/209-nan-policy
- Update test_builder.py
- Update test_builder.py
- Fmt
- Merge pull request #212 from cvxgrp/tschm-patch-22

## [0.8.2] - 2023-11-20

### Other Changes
- Coverage

## [0.8.1] - 2023-11-20

### Other Changes
- State.volume
- Merge pull request #208 from cvxgrp/207-getattr-for-state

## [0.8.0] - 2023-11-20

### Other Changes
- Coverage
- Merge pull request #205 from cvxgrp/main
- Merge pull request #206 from cvxgrp/203-address-nans

## [0.7.9] - 2023-11-20

### Other Changes
- Input_data test
- Merge pull request #202 from cvxgrp/201-inputdata-in-state
- Input data
- Fmt
- Input data
- Merge pull request #204 from cvxgrp/203-address-nans

## [0.7.8] - 2023-11-16

### Maintenance
- Builder with input_data

### Other Changes
- Polars
- Merge pull request #199 from cvxgrp/198-feed-in-timeseries-data

## [0.7.7] - 2023-11-16

### Maintenance
- Test comments
- Builder with parameter

### Other Changes
- Fmt
- Deactivate precommit poetry hooks
- Bump pytest from 7.4.1 to 7.4.2
- Merge pull request #175 from cvxgrp/dependabot/pip/pytest-7.4.2
- Update README.md
- Conduct
- Make boil
- Bump loguru from 0.7.1 to 0.7.2
- Merge pull request #178 from cvxgrp/dependabot/pip/loguru-0.7.2
- Bump plotly from 5.16.1 to 5.17.0
- Merge pull request #177 from cvxgrp/dependabot/pip/plotly-5.17.0
- Bump numpy from 1.25.2 to 1.26.0
- Merge pull request #176 from cvxgrp/dependabot/pip/numpy-1.26.0
- Update Makefile
- Book?
- Bump yfinance from 0.2.28 to 0.2.30
- Merge pull request #179 from cvxgrp/dependabot/pip/yfinance-0.2.30
- Bump pandas from 2.1.0 to 2.1.1
- Merge pull request #180 from cvxgrp/dependabot/pip/pandas-2.1.1
- Update conf.py
- Update conf.py
- Simplify book construction
- Bump pandas-stubs from 2.0.3.230814 to 2.1.1.230928
- Merge pull request #182 from cvxgrp/dependabot/pip/pandas-stubs-2.1.1.230928
- Bump urllib3 from 2.0.4 to 2.0.6
- Merge pull request #183 from cvxgrp/dependabot/pip/urllib3-2.0.6
- Bump pillow from 10.0.0 to 10.0.1
- Merge pull request #184 from cvxgrp/dependabot/pip/pillow-10.0.1
- Bump ipython from 8.15.0 to 8.16.1
- Merge pull request #181 from cvxgrp/dependabot/pip/ipython-8.16.1
- Bump yfinance from 0.2.30 to 0.2.31
- Merge pull request #185 from cvxgrp/dependabot/pip/yfinance-0.2.31
- Bump cvxpy from 1.3.2 to 1.4.1
- Merge pull request #187 from cvxgrp/dependabot/pip/cvxpy-1.4.1
- Bump numpy from 1.26.0 to 1.26.1
- Merge pull request #186 from cvxgrp/dependabot/pip/numpy-1.26.1
- Bump urllib3 from 2.0.6 to 2.0.7
- Merge pull request #188 from cvxgrp/dependabot/pip/urllib3-2.0.7
- Bump plotly from 5.17.0 to 5.18.0
- Merge pull request #191 from cvxgrp/dependabot/pip/plotly-5.18.0
- Bump ipython from 8.16.1 to 8.17.1
- Merge pull request #189 from cvxgrp/dependabot/pip/ipython-8.17.1
- Bump pytest from 7.4.2 to 7.4.3
- Merge pull request #192 from cvxgrp/dependabot/pip/pytest-7.4.3
- Bump pandas from 2.1.1 to 2.1.2
- Merge pull request #190 from cvxgrp/dependabot/pip/pandas-2.1.2
- Bump ipython from 8.17.1 to 8.17.2
- Merge pull request #193 from cvxgrp/dependabot/pip/ipython-8.17.2
- Bump pandas from 2.1.2 to 2.1.3
- Merge pull request #195 from cvxgrp/dependabot/pip/pandas-2.1.3
- Bump numpy from 1.26.1 to 1.26.2
- Merge pull request #194 from cvxgrp/dependabot/pip/numpy-1.26.2
- Updates
- Merge pull request #197 from cvxgrp/196-introduce-parameters

## [0.7.6] - 2023-09-06

### Maintenance
- Build and publish instead of release

### Other Changes
- Update Makefile (#167)
- Update Makefile (#168)
- 169 remove kernel construction (#170)
- Update Makefile
- Install ipykernel in devcontainer
- Startup fixed
- Revisit book artifacts
- Install before covverage
- Actions
- Check dependabot
- Check dependabot
- Pre-commit with check of github workflows
- Check poetry
- Update .pre-commit-config.yaml
- Update in lock
- Different os
- Update ci.yml
- Update cov?
- Lock file
- Deactive the write html test
- Deactive the write html test
- Exclude windows 3.11
- Exclude windows 3.11
- Back
- Verbose pre-commit
- Verbose pre-commit
- Update .pre-commit-config.yaml
- Fmt
- Update Makefile
- Update Makefile
- LICENSE
- Update basic.yml
- Lock file fmt
- Bump loguru from 0.7.0 to 0.7.1
- Merge pull request #172 from cvxgrp/dependabot/pip/loguru-0.7.1
- 173 cash flows (#174)
- Update pyproject.toml

## [0.7.5] - 2023-08-17

### Other Changes
- Text for image
- Update dependencies
- Cleaning dependencies covered by pre-commit containers
- Update Makefile
- Create dependabot.yml (#160)
- Bump tornado from 6.3.2 to 6.3.3 (#161)
- Scipy
- Dep updates
- Bump yfinance from 0.2.27 to 0.2.28 (#166)
- Bump jupyterlab from 4.0.4 to 4.0.5 (#164)
- Bump plotly from 5.15.0 to 5.16.0 (#162)
- Remove jupyterbook
- Dependency of quantstats on ipython not properly declared in quantstats

## [0.7.3] - 2023-08-02

### Other Changes
- Update .pre-commit-config.yaml
- Tschm patch 1 (#155)
- Update Makefile
- Poetry updates
- Update README.md

## [0.7.2] - 2023-07-30

### Other Changes
- Update README.md (#154)

## [0.7.1] - 2023-07-27

### Bug Fixes
- Fixing coverage

## [0.7.0] - 2023-07-27

### Other Changes
- 152 revisit mypy (#153)

## [0.6.3] - 2023-07-27

### Other Changes
- Markdown linting (#140)
- Update book.yml (#142)
- Pyyaml fix (#144)
- Monkeys (#146)
- Font manager
- Matplotlib
- Matplotlib
- 147 install mplfonts (#148)
- Monkey
- Matplotlib fontmanager logging
- Remove mplfonts
- Revisit some docstrings
- Revisit some docstrings
- 150 mypy (#151)

## [0.6.2] - 2023-07-14

### Maintenance
- Testing with show=False

### Other Changes
- 133 provide a covariance in the builder (#135)
- 132 update readme (#136)
- Remove args
- Remove args
- Copy interfaces from quantstats
- Quantstats notebook
- Quantstats notebook
- Quantstats
- 137 use groups in pyproject (#138)
- Update .pre-commit-config.yaml
- Update basic.yml

## [0.6.1] - 2023-07-11

### Maintenance
- Builder exposing returns and a simple covariance matrix (#134)

## [0.6.0] - 2023-07-11

### Other Changes
- Update with quantstats (#129)
- Rename kernel to cvxsimulator (#131)

## [0.5.2] - 2023-07-06

### Other Changes
- Update release.yml
- Update conf.py (#123)
- 124 use a more suitable workflow architecture (#125)
- Update book.yml
- Book
- Update README.md
- 126 bring in ruff (#127)
- Devcontainer
- Makefile

## [0.5.1] - 2023-06-11

### Other Changes
- Boxing test
- Update README.md
- Update book.yml (#122)
- Book downloading all artifacts at once
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book
- Simplify book

## [0.5.0] - 2023-06-06

### Other Changes
- 110 pre commit (#111)
- Coverage (#115)
- Coverage
- Security update
- 113 include bounds on trades and max positions (#117)
- Demo notebook for boxing

## [0.4.1] - 2023-06-01

### Other Changes
- 108 correct add method (#109)

## [0.4.0] - 2023-05-30

### Maintenance
- Test the diff method
- Test the diff method

### Other Changes
- Revisiting ironing out frames
- Remove the __sub__ method for portfolios
- Update README.md
- Revisiting notebooks
- Revisiting notebooks
- Revisiting notebooks

## [0.3.6] - 2023-05-30

### Maintenance
- Test set position
- Testing drawdown

### Other Changes
- Update ci.yml (#107)
- ... instead of pass
- Comment in eval for trading cost model
- Comment in eval for trading cost model
- Increase coverage
- Problem in weights resolved

## [0.3.5] - 2023-05-29

### Other Changes
- Corrections in README.md
- Comments in tests with copilot
- Remove unnecessary line (#103)
- 104 allow python 38 and flexible on pandas (#105)

## [0.3.4] - 2023-05-19

### Other Changes
- Simplify the iter convention
- More docstring
- More docstring
- Create possibility to set weights upfront (#93)
- 67 revisit the license (#94)
- Truncation of portfolios (#96)
- 97 resample a grid (#98)
- Cvxpy dep (#100)
- Notebook for difference (#102)

## [0.3.3] - 2023-05-17

### Other Changes
- Notebooks (#87)
- Create book.yml (#84)
- 86 fix the notebooks (#88)
- Month

## [0.3.2] - 2023-05-15

### Other Changes
- 77 test coverage (#79)
- 80 use centralized actions (#81)
- Use cvxgrp actions
- Prepare workflow to spin-off
- Use cvxgrp actions
- Merge branch '80-use-centralized-actions' into main
- 80 use centralized actions (#83)
- Book action
- Book action
- Book action
- Book action
- Book action
- Book action
- Book action

## [0.3.1] - 2023-05-10

### Other Changes
- Sorting multiplication left and right (#76)

## [0.3.0] - 2023-05-09

### Other Changes
- 65 fix build of image for binder (#72)
- 73 create builder (#74)

## [0.2.3] - 2023-05-09

### Other Changes
- Check monotonicity of index
- Sorting multiplication left and right
- Sorting multiplication left and right

## [0.2.2] - 2023-05-09

### Other Changes
- Cleaning
- Check monotonicity of index (#70)

## [0.2.1] - 2023-05-08

### Other Changes
- Update README.md
- 57 fixing months comment and comparing with quantitates (#58)
- 59 integrate examples into book (#60)
- 59 integrate examples into book (#60)
- 61 cleanup examples (#62)
- Sphinx (#64)
- 65 fix build of image for binder (#66)

## [0.2.0] - 2023-05-07

### Other Changes
- 40 add monkey portfolio (#41)
- 39 month overview (#42)
- 43 create set weights (#44)
- 45 build sphinx documentation (#46)
- 47 integrate sphinx into book (#48)
- 49 show dependencies in book (#50)
- 51 bring in testing (#52)
- 53 tests into book (#54)
- 55 convert mutable default to field with default factory (#56)

## [0.1.3] - 2023-05-05

### Other Changes
- Badges
- Badges
- Badges
- Badges

## [0.1.2] - 2023-05-05

### Other Changes
- Don't fix pandas version

## [0.1.1] - 2023-05-04

### Other Changes
- Update of the book

## [0.1.0] - 2023-05-04

### Other Changes
- README

## [0.0.7] - 2023-05-04

### Other Changes
- Update release.yml
- Update pyproject.toml

## [0.0.5] - 2023-05-04

### Maintenance
- Test workflow
- Test add (#13)
- Testing the profit (#15)
- Testing metrics (#17)

### Other Changes
- Initial commit
- 2 bring in tests (#3)
- 1 bring in poetry (#4)
- 5 create test for portfolio (#6)
- 5 create test for portfolio (#7)
- 8 add book (#9)
- Installed (#11)
- 18 revisit the tests (#19)
- Create kernel for jupyter
- Adding plotly
- Jupyterlab as dev dependency
- Demo code now in notebook
- Init with 0 weight
- Update book.yml
- 20 enhance iter with cash and nav (#21)
- 22 bring in trading costs (#23)
- Trading cost model
- Cleaning examples
- Documentation (#25)
- Update README.md
- Update README.md (#26)
- Update README.md (#27)
- Adding examples folder
- Scipy notebook (#29)
- 30 play with quantstats (#31)
- Towards header for book (#33)
- Adding weights and leverage (#35)
- Update pyproject.toml
- Create pypi.yml (#36)
- Snapshot replaced by state (#38)
- Update and rename pypi.yml to release.yml
- Update release.yml
- Update pyproject.toml
- Update release.yml

<!-- generated by git-cliff -->
