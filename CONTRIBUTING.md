# Contributing & Git Rules

Pull requests are disabled on this repository. To report bugs or upstream RTM
parity discrepancies, please open an issue using the bug report template. The
git workflow rules below apply to maintainers.

## Branches

- `main` is the trunk. Every merge leaves it building and passing its
  checks.
- Do not commit directly to `main` unless you are doing repository maintenance
  and the change is intentionally small.
- A branch on the remote starts from the latest `main`, never from another
  branch.
- Keep branches short-lived. Split large work into a series of small
  branches, each leaving `main` working.
- A branch is merged into `main` once. Later work starts a new branch.
- Never merge `main` into a branch.
- Use branch names in the form `type/short-kebab-description`.
- Examples:
  - `feature/camera-utils-parity`
  - `fix/vqm-identity-equality`
  - `refactor/ffi-camera-shims`
- Generated worktree or automation branch names are fine for local scratch
  work, but rename or recreate them as descriptive topic branches before
  review.
- Do not mix unrelated work in one branch.
- Do not rewrite shared branch history after others have based work on it.

## Commits

- Keep commits focused and reviewable.
- Write commit messages in this form:
  - `type(area): what you did`
- Git-generated merge commits must keep the default form:
  - `Merge branch 'type/short-kebab-description'`
- Use a short, concrete area related to the change:
  - `math(vqm): compare unpacked scale-shear in PartialEq`
  - `math(camera): add left-handed look and projection helpers`
  - `ffi(shim): route C ABI shims through mulga methods`
  - `infra(ci): run upstream rtm catch2 parity suite`
- Avoid vague messages such as `update`, `fix stuff`, or `wip`.
- Do not include emojis in commit messages.
- If an AI tool, coding agent, or LLM substantially assisted with
  implementation, review, or testing, end the commit message with one
  trailer line per assisting tool, naming its real model (`unknown` or
  `unreported` is not a model):
  - `Assisted-by: <tool>; model=<provider>/<model>`
- Write model versions with dots.
- Leave effort levels out of the model name.
- An agent's commit carries no other trailer than a sign-off from a real
  human: no `Co-Authored-By`, session links or other trailers.
- Do not commit generated build outputs from `target/`, `.build/`, build
  bundles, local editor files, or temporary dogfood projects.
- Commit `Cargo.lock` for this repository.
- Commit generated FFI/binding outputs only when the checked-in binding output
  path is intentionally part of the public API surface.

## Authorship and sign-off

- The author and the committer of every commit are a human, under their own
  name and email. An AI tool or coding agent is never the author or the
  committer.
- Every commit except a merge ends with a `Signed-off-by` trailer naming
  that human:
  - `Signed-off-by: <name> <email>`
- A merge commit carries no trailer: it keeps git's plain merge message.
- An agent may write the sign-off on the human's behalf, but an agent never
  signs off: the name and email are always the human's.
- A commit may carry several `Assisted-by` trailers, one line per assisting
  tool or model, with no blank line between them. The sign-off follows them
  after one blank line and is the last line:

  ```text
  Assisted-by: <tool>; model=<provider>/<model>
  Assisted-by: <tool>; model=<provider>/<model>

  Signed-off-by: <name> <email>
  ```
