# Contributing to ChebyshevSharp

ChebyshevSharp is a numerical library. Correctness, reproducibility, and clear
documentation matter more than broad API churn. Small, focused pull requests are
easier to review and safer to release.

## Project Philosophy

- Preserve reference behavior when porting or validating upstream behavior.
- Document deliberate differences, especially mathematical conventions such as
  Type I roots versus Lobatto/extrema grids.
- Prefer explicit overflow, shape, and domain validation over silent truncation.
- Add examples, XML comments, and docs for user-facing behavior changes.
- Keep performance work measurable with benchmarks or before/after numbers.

## Before Opening an Issue

Search existing issues, pull requests, and discussions first. If the behavior is
a usage question, start with the docs pages linked from the README and open a
[GitHub Discussion](https://github.com/0xC000005/ChebyshevSharp/discussions)
with the smallest code snippet that shows where you are stuck.

For bug reports, include:

- ChebyshevSharp version and .NET SDK version.
- Operating system and CPU architecture.
- A minimal runnable example with domain, node counts, and build method.
- Expected behavior, actual behavior, and any exception text.

For numerical accuracy reports, also include the reference value, how it was
computed, and whether the problem reproduces with PyChebyshev or another
independent implementation.

Security reports should not be filed publicly. Follow
[`SECURITY.md`](https://github.com/0xC000005/ChebyshevSharp/security/policy).

## Local Validation

Run the focused tests while iterating, then run the standard suite before opening
a pull request:

```bash
dotnet restore
dotnet format --verify-no-changes --verbosity minimal
dotnet build --configuration Release --no-restore
dotnet test --configuration Release --no-build --verbosity minimal --collect:"XPlat Code Coverage" -- RunConfiguration.DisableParallelization=true
dotnet pack src/ChebyshevSharp --configuration Release --no-build --output artifacts/packages
docfx docs/docfx.json --warningsAsErrors
```

Install DocFX first if needed:

```bash
dotnet tool install --global docfx --version 2.78.5
```

For targeted iteration:

```bash
dotnet test --filter "FullyQualifiedName~TtSobolIndicesTests"
```

Linux CI runs the full suite on .NET 10 and 11 against the net10.0 library.
With the .NET 11 SDK, run `dotnet test tests/ChebyshevSharp.Tests -p:ChebyshevTestFramework=net11.0`.
Windows, macOS and Arm Linux run the evaluation and numerical reference tests on .NET 10.

Changes to the fixture generator need
a separate build because the tool is outside the solution.

```bash
dotnet build tools/GenerateFixtures --configuration Release
```

For cross-language checks, initialize the pinned reference with
`git submodule update --init ref/PyChebyshev` and follow the
[fixture instructions](tests/fixtures/REGENERATE.md). Each repository has
its own examples. The C# two-dimensional fixture uses `x + y` on a 3×3 grid.
The Python fixture with the same name uses `x * y` on a 4×4 grid.

## Coverage and Mutation Requirements

Codecov runs on pull requests. The current policy is:

- `codecov/patch` target: 90% patch coverage.
- `codecov/project` target: automatic baseline with a 1% allowed drop.
- Modified coverable lines should have focused tests. Do not lower coverage
  thresholds to make a PR pass.
- Wait for the `codecov/patch` status to appear and pass before merging.
- Docs-only and community-only PRs should not add fake source edits just to
  create coverable lines.

Mutation testing uses Stryker.NET for high-risk numerical paths:

```bash
dotnet tool install --global dotnet-stryker --version 5.2.0
cd tests/ChebyshevSharp.Tests
dotnet stryker                      # everything
dotnet stryker --since:origin/main  # only the files you changed
```

Stryker fails below 75% overall. The green target is 90%. Three previous
runs cleared 75% on narrower scopes. Raise the floor in small increments
after repeated passes on comparable code. Review each file separately when
the scope changes, because an aggregate can hide a weak kernel.

Pull requests skip the files that did not change. Before a release, start the
workflow by hand to test all configured sources. Inspect the uploaded
report for surviving and uncovered changes to numerical expressions.
Prefer a closed-form example or an independent invariant. Explain equivalent
mutations, such as reversing a derivative sign when only its zeros are used.
Avoid tests tied to incidental error text or the choice between equal pivots.

## Pull Request Checklist

Update the branch against `main`, resolve review conversations and wait for
`All Tests Passed` and `codecov/patch`. Review CodeQL findings before merging.
DocFX deploys automatically after changes to docs or source land on `main`.

- Link the relevant issue with `Fixes #123` or `Refs #123`.
- Summarize the behavior change and any mathematical convention involved.
- List commands run locally.
- Add or update tests that fail before the fix and pass after it.
- Update docs, examples, and changelog for public API or numerical behavior.
- Include benchmark results when performance claims are part of the PR.

## Pull Request Scope and Review

Prefer focused pull requests. Split unrelated code, docs, benchmark, and release
changes unless they must ship together. Large numerical changes should explain
the affected algorithm, the reference behavior, and the regression tests that
cover the risk.

When receiving review feedback, respond with either a code change, a clarifying
question, or a short explanation of why the existing behavior is intentional.
Keep the thread tied to the technical point under discussion.

Docs-only changes normally do not require a version bump or NuGet release. Bump
the package version only when installable package contents, public behavior, or
NuGet-visible metadata must change immediately.

## Documentation Style

Keep docs practical and source-backed. Use short examples, define formulas before
using them, cite papers for mathematical algorithms, and call out where
ChebyshevSharp intentionally differs from reference implementations. Mention
PyChebyshev or MoCaX in public docs only for validation provenance, fixture
regeneration, or a specific compatibility note.
