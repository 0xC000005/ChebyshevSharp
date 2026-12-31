# Testing and Validation

Run the standard validation suite before opening a PR:

```bash
dotnet restore
dotnet format --verify-no-changes --verbosity minimal
dotnet build --configuration Release --no-restore
dotnet test --configuration Release --no-build --verbosity minimal --collect:"XPlat Code Coverage" -- RunConfiguration.DisableParallelization=true
dotnet pack src/ChebyshevSharp --configuration Release --no-build --output artifacts/packages
docfx docs/docfx.json
```

Install DocFX first if needed:

```bash
dotnet tool install --global docfx --version 2.78.5
```

Run examples when changing public workflows:

```bash
dotnet run --project examples/QuickStart/QuickStart.csproj
dotnet run --project examples/SliderPartitionValidation/SliderPartitionValidation.csproj
dotnet run --project examples/TensorTrainHighDim/TensorTrainHighDim.csproj
dotnet run --project examples/FixedRateBondSurrogate/FixedRateBondSurrogate.csproj
dotnet run --project examples/ContinuousStateDynamicProgramming/ContinuousStateDynamicProgramming.csproj
```

The [Examples](examples.md) page explains what each project is meant to validate
and how the output should be interpreted.

CI runs the examples in the validation job, two of them on .NET 8 as well. The
xUnit suite runs on .NET 10 with coverage upload. VSTest parallelization is disabled for
the xUnit suite because several legacy verbose-output tests capture
`Console.Out`; running those tests concurrently with other verbose builds can
produce nondeterministic writer-disposal failures.

## CI Gates

Every pull request to `main` runs:

- `Format, Pack, and Docs`: restore, format verification, Release build,
  runnable examples, package validation, DocFX (warnings fail the build), and a
  .NET 8 smoke test. The smoke test checks that the `net8.0` assembly loads and
  runs; it does not check accuracy.
- `.NET 10 tests`: builds and runs the xUnit test project for `net10.0` with
  coverage collection and Codecov upload.
- `All Tests Passed`: summary gate that fails if either validation or tests
  fail.

Wait for the separate `codecov/patch` status before merging. A completed GitHub
Actions run is not enough if Codecov is still pending.

Codecov runs on pull requests with a 90% patch target and a 1% allowed project
coverage drop. Modified coverable lines should have focused tests. The
configuration treats missing coverage reports as success so docs-only or
community-only changes do not need fake source edits.

Property tests live in `tests/ChebyshevSharp.Tests/PropertyTests.cs` and run
with the normal xUnit suite. They use deterministic FsCheck seeds and small
grids so failures are reproducible and fast to debug.

Mutation testing runs on pull requests that change C# library or test sources, and can
be started manually. It skips the `Finance` tests, which exercise the example
apps. To run it locally:

```bash
dotnet tool install --global dotnet-stryker --version 5.2.0
cd tests/ChebyshevSharp.Tests
dotnet stryker
```

The workflow mutates tensor shape arithmetic, calculus, slicing and extrusion,
tensor train construction and algebra, adaptive construction and Sobol sensitivity. It excludes the
finance example tests. Scores below 75% fail the job. Aim for 90% on critical
kernels. The score counts detected mutations, including timeouts, divided by
all eligible mutations, including uncovered ones. Review surviving changes
against independent numerical examples. The score alone cannot establish
interpolation accuracy.

## Release Gate

Publishing to NuGet is tied to GitHub releases. The publish workflow verifies
that the release tag, such as `v0.13.2`, matches the `<Version>` in
`src/ChebyshevSharp/ChebyshevSharp.csproj` before restore, build, test, pack, and
`dotnet nuget push`. Documentation-only changes normally do not need a package
version bump unless they change NuGet-visible metadata or package contents.

## Documentation Source Checks

When changing citations, mathematical references, or README links, verify the
sources before release:

- Rebuild the site with `docfx docs/docfx.json`.
- Check project-site links against the generated `docs/_site` output because
  the public GitHub Pages site can lag an open PR.
- Verify DOI-backed references against Crossref metadata, not only HTTP status.
- Verify book citations against publisher, author, library, or ISBN pages.
- Record the commands and evidence in the PR notes.
