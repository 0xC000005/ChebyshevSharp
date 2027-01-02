# Testing and Validation

The commands to run before opening a pull request are in the
[contributor guide](https://github.com/0xC000005/ChebyshevSharp/blob/main/CONTRIBUTING.md#local-validation).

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

CI runs these five examples in the validation job. The test suite covers the other two,
the callable bond and the American option. The xUnit suite runs on .NET 10 and
.NET 11. VSTest parallelization is disabled for the xUnit suite because some
tests capture `Console.Out`, and output from tests running at the same time
would end up in the captured text.

## CI Gates

Every pull request to `main` runs:

- `Format, Pack, and Docs`: restore, format verification, Release build,
  runnable examples, package validation, and DocFX (warnings fail the build).
- `.NET 10.0 tests` and `.NET 11.0 tests`: the full xUnit suite, with coverage upload.
- `Platform smoke`: evaluation and numerical reference tests on Windows, macOS and Arm Linux.
- `All Tests Passed`: fails if any of the jobs above fails.

Wait for the separate `codecov/patch` status before merging. A completed GitHub
Actions run is not enough if Codecov is still pending.

Codecov runs on pull requests with a 90% patch target and a 1% allowed project
coverage drop. Modified coverable lines should have focused tests. The
configuration treats missing coverage reports as success so docs-only or
community-only changes do not need fake source edits.

Property tests live in `tests/ChebyshevSharp.Tests/PropertyTests.cs` and run
with the normal xUnit suite. They use deterministic FsCheck seeds and small
grids so failures are reproducible and fast to debug.

Mutation testing runs in four parallel jobs on pull requests that change C# library or test
sources, and skips the files that did not change. Before a release, start the workflow by hand
to test everything. It leaves out the `Finance` tests,
which exercise the example apps. To run it locally:

```bash
dotnet tool install --global dotnet-stryker --version 5.2.0
cd tests/ChebyshevSharp.Tests
dotnet stryker                      # everything
dotnet stryker --since:origin/main  # only the files you changed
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
`src/ChebyshevSharp/ChebyshevSharp.csproj`, tests the code, runs the quick start against the
packed library, and only then publishes. nuget.org trusts the workflow through
[trusted publishing](https://learn.microsoft.com/nuget/nuget-org/trusted-publishing), so no API key
is stored. Documentation-only changes normally do not need a package
version bump unless they change NuGet-visible metadata or package contents.

## Documentation Source Checks

When changing citations, mathematical references, or README links, verify the
sources before release:

- Rebuild the site with `docfx docs/docfx.json --warningsAsErrors`.
- Check project-site links against the generated `docs/_site` output because
  the public GitHub Pages site can lag an open PR.
- Verify DOI-backed references against Crossref metadata, not only HTTP status.
- Verify book citations against publisher, author, library, or ISBN pages.
- Record the commands and evidence in the PR notes.
