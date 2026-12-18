# MicroJit documentation site

The documentation published at https://sebastienros.github.io/microjit/, built by
[Douze](https://sebastienros.github.io/douze/) from this folder, including auto-generated `.NET` API reference pages
via Douze's built-in `dotnet-api` step.

## Build and preview locally

Install Douze:

```shell
curl -fsSL https://raw.githubusercontent.com/sebastienros/douze/main/install.sh | sh -s -- --preview
```

From the root of the repository, build `MicroJit` to populate `docs/_api/` with `MicroJit.dll` and `MicroJit.xml`, then run Douze:

```shell
dotnet build src/MicroJit/MicroJit.csproj -c Release -f net10.0
mkdir -p docs/_api
cp src/MicroJit/bin/Release/net10.0/MicroJit.dll src/MicroJit/bin/Release/net10.0/MicroJit.xml docs/_api/

douze serve -s docs        # http://localhost:8080/microjit/, rebuilt on every change
douze -s docs              # writes docs/_site; the site is docs/_site/microjit
```

## Layout

| Path | Content |
| --- | --- |
| `douze.yml` | Douze workflow: `dotnet-api`, front matter, pagination, Markdown, headings, highlighting, layouts, link checks, Pagefind search |
| `_content/microjit/` | Documentation pages served under `/microjit/` |
| `_content/microjit/guide/` | Architecture, memory safety, `BufWindow`, AVX2/SSE2 scanning, host helpers, lowering guide |
| `_content/microjit/tutorials/` | End-to-end tutorials for NCalc, Regine, Fluid, and Jint |
| `_content/microjit/benchmarks/` | Measured performance comparisons and NativeAOT metrics |
| `_content/microjit/api/` | Paginated `.NET` API reference templates driven by `dotnet-api` |
| `_data/` | Site metadata (`meta.yml`) and navigation (`sidebar.yml`) |
| `_includes/` | Layouts (`base.html`, `doc.html`, `api.html`) and API partials |
