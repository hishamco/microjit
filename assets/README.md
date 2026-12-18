# MicroJit artwork

A luminous gold-to-mint JIT lightning bolt and three parallel SIMD register lanes framed inside a precision twelve-pin silicon microchip die, on a rounded deep-emerald to electric-teal gradient tile representing instant baseline machine-code compilation on x64 and ARM64.

| Asset | Display size | PNG pixels | Use |
| --- | --- | --- | --- |
| [logo.svg](logo.svg) / [logo.png](logo.png) | 512 x 512 | 1024 x 1024 | Square logo & docs mark; SVG has no font dependency |
| [icon.png](icon.png) | 128 x 128 | 256 x 256 | NuGet package icon (`PackageIcon`) |
| [banner.svg](banner.svg) / [banner.png](banner.png) | 1200 x 360 | 2400 x 720 | README and project banner |

SVG files are the editable masters. With .NET 10 SDK and Chrome/Chromium/Edge available, regenerate all PNGs at 2x pixel density with:

```sh
dotnet run assets/render.cs
```

The artwork is distributed under the repository's [MIT license](../LICENSE).
