# docker-polystrata

Numbered patches and the container recipes for the site's PolyStrata builds, applied onto a pinned
upstream snapshot. The applied tree is the content of the matching `icedream-*` branch on
`github.com/icedream/PolyStrata`.

Upstream ships a ROCm recipe (`Dockerfile.rocm`) but no CUDA one; patch 0001 repoints the ROCm
recipe at the 0.2.20 tree layout, patch 0002 adds the CUDA recipe for the Turing card.

## Layout

```
build.env     pins: upstream repo + release + commit, base images, build flags
build.sh      variant table + local build entry point
patches/      0001-*.patch ... applied in numeric order onto the pinned upstream commit
.github/workflows/build.yml   builds every variant on push and on workflow_dispatch
```

## Patch conventions

- One numbered patch per change, applied in numeric order; the count applied selects the variant.
- Every patch carries an `Upstream-PR:` trailer in its commit message: the full URL of the upstream
  PR the change was ported from, or `Upstream-PR: none` when there is no upstream counterpart
  (build recipes, leaf additions). Generate new patches with `git format-patch` from the fork
  branch so the trailer travels with the commit, and keep this rule when adding patches by hand.

## Variants

| Variant | Patches | Recipe | Tag suffix |
| --- | --- | --- | --- |
| `hip` | 1 | `Dockerfile.rocm` | `-hip-gfx1100` |
| `cuda` | 2 | `Dockerfile.cuda` | `-cuda-sm75` |

## Building

CI builds every variant and pushes to the registry in `build.env` (`ghcr.io/icedream/polystrata`,
public). Locally:

```sh
./build.sh build hip my-version
./build.sh build hip my-version --push   # needs registry credentials
```

## Rolling to a new upstream release

1. Carry the patch set onto the new release in the fork (`github.com/icedream/PolyStrata`), as
   `icedream-<release>`.
2. Update `build.env` (release, commit SHA) and regenerate the numbered patches from the fork
   branch. Re-check the variant table: patch counts move with upstream.
3. Repin the base image digests if the base changed.
