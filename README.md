# docker-polystrata

Numbered patches and the container recipes for the site's PolyStrata builds, applied onto a pinned
upstream snapshot. The applied tree is the content of the matching `icedream-*` branch on
`github.com/icedream/PolyStrata`. Upstream ships a ROCm recipe but no CUDA one; patch 0001 repoints
the ROCm recipe at the 0.2.20 tree layout, patch 0002 adds the CUDA recipe for the Turing card.

## Layout

```
build.env     pins: upstream repo + release + commit, build flags
rocm.env      the ROCm base image, digest-pinned
build.sh      variant table + local build entry point
patches/      0001-*.patch ... applied in numeric order onto the pinned upstream commit
.github/workflows/build.yml   builds every variant on push and on workflow_dispatch
```

## Patch conventions

One numbered patch per change, applied in numeric order; the count applied selects the variant.
Every patch carries an `Upstream-PR:` trailer: the full URL of the upstream PR it was ported from,
or `Upstream-PR: none`. Generate new patches with `git format-patch` from the fork branch.

## Variants

| Variant | Patches | Recipe | Tag suffix |
| --- | --- | --- | --- |
| `hip` | 1 | `Dockerfile.rocm` | `-hip-gfx1100` |
| `cuda` | 2 | `Dockerfile.cuda` | `-cuda-sm75` |

## Building

CI builds every variant and pushes to the registry in `build.env` (`ghcr.io/icedream/polystrata`).
Locally:

```sh
./build.sh build hip my-version
./build.sh build hip my-version --push   # needs registry credentials
```

## Rolling to a new upstream release

1. Carry the patch set onto the new release in the fork, as `icedream-<release>`.
2. Update `build.env` and regenerate the numbered patches from the fork branch; re-check the
   variant table.
3. Repin the base image digests if the base changed.

## Experimental

`patches/experimental/` holds series that are not part of any variant. The glob in `build.sh` does not recurse, so
nothing there is applied by `hip` or `cuda`; each subfolder carries a README with its base commit, apply order and
known state. `experimental/ernie55` is a port of the ERNIE 5.5 Flash Preview architecture into `strata-poly`.
