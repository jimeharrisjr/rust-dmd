## Submission

This is an update of koopman.dmd from 0.2.2 to 0.3.0.

It adds methods for chaotic and broadband signals, following Mezic (2026)
<doi:10.48550/arXiv.2612.16325>, which is added to the `Description` field:

* wavelet filtering onto frequency bands: `wavelet_filter()`,
  `wavelet_scalogram()`, `wavelet_kernel()`, `wavelet_reconstruct()`;
* Koopman Wavelet Modes: `kwm()`, `kwm_reconstruct()`;
* initial condition-frequency analysis: `iconfa_section()`, `iconfa_map()`,
  `iconfa_grid()`;
* the Lorenz system: `lorenz_flow()`, and `"lorenz"` in
  `generate_trajectory()`.

Existing functions are unchanged, apart from two fixes to
`generate_trajectory()` that are listed in `NEWS.md`. The bundled Rust backend
is updated to 'koopman-dmd' 0.3.0; its dependency tree is smaller than before
(118 bundled crates, down from 134).

## Test environments

* win-builder, R devel and R release (x86_64-w64-mingw32)
* Debian testing (local container), R 4.6.1, x86_64 and aarch64
* Ubuntu 26.04 (GitHub Actions), R 4.6.2 and R devel, x86_64
* macOS 26 (GitHub Actions), R 4.6.2, aarch64
* Windows Server 2025 (GitHub Actions), R release, Rtools45, rustc 1.100.1

## R CMD check results

| Platform | Result |
|---|---|
| **win-builder, R devel** | 0 errors, 0 warnings, 1 note (0.2.1 tarball; re-run for 0.3.0 before submitting) |
| **win-builder, R release** | 0 errors, 0 warnings, 1 note (0.2.1 tarball; re-run for 0.3.0 before submitting) |
| Debian testing, R 4.6.1, x86_64 | 0 errors, 0 warnings, 1 note |
| Debian testing, R 4.6.1, aarch64 | 0 errors, 0 warnings, 2 notes |
| Ubuntu 26.04, R 4.6.2 | Status: OK |
| Ubuntu 26.04, R devel | Status: OK |
| macOS 26, R 4.6.2 | Status: OK |
| Windows Server 2025, R release | (record the 0.3.0 run before submitting) |

The GitHub Actions runs use `--as-cran --no-manual` and build from the bundled
sources, offline. The Debian runs are `R CMD check --as-cran` on the submitted
tarball, with the PDF manual built and the HTML manual validated. Their common note is
`Skipping checking math rendering: package 'V8' unavailable`, which reflects
the container and not the package. The second note on aarch64 is discussed
below.

The win-builder note for 0.2.1 was `checking CRAN incoming feasibility`,
comprising "New submission" and a list of possibly misspelled words
(`Brunton`, `Hankel`, `Koopman`, `Kutz`, `Mezic`, `Schmid`, `eigenfunction`,
`mesochronic`), addressed below. (Rewrite this paragraph from the 0.3.0
win-builder logs before submitting.)

### Possibly misspelled words

All are correct: `Koopman`, `Hankel`, `Schmid`, `Mezic`, `Proctor`, `Brunton`
and `Kutz` are surnames (Bernard Koopman, Hermann Hankel, Peter Schmid, Igor
Mezic, and the authors of the DMDc paper); `eigenfunction` and `mesochronic`
are standard terms in operator theory and dynamical systems respectively;
`DMDc` is the standard abbreviation for Dynamic Mode Decomposition with
control.

### Note on aarch64 only

The additional note on aarch64 is `Compilation used the following non-portable
flag(s): '-mbranch-protection=standard'`. That flag comes from R's own CFLAGS as
configured by Debian on arm64, not from this package's `Makevars`, and it does not
appear on x86_64.

## Notes for the reviewer

### Bundled Rust sources

The package uses a Rust backend via 'extendr'. Following the guidance in
"Using Rust in CRAN packages", the complete dependency tree is bundled in
`src/rust/vendor.tar.xz` (xz-compressed, approximately 4 MB) rather than
downloaded at install time. The build runs `cargo build --offline --locked`
against those vendored sources and makes no network access whatsoever.

`CARGO_HOME` is set to a directory inside the build tree and removed afterwards,
so nothing is written to the user's home directory. The build is limited to two
jobs (`-j 2`) in line with the CRAN policy on parallelism.

The vendored tree is pruned to stay within the tarball size guidance: crates that
cannot participate in the build (a `cfg(loom)`-only dependency and its subtree)
and Windows import libraries for targets R no longer supports (32-bit, and the
MSVC toolchains) are reduced to stubs. `tools/check-vendor.sh` in the source
repository verifies that the pruned tree still builds offline.

Authorship and licensing for every bundled crate is recorded in `inst/AUTHORS`,
and `Authors@R` credits them collectively with a `ctb` role. All 118 bundled
crates carry permissive licences (MIT, Apache-2.0, BSD-2-Clause, Zlib,
Unlicense, Unicode-3.0), each compatible with this package's MIT licence.

### Rust version requirement

`SystemRequirements` declares `rustc (>= 1.85)`. This floor is not set by the
package's own code but by a transitive dependency of the linear algebra crate
`faer`, which requires Rust edition 2024.

We investigated lowering it. Older `faer` releases would reach Rust 1.81, and an
extensive rewrite against `faer` 0.19 would reach 1.71, but none of those reach
the toolchain in Debian oldstable (1.63), so the rewrite would buy nothing in
practice. Debian stable (trixie) ships rustc 1.85.0, so current distribution
toolchains satisfy the requirement.

`configure` and `configure.win` check for `cargo` and `rustc` (including
personal installs under `~/.cargo/bin`, which are often absent from `PATH` in
non-interactive builds), verify the version, and report it into the installation
log before compilation begins. If the toolchain is missing or too old, they emit
installation instructions and stop; they never attempt to install anything.

### Windows link line and Rust 1.100

From Rust 1.100 the standard library on `x86_64-pc-windows-gnu` needs the
`synchronization` import library for `WaitOnAddress`, `WakeByAddressSingle`
and `WakeByAddressAll`, which earlier releases did not. `rustc --print
native-static-libs` reports the extra `-lsynchronization` under 1.100.1 and
not under 1.95, and without it the package fails to link with undefined
references to those three functions. This affects 0.2.2 as published: its
Windows checks on CRAN are OK today, and it will fail to install there once
those machines have Rust 1.100 or later.

0.3.0 adds `-lsynchronization` to `PKG_LIBS` in `src/Makevars.win`. Rtools45
provides the library, and with an older Rust the flag has no effect.

### `checking compiled code` (fixed in 0.2.1)

The 0.2.0 Debian pretest warned that the compiled code contains `exit`,
`_exit` and `abort`, attributed to `rust/target/release/libkoopman_dmd_r.a`.
We traced this to the intermediate static archive, not the shared library:
the Rust standard library bundles process-termination and panic runtime
objects into every static archive, but the linker never pulls them into
`koopman.dmd.so` (verified with `nm -D -u` on x86_64 Linux builds under both
rustc 1.95.0 — the pretest machine's toolchain — and current stable: the
linked library references none of these entry points). The warning appeared
because the archive itself was left in the build tree, where
`checking compiled code` now scans the symbol tables of linked static
libraries (PR#18789).

0.2.1 removes the static archive as soon as the shared library has been
linked, following the same pattern as the 'string2path' package cited in
"Using Rust in CRAN packages". The R-facing code never terminates the R
process: all fallible operations return an R condition through 'extendr'.

### Installed size

`checking installed package size` reports roughly 13 Mb on x86_64, almost all of
it the compiled Rust static library under `libs/`. This is the cost of a compiled
Rust backend rather than avoidable payload: the library provides the whole
numerical implementation, including the linear algebra, so the package needs no
external BLAS or LAPACK. The build already strips debug information
(`-C strip=debuginfo` via the release profile). If CRAN would prefer this reduced
further, we are happy to discuss options.
