# Tandem

A joint blind orbit search in **Gaia DR4** (released 2 December 2026). It looks for hidden companions of stars
using two records of the same star at once: epoch astrometry (where it is) and epoch radial velocities (how fast it moves
toward us). Rust does the searching; Python does the data handling, statistics, machine learning and report.

Live report: https://mixstam1821.github.io/Tandem/

## Why

The largest open DR4 orbit catalog, OpenOrbit (El-Badry et al. 2026, 4.1 million orbits), searches astrometry only and uses
velocities afterwards as a check. ESA fits the two separately and then combines them. I found no published general-purpose search that
uses both from the start (Gaia's Eleven, arXiv 2612.33435, does joint work aimed at black holes).

## Results: two sky tiles, 19,936 stars

| | tile 0010 | tile 0012 |
|---|---|---|
| Orbits supported by both records | 344 | 426 |
| False ones expected | 2.8 | 3.2 |
| Period agrees with ESA within 5% (P < 2000 d) | 99.3% | 98.3% |
| Not in the DR3/DR4 orbit tables checked | 28 | 42 |
| of which grade A | 9 | 19 |
| Injected orbits recovered, either record alone (0.1% false alarms) | 66.5% | 68.6% |
| Injected orbits recovered, Tandem | **69.7%** | **71.1%** |

- **The gain is real but modest**: 2.5-3.8 and 2.0-3.0 percentage points (95% intervals). About 1 point of it comes from the
  joint information; the rest comes from using a learned score instead of thresholds.
- **Adding the two signals naively does not help** (66.3% and 68.2%). Extra free parameters raise the noise threshold as
  much as the signal.
- OpenOrbit's own code finds the same period for 26 of the 28 grade-A orbits, accepts 17 and rejects 11.
- Gaia BH3 is recovered blind from raw epochs: e = 0.728, i = 110.5 deg, about 33 solar masses.

## How it works

1. **Reduce** CCD-level data to one position per transit (OpenOrbit recipe) and rescale errors by magnitude and colour.
2. **Search** (Rust). For a trial period, eccentricity and phase, every other parameter is linear and solved exactly. A circular
   periodogram, an eccentric grid and a simplex polish follow. Each record's error scale is profiled out, so a record
   that does not fit (jitter, a third star) cannot dominate. About 5 ms per star on 12 threads.
3. **Controls.** *Swapped stars*: astrometry of star A with velocities of star B, which keeps all real noise and removes any shared
   orbit. *Shuffled epochs*: pure noise. *Injections*: realistic orbits added to real quiet stars.
4. **Score.** Gradient boosting learns what a shared orbit looks like: same periastron angle, compatible amplitudes. It is always
   scored on stars held out of training, and turned into a false-alarm probability using the swapped stars.
5. **Fit** a physical orbit with uncertainties. The ratio of the sky orbit to the velocity orbit shows whether the companion is dark.

## Run it

```bash
uv venv --python 3.13 .venv && . .venv/bin/activate
uv pip install maturin pytest && maturin develop --release     # needs Rust
scripts/download_region.sh 0010        # about 1.2 GB, MD5-checked
python scripts/fetch_dr3_orbits.py
tandem run 0010                        # about 6 minutes; stages are cached in data/cache, --force redoes them
pytest
```

The report also needs `scripts/openorbit_check.py 0010 0012` (separate environment, see its header), then
`python -m tandem.report 0010 0012`. Any other region name in the DR4 bulk store works the same way.

Outputs in `results/`: `*_orbits.csv` (all orbits, grades, masses, matches), `*_triples.csv` (stars whose two records show
different periods), `*_summary.json`, `report.html`.

## Limits

- Everything here is a **candidate**. Nothing has been confirmed outside Gaia.
- "New" means absent from the DR3 two-body table and the DR4 two-body, supplementary and RVS orbit tables. The OpenOrbit catalog
  itself was not available to check, and SIMBAD was offline.
- Swapped stars cannot reveal an error shared by both records of one star, such as light from a close neighbour.
- The six or so expected false orbits are more likely to be among the new ones than the known ones. The number of new orbits also
  depends on the control draw: an earlier draw on tile 0010 gave 35 instead of 28.
- Companion masses use a rough mass for the visible star (1.2 solar masses for every giant).
- Only stars with G < 16 have public bulk epoch astrometry.
