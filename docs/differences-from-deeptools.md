# Other differences from deepTools 3.5.6

The README lists the main differences in short. This page describes the
smaller ones in full.

## computeMatrixOperationsR

- **`sort -R`** puts the regions of each group back in the order of the
  region files and keeps the matrix's group order. deepTools 3.5.6 also
  reorders the groups into the order of the `-R` files. To change the group
  order, use `computeMatrixOperationsR reorder`. Example: a matrix with
  groups `up`, `down` sorted with `-R down.bed up.bed` keeps `up` first in
  deepToolsR; deepTools 3.5.6 puts `down` first.
- **`info`** prints its own layout (sample and region counts per group);
  `info --json` prints the whole matrix header as JSON.
- **`dataRange`** ignores missing values. deepTools 3.5.6 prints `nan` in
  every column for a matrix that holds any missing value.

## computeMatrixR, plotHeatmapR, plotProfileR

- **`--outFileSortedRegions`** writes correct BED12 block starts in column
  12, relative to the region start (0 for a single-block region). deepTools
  3.5.6 writes wrong values there; for a region starting at 100 it writes 99.

## bigWigOperationsR compare (bigwigCompare)

- **Bin size** defaults to 1 (per base); bigwigCompare's default is 50. Pass
  `--binSize 50` for the same output resolution.
- **Options not available:** `--region`, `--blackListFileName`,
  `--skipNonCoveredRegions`, `--skipNAs` and `--fixedStep`.
- **After the last data:** compare fills the chromosome to its end, where
  neither input has data, with the operation applied to two zeros (with the
  pseudocount and options given, so `ratio` writes 1 and `log2` writes 0
  with the default pseudocount; `--skipZeroOverZero` leaves it empty);
  bigwigCompare stops at the last base with data.
