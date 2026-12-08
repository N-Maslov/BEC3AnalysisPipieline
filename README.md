# Momentum Distribution Analysis Pipeline

This repository contains tools to process cold-atoms momentum distributions from per-shot profile files:

- `ds_<suffix>.txt` (per-shot scalar metadata; includes `ImageNumber`, `N`, `Energy`, `ToF`, etc.)
- `k3d_<suffix>.txt` (k-axis values per shot)
- `nk3d_<suffix>.txt` (occupation values per shot)

The interactive pipeline is implemented in [momentumPipeline.py](/Users/nmasl/Desktop/AnalysisPipeline.worktrees/momentum-distribution-analysis-tool/momentumPipeline.py).

## What the pipeline does

1. **Remove bad images** with a matplotlib GUI (manual clicking + sigma-based outlier blanking).
2. **Average momentum distributions** over remaining shots per parameter group, with standard error.
   This also writes `averaged_ds_<suffix>.txt`: one row per parameter combination,
   with mean and standard-error columns for every non-`ImageNumber` ds field.
3. **Rescale detuned data** against non-detuned references using a GUI.
4. **Patch TOFs/detunings** into final single momentum distributions using user-selected validity ranges.

No original input files are modified.

## Example usage

```python
from runParameters import RunParameters
from momentumPipeline import run_full_pipeline

# Example: image numbers present in your dataset
run_numbers = list(range(1, 401))

# Define your experimental parameter pattern
variable_names = ["detuning", "ToF", "ShakeHeatTime", "Fesh_evapfinal"]
operators = [".", "x", "x"]  # detuning and ToF zipped; then crossed with others
values = {
    "detuning": [12, 10, 8, 6],
    "ToF": [20, 24, 28, 32],
    "ShakeHeatTime": [2.5, 3.0, 3.5],
    "Fesh_evapfinal": [3.933, 3.952, 3.955],
}

run_params = RunParameters(
    run_numbers=run_numbers,
    variable_names=variable_names,
    operators=operators,
    values=values,
)

pipeline = run_full_pipeline(
    data_directory="/absolute/path/to/profiles",
    data_suffix="2026-02-16_SFridayRelaxData",
    run_parameters=run_params,
    output_directory="/absolute/path/to/output",
    sort_parameter="ToF",         # order groups in bad-image GUI
    detuning_parameter="detuning",
    tof_parameter="ToF",
    detuning_activation_times={12: (0, 300), -55: (300, 600), -58: (600, float("inf"))},
    two_d=False,                  # set True for k2d/nk2d input files
)
```

At the largest TOF, activation rules now supply initial GUI selections only;
the rescaling GUI and saved selections determine the actual inclusion and k ranges.
At lower TOFs, activation rules continue to apply directly.

`detuning_activation_times` optionally maps **every detuning to use**, including
non-detuned data, to a `(tmin, tmax)` interval. A profile contributes when
`tmin <= time < tmax`. Use `float("-inf")` or `float("inf")` for open-ended
intervals. Unlisted detunings are excluded; overlapping intervals include both
profiles, and gaps have no contributing profiles at TOFs with detuned counterparts.
Non-detuned (reference) profiles remain included regardless of their interval
when no detuned group has the same TOF, time, and other non-detuning parameters.
This keeps lower TOFs that were acquired only without detuning. Counterparts
are checked after parameter exclusions. With no mapping (or `{}`), all profiles
contribute.

The time parameter defaults to `"waittime"` when available (otherwise
`sort_parameter`); override it with `activation_time_parameter`.
The largest numerical detuning is always the non-detuned rescaling reference,
regardless of acquisition order or activation intervals. There is no separate `non_detuned_value` argument. Include the
reference in the acquired data so other detunings can be compared against it.

To use different intervals for different experimental settings, add conditional
rules (for example, different switch times for `a=100` and `a=200`):

```python
detuning_activation_conditions=[
    {"conditions": {"a": 100},
     "activation_times": {6: (0, 1000), -22: (1000, float("inf"))}},
    {"conditions": {"a": 200},
     "activation_times": {6: (0, 1300), -22: (1300, float("inf"))}},
]
```

Pass this to either `MomentumDistributionPipeline` or `run_full_pipeline`.
Every parameter in `conditions` must match; for example,
`{"a": 100, "ToF": 120}` restricts a rule to both settings. The first matching
rule supplies the entire interval dictionary, replacing rather than merging
with `detuning_activation_times`. Unmatched groups use `detuning_activation_times`;
if that is omitted or empty, they are unrestricted. An empty rule dictionary
(`"activation_times": {}`) also leaves matching groups unrestricted.
The non-detuned fallback for TOFs without matching detuned data still applies.
Rescaling continues to use one shared reference: the largest numerical
detuning among the retained parameter groups.

All acquired groups remain visible in the bad-image and rescaling GUIs.
The validity-range GUI receives only the combined largest-TOF distribution
for each parameter set. Averaged profile files are retained for every parameter
combination.

### Combining acquisitions from multiple runs

Pass `runs` instead of the three single-run input arguments. Each `PipelineRun`
has its own `RunParameters`, profile directory and filename suffix:

```python
from momentumPipeline import PipelineRun, run_full_pipeline

# Keep each acquisition's actual image numbers and parameter schedule.
original_params = RunParameters(
    [1, 2, 3, 4], ["waittime", "detuning", "ToF"], ["x", "."],
    {"waittime": [0, 100], "detuning": [6], "ToF": [60]},
)
extra_params = RunParameters(
    [1, 2, 3, 4], ["waittime", "detuning", "ToF"], ["x", "."],
    {"waittime": [100, 200], "detuning": [6], "ToF": [60]},
)
pipeline = run_full_pipeline(
    runs=[
        PipelineRun("/path/to/original/Profiles", "original_suffix", original_params,
                    name="original"),
        PipelineRun("/path/to/extra/Profiles", "extra_suffix", extra_params,
                    name="extra"),
    ],
    output_directory="/path/to/combined/Output",
    sort_parameter="waittime",
)
```

All runs must declare the same parameter names; their values, variable order,
operators, image numbers and repetition counts may differ. Shots with identical
values for **all** parameters are pooled before averaging. In this example,
waittime 100 combines both acquisitions, while 0 and 200 remain separate.
Means and standard errors use individual shots, so runs with more retained
shots contribute proportionally more. Only images present in a run's files
and its `RunParameters` schedule contribute. Missing images do not shift the
schedule. Exclusions and all subsequent processing settings apply to every run.
Missing ds columns in one run contribute no values to that column's statistics.

In `runs` mode, shots receive consecutive IDs starting at 1, ordered by the
input run list and then original image number. This avoids collisions when
different acquisitions reuse image numbers. The bad-image GUI and its cutoff
use these combined IDs; hovering over the `N`, `CtrX`, or `CtrY` axes shows the source run
and original image number in the coordinate readout. `shot_sources.json` maps
every ID back to its run, directory, suffix and original image number; averaged
profile manifests also record their contributing sources. Names are optional
(default `run_1`, `run_2`, etc.) and must be unique.

All results go to the one `output_directory`, including
`averaged_ds_combined.txt`. Blank selections are saved as original image numbers,
grouped by dated set suffix and sub-run name:

```json
{"sets": {"2026-09-14_S17": {"subruns": {"s17_original": {"blanks": [604, 639]}}}}}
```

Images are matched by acquisition date and original image number, so adding
images, moving folders, renaming runs, or reordering runs preserves selections.
For suffixes without a date, matching uses the suffix and run name instead.
Existing combined files with `shot_sources` are also supported. Legacy files
containing only bare image numbers remain supported for single-run loading.
Missing or ambiguous selected images produce an error instead of selecting a
different image. Loading in the GUI restores the saved final exclusions as
manual choices, without restoring old sigma thresholds or an old image cutoff.
New saves contain only the grouped blank lists, not per-image source maps or
GUI settings. Existing single-run calls retain their original image numbers
and output names.

`analysis/GPEB/s17.py` shows this setup with an optional extra acquisition.
The same `runs` argument is available on `MomentumDistributionPipeline` for
step-by-step processing.

### Excluding bad parameter combinations

Pass `excluded_parameter_combinations` to `run_full_pipeline` or
`MomentumDistributionPipeline` to skip unwanted data throughout the GUIs,
averaging, rescaling, and final patching:

```python
excluded_parameter_combinations=[{"detuning": -58}]
```

Each dictionary matches all of its fields together. For example,
`[{"detuning": -58, "ToF": 120}, {"a": 100, "waittime": 300}]`
excludes shots matching either combination. Unspecified parameters can have any
value. Unknown parameter names and empty dictionaries raise an error.
Keep the original `RunParameters` values and run numbers unchanged so image
numbers retain their correct parameter assignments. Excluded detuned groups
also no longer replace their non-detuned reference groups.

When reusing an output directory, manifests describe the current run; old CSV
files from earlier runs may still exist and should not be treated as current results.

After completion, `output_directory` will contain:

- `blanks.json`
- `averaged_profiles/`
- `averaged_ds_<suffix>.txt`
- `detuning_rescale_factors.json`
- `patch_validity_ranges.json`
- `final_profiles/`
- `n0s/n0_<full parameter set>.csv`

The final stage also writes one `n0_<full parameter set>.csv` per full parameter combination
(including ToF and detuning), with columns `image_number,n0`. Each row is one
non-blank image's nk at its smallest finite k, multiplied by that detuning's
rescale factor. Values are taken before averaging, detuning combination, or
patching; patch validity ranges and activation selections do not trim these
diagnostic files. Excluded parameter combinations are omitted. Zero k is
included when present. Missing nk at the lowest k, or no finite k, produces
`nan` rather than substituting a higher-k measurement. In combined-run mode,
image numbers are the unique pipeline IDs mapped by `shot_sources.json`.
`n0s/manifest.json` lists the current files, parameters, and rescale factors.

Rescaled profiles are retained in memory for patching but are not saved separately.
Re-running from the original shots with `detuning_rescale_factors.json` restores
the scales, selections and combined distributions.

Final profiles use the lowest TOF with valid data in each k range to set the
bin centres. Starting with the lowest TOF's valid positive k values, each
successively higher TOF supplies additional centres only outside ranges
already covered by lower TOFs. Thus the finer grids of longer TOFs are used
at low k, and also fill gaps left by validity selections or non-finite data.
Detunings at the same TOF share priority and duplicate centres are merged.
Bin boundaries lie halfway between adjacent centres, including where the
reference TOF changes; midpoint ties enter the higher bin.
Displayed `(ToF, detuning, ...)` profiles retain the mean and standard error
across experimental repetitions at each k. A final bin containing just one
such point retains that mean and standard error. When points are merged,
the final mean and sample standard deviation are calculated across all
underlying individual measurements, giving each measurement equal weight.
These statistics are recovered exactly from each point's mean, standard
error, and repetition count, including both within-point and between-point
variation. The final error is that sample standard deviation divided by
`sqrt(N)`, where `N` is the largest repetition count among the contributing
points, not the number of k samples or the sum of repetition counts.
The final CSV's existing `n_shots` column still counts contributing profile
points; it is not the `N` used for this error calculation.

## Step-by-step (non-wrapper) usage

If you want to run each stage explicitly:

```python
from momentumPipeline import MomentumDistributionPipeline

pipeline = MomentumDistributionPipeline(
    data_directory="/absolute/path/to/profiles",
    data_suffix="2026-02-16_SFridayRelaxData",
    run_parameters=run_params,
    output_directory="/absolute/path/to/output",
    sort_parameter="ToF",
    detuning_parameter="detuning",
    tof_parameter="ToF",
)

pipeline.remove_bad_images()
pipeline.compute_averaged_momentum_distributions()
pipeline.rescale_detuned_images()
pipeline.select_patch_validity_ranges()
pipeline.patch_tofs_and_detunings()
```

## Marking known blanks in bulk

Both `run_full_pipeline` and `MomentumDistributionPipeline` accept `blanks`.
For the single-run arguments (`data_directory`, `data_suffix`, `run_parameters`),
pass original image numbers and inclusive `(first, last)` tuples:

```python
blanks=[604, (700, 799), (900, 920)],
```

This marks image 604, all 100 images from 700 through 799, and 900 through 920.
Python ranges also work: `blanks=range(700, 800)` or
`blanks=[604, range(700, 800)]`.

When using `runs=[PipelineRun(...), ...]`, even with only one run, use a mapping
from run names to selections. These are **original image numbers**, not combined
shot IDs:

```python
blanks={"s18_original": [(1700, 1799), 1850]},
```

Unnamed runs use `run_1`, `run_2`, etc. Unknown run names and reversed tuple
ranges raise an error. Image numbers absent from the loaded data are ignored.
The acquisition schedule is preserved; blanking does not shift parameter assignments.

Selections apply immediately when computing averages and are preselected in the
bad-image GUI, where you can still change them. Known blanks (including manual
selections and images beyond **Max image**) are excluded from the atom-number
mean and standard deviation used for automatic filtering.
These statistics update when you change the exclusions. Automatic outliers are
not repeatedly removed from the statistics; filtering remains a single sigma pass.
With fewer than two eligible shots in a group, no automatic exclusions are made.
Saving that GUI includes them in
`blanks.json`. If `blanks_json` is also supplied, these selections are added to
its saved blanks and the bad-image GUI is skipped as usual.

## Reusing completed stages

Pass any saved JSON result back to the pipeline to skip its corresponding GUI.
The remaining stages run normally, so the final profiles can be regenerated from
the saved analysis choices.

```python
pipeline = MomentumDistributionPipeline(
    data_directory="/absolute/path/to/profiles",
    data_suffix="2026-02-16_SFridayRelaxData",
    run_parameters=run_params,
    output_directory="/absolute/path/to/new-output",
    detuning_parameter="detuning",
    tof_parameter="ToF",
    blanks_json="/previous-output/blanks.json",
    detuning_rescale_factors_json="/previous-output/detuning_rescale_factors.json",
    patch_validity_ranges_json="/previous-output/patch_validity_ranges.json",
)

# These calls use the supplied files, without opening a GUI for those stages.
pipeline.remove_bad_images()
pipeline.compute_averaged_momentum_distributions()
pipeline.rescale_detuned_images()
pipeline.select_patch_validity_ranges()
pipeline.patch_tofs_and_detunings()
```

Each JSON argument is optional. For example, pass only `blanks_json` to reuse
image choices while choosing new detuning factors and patch ranges.

While the patch-range GUI is open, use **Load ranges** to inspect and reuse the
matching combination ranges from any saved `patch_validity_ranges.json` file.
Ranges are clipped to the k range available in the current dataset; entries for
combinations not present in the current dataset are skipped.

## Interactive GUI controls

All three review windows support **Save and close**, which writes that stage's
JSON result and continues the pipeline; closing the window normally does the
same. **Exit without saving** continues the pipeline with the current choices
held in memory, without writing a JSON file. **Stop pipeline** closes without
saving and ends the current Python run before the next stage starts.

### Bad-image filtering

- **Lower σ** / **Upper σ** set the automatic outlier thresholds for atom
  number. **Max image** excludes every later image.
- `CtrX` and `CtrY` from the ds file have separate plots. Click a point on either
  plot to manually toggle that image's inclusion.
- The **Momentum plot ranges** fields affect only the view. Enter limits and
  choose **Apply ranges**, or use **Reset ranges** for automatic axes.
- Click a trace or point to toggle that image's inclusion. **Unblank group**
  removes manual decisions for the displayed group; **Reset all** restores the
  initial filtering settings.
- **Previous** / **Next** switch groups. **Load JSON** imports a saved
  `blanks.json` for inspection or reuse.

### Detuning rescaling

- Enter trial factors to preview all detunings together. **Confirm** records
  the displayed factors without advancing. Factors remain shared across all
  parameter sets and TOFs; **Previous** / **Next** switch comparisons.
- Only parameter sets with multiple detunings at their largest TOF appear
  in the rescaling GUI; lower TOFs and single-detuning sets are skipped.
  Each detuning (including the reference) has a **Use** checkbox and a logarithmic k-range slider with numeric
  endpoints. These choices are independent for every parameter set. Existing
  activation rules initialize the checkboxes; GUI choices override them.
  Switched-off detunings are hidden. Enabled curves and their error bands are
  displayed only within their selected inclusive k-ranges.
- **Save and close** saves confirmed factors and the current selections in
  `detuning_rescale_factors.json` (`scale_factors` and `selections`, version 2).
  **Load JSON** restores both; legacy factor-only files remain supported.
- Selected detunings are combined into one largest-TOF profile, weighted by
  contributing shot counts. Ranges are inclusive. Disabled detunings and samples
  outside their ranges do not contribute. If all are disabled, that TOF is omitted.
  Individual shots remain available internally for final binning and standard errors.
- The x/y limit boxes and **Apply limits** control the view;
  **Reset limits** restores the full k extent and default y-limits of 10²–10⁸.

### Patch ranges

The largest TOF displays only the combined distribution. Its patch-range key
uses the reference detuning for compatibility with existing range files.

- The top buttons select the active `(ToF, detuning, ...)` configuration. Any
  non-swept experimental parameters (for example `ZeroaV`) are included, so a
  calibration setting has independent validity limits. Use the k sliders
  or their numeric fields to choose its validity range.
- The global **Box radius (μm)** is used by the per-endpoint box-radii controls:
  `k = 0.613526 × box_radii × box_radius_um / ToF`.
- The y-limit fields set manual plot limits; **Auto y limits** restores the
  data-driven defaults. **Previous set** / **Next set** switch non-TOF,
  non-detuning parameter sets.
- **Load ranges** imports matching entries from `patch_validity_ranges.json`.

## Importing Mathematica CSV distributions

For a headerless CSV with one distribution per row and quoted cells of the
form `"{k, Around[nk, uncertainty]}"`:

```python
from momentumDistribution import MomentumDistribution

distributions = MomentumDistribution.from_mathematica_csv(
    "/Volumes/amopzh/ZH_Shared/BEC 3/Analysis/Projects/GPEB/PythonData/Set1.csv"
)
first = distributions[0]  # first CSV row
print(first.k, first.nk, first.nkerr)
atom_number, atom_number_error = first.total_atom_number()
```

This returns a list of ordinary `MomentumDistribution` objects without writing
intermediate files. Each object retains `filepath` and a one-based `source_row`.
Rows can have different sample counts or momentum grids. Values, units, sample
order and negative measurements are preserved; `Around` uncertainties become
`nkerr` directly (no conversion between standard deviation and standard error).
`n0` and `n0err` use the first sample, as in the ordinary CSV constructor.
Mathematica `*^` scientific notation and backtick precision annotations are
accepted and converted to NumPy float64 values. `nan` uncertainties (in any
letter case) are replaced by zero, including `n0err` for the first sample.
Unsupported cells, other non-finite
values and negative uncertainties report their row and column; empty rows and
files are rejected rather than silently shifting row indices.

## Interpolating a momentum distribution

```python
from momentumDistribution import MomentumDistribution

distribution = MomentumDistribution("profile.csv")
nk, nk_error = distribution.interpolate(1.25)
```

`interpolate(k)` linearly interpolates between the neighbouring finite samples.
Its heuristic error estimate is
`sqrt(((nk_right - nk_left)/2)**2 + ((err_left + err_right)/2)**2)`.
At an exact sampled momentum, including the endpoints, it returns the measured
value and original error bar. Values outside the finite sampled range raise
`ValueError`; no extrapolation is performed. The error estimate combines local
variation and measured uncertainty, rather than being a propagated standard error.

## Momentum cutoff for an atom number

```python
k = distribution.k_for_atom_number(10_000)
```

Returns the first momentum where the cumulative integral of `4*pi*k**2*nk`
equals the requested atom number, using the same trapezoidal rule and cutoff
interpolation as `total_atom_number`. Integration starts at the smallest
positive measured momentum, without extrapolation to zero. A zero target
returns that starting momentum. Invalid or unreachable targets raise
`ValueError`. The result is a scalar momentum without an uncertainty estimate.

## Momentum moments

For a final profile CSV containing `k`, `nk`, and `stderr`:

```python
from momentumDistribution import MomentumDistribution

distribution = MomentumDistribution("profile.csv")
mean_k, mean_k_error = distribution.nth_moment(1, k_max=3.0)
mean_k_squared, error = distribution.nth_moment(2, k_max=3.0)
```

`nth_moment(n, m=0, k_max=None)` returns the ratio
`integral k**(n+2)*nk dk / integral k**(m+2)*nk dk` and its propagated uncertainty.
The default `m=0` gives the normalized nth 3D radial moment. The ratio has
units of `k**(n-m)`. `n` must be a non-negative integer; when `n == m`, the
result is `(1.0, 0.0)`, provided the inputs and normalization are valid.
Both integrals use the same range, starting at the first finite non-negative
sample (including zero when present). Omit `k_max` to use the full measured
range. No extrapolation is performed; a cutoff between samples interpolates
`nk` using the neighboring samples, including the first sample above the cutoff.
Uncertainty includes the shared normalization and interpolation, assuming
independent `nk` errors and treating `k` values as exact. Negative `nk` values
are retained, and normalization must be positive.

## Notes

- GUI interaction requires a matplotlib backend that supports windows/events.
- For deterministic re-runs, keep the saved JSON files in the output directory.
- If your detuning/TOF parameter names differ, pass the correct names via `detuning_parameter` and `tof_parameter`.
