# napari-localize-psf

A [napari] plugin for tuning spot detection and Gaussian localization with [localize-psf].

The plugin selects image data, collects `LocalizationConfig` parameters and
displays returned results. It calls `localize_psf` for U-FISH, model selection,
tilt calibration, Gaussian fitting and uncertainty calculations.

## Installation

From this repository directory, install napari and the plugin:

```bash
uv sync
```

This creates the project environment with napari and the required image readers.
The bundled `.python-version` selects Python 3.14 for the locked dependencies;
uv downloads it automatically if needed.

## Usage

```bash
uv run napari
```

Open **Plugins → QI2lab Localization** in napari.

GUI parameters are remembered automatically between sessions using
[napari's plugin preferences]. This includes detection and fitting parameters,
filters, tracking, display options, and paths. Crop, calibration, and image indices
are restored when the same image and source channel are loaded. A remembered ROI
selection takes effect when its Shapes layer is available; image and ROI data
must be loaded separately. To disable remembering parameters, open
**File → Preferences → QI2lab Localization → Session** and clear
**Remember GUI parameters**.

1. Load an OME-Zarr store or OME-TIFF image from **Data** and check its calibration.
   If napari’s **File → Open** asks which reader to use, choose **QI2lab Localization**.
   Localization uses the highest resolution.
2. In **U-FISH**, select the detection weights, threshold, and edge filtering.
   Generic and SunTag checkpoints are available as `.pth` or `.onnx`; use
   **Choose local weights** for a custom checkpoint. SunTag `.pth` is the default.
3. Select a **Gaussian model** in **Data**, then preview and tune its fit bounds
   and acceptance filters in **Fits**:

   | Gaussian model | Fit |
   | --- | --- |
   | 3D Gaussian (default) | Shared X/Y width and a separate Z width |
   | Symmetric 2D Gaussian | One shared X/Y width per XY plane |
   | Asymmetric 2D Gaussian | Independent X and Y widths per XY plane |
   | Tilted 3D Gaussian | Three principal widths with an automatically calibrated shared Y–Z tilt |

   Asymmetric 2D and tilted 3D use the `sxy` bounds and initial-value policy for
   both independently fitted lateral widths. Switching models within the same
   dimensionality keeps the preview detections and requires a new fit preview.
4. Save the JSON settings and select **Copy batch command** to run localization
   from your terminal. Detection weights, Gaussian model and calibrated tilt
   are preserved in JSON for the upstream batch runner. The batch writes the
   U-FISH detections to `centroids.parquet` and fits to `localizations.parquet`.
5. Load completed localizations in **Batch results** to overlay them on the image.
   Open moved images at their current location in **Data**, then choose the saved
   localizations. Batch overlays, tracking, and saved tracks match the dataset name
   and position independently of the original folder. For a renamed dataset, select
   **Use selected image if it was renamed** in **Batch results**.

For multiple positions, choose one image in **Data** to tune the settings and
preview localization or tracking. Open the root of a Bio-Formats OME-Zarr
collection, or open an OME-TIFF with multiple series or a leading position axis
using **Choose TIFF**. The copied batch command uses each position’s stored
calibration and writes the results to `position_000`, `position_001`, and so on.
Point **Batch results** and **Tracking** at the output directory. **Track all
frames and save** processes every position folder with the same settings. Preview
and **Load saved tracks** use the position selected in **Data**.

After **Preview U-FISH priors**, cyan **U-FISH fit windows** show the XY fitting
box around each centroid at its Z plane. Adjust **Fit ROI X/Y (µm)** in **Fits**
to resize these boxes immediately. Outlines follow the actual fitting pixels,
including odd-pixel sizing and clipping at preview edges. Toggle
**Show XY fit windows around U-FISH centroids** to hide them; this choice is
remembered between sessions. The Display ROI filter also applies to these boxes.

Use **Tracking** to preview trajectories or track the full dataset. Saved results
include tracks, step-size and MSD analyses as Parquet files, and a PDF plot report.
Choose **Trackpy** (the default) or **LapTrack** at the top of the tab. For Trackpy,
tune [adaptive search] with its stop distance and step factor; set the stop to
**Off** to disable it. LapTrack uses one **Maximum distance (µm)** for both linking
and gap closing, with splitting and merging disabled. **Allowed missing frames**
counts absent detections: one allows linking frame 10 to frame 12; zero disables
gap closing. **Workers** set to **1** runs serially; larger values use Joblib CPU
processes and can increase memory use. Cancellation waits for the current LapTrack
channel to finish. Both packages use the same output formats and motion analyses;
a full run replaces the previous saved tracking results beside the localizations.

With **Trackpy**, enable **Correct drift** in **Tune** to apply Trackpy's
drift correction in previews and full tracking runs. Trackpy estimates drift
from the linked tracks in each channel and position. Track overlays use the
corrected positions. Each full run writes these files beside the localizations.

| Output | Files |
| --- | --- |
| Raw trajectories and motion analyses | `tracks.parquet`, `step_sizes.parquet`, `step_size_distributions.parquet`, `msd_individual.parquet`, `msd_ensemble.parquet`, `tracking_analysis.pdf` |
| Corrected trajectories and motion analyses | `drift_corrected_tracks.parquet` and the same analysis filenames with a `drift_corrected_` prefix |
| Drift estimates and settings | `drift.parquet` and `tracking.json` |
| Drift diagnostics | `drift_diagnostics.pdf` with Trackpy's raw and corrected position clouds and the estimated drift by frame |

The raw outputs are always saved. Correction files are saved when **Correct
drift** is enabled. `drift.parquet` holds the exact cumulative offsets in µm by
channel and source frame. To reproduce the correction, use the saved position
columns from `tracking.json`, select one channel at a time, and pass its drift
table indexed by `frame` to `trackpy.subtract_drift`. Skip channels with no saved
estimates. The `*_raw` columns of the corrected tracks also retain the original
pixel and micrometer positions.

Use **Display** to limit trajectories to **± frames** around napari's current
timepoint. Turn the limit off to see their full duration. To restrict localization
points and tracks spatially, select **Draw ROI**, then draw a rectangle, ellipse
or polygon with napari's Shapes tools in a 2D spatial view. You can also select an
existing Shapes layer. Closed shapes in that layer are combined; the ROI extends
through every timepoint, channel and depth outside its plane. Edit the shapes to
update the overlays, or select **No ROI filter** to restore them. Track fragments
split at excluded detections and ROI boundaries; original particle identifiers
remain in their features. These display controls do not alter saved results or
tracking analyses.

Optionally use **PSF / field** after a 3D fit preview to average accepted PSFs and
plot focus tilt and field curvature.

[napari]: https://napari.org/
[localize-psf]: https://github.com/QI2lab/localize-psf
[adaptive search]: https://soft-matter.github.io/trackpy/dev/tutorial/adaptive-search.html
[napari's plugin preferences]: https://napari.org/stable/plugins/building_a_plugin/guides.html#configurations
