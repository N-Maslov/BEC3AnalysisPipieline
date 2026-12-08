import csv
import json
import re
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from copy import copy
from dataclasses import dataclass, replace
from math import ceil, sqrt
from numbers import Integral
from pathlib import Path
from threading import current_thread, main_thread
from time import monotonic
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, TypeVar, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import MouseButton
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, Slider, TextBox, CheckButtons, RangeSlider

from imageProcessing import ImageProcessing
from runParameters import RunParameters


_GUI_THEME = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "figure.facecolor": "#f4f6fa",
    "axes.facecolor": "white",
    "axes.edgecolor": "#c5cfdd",
    "axes.labelcolor": "#233249",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#233249",
    "xtick.color": "#45546b",
    "ytick.color": "#45546b",
    "axes.formatter.use_mathtext": True,
}
_K_LABEL = r"$k\; (\mu\mathrm{m}^{-1})$"
_NK_LABEL = r"$n_k\; (\mu\mathrm{m}^{3})$"
_K2NK_LABEL = r"$k^2 n_k\; (\mu\mathrm{m})$"
_SEQUENCE_COLORS = mpl.colors.LinearSegmentedColormap.from_list(
    "acquisition_order",
    ("#603d91", "#2357a8", "#007f95", "#008454", "#a77400", "#c45024", "#a52443"),
)
_DETUNING_COLORS = (
    "#1764a3", "#c85a00", "#00765f", "#a13f88", "#786100", "#3f3b82",
)
_ACCENT = "#2354a0"
_EXCLUDED = "#8995a5"
_SLIDER_STYLE = {
    "color": _ACCENT,
    "track_color": "#d9e2ee",
    "handle_style": {"facecolor": "white", "edgecolor": _ACCENT, "size": 10},
}


def _style_plot(ax: Any) -> None:
    ax.set_axisbelow(True)
    ax.grid(visible=True, color="#e6ebf2", linewidth=0.7)


def _button(ax: Any, label: str, *, primary: bool = False) -> Button:
    color, hover = (_ACCENT, "#1a437f") if primary else ("#e6edf6", "#d3e1f3")
    button = Button(ax, label, color=color, hovercolor=hover)
    button.label.set_fontsize(10)
    if primary:
        button.label.set_color("white")
    return button


def _text_box(ax: Any, label: str, initial: str = "") -> TextBox:
    widget = _AutoRangeBox if initial == "auto" else TextBox
    return widget(ax, label, initial=initial, color="white", hovercolor="#edf4ff")


class _AutoRangeBox(TextBox):
    def begin_typing(self) -> None:
        if self.text.strip().lower() == "auto":
            self.text_disp.set_text("")
        super().begin_typing()

    def stop_typing(self) -> None:
        if self.capturekeystrokes and not self.text.strip():
            self.text_disp.set_text("auto")
        super().stop_typing()


def _sequence_color(index: int, count: int) -> Any:
    return _SEQUENCE_COLORS(index / (count - 1) if count > 1 else 0.5)


_PlotLimits = Optional[Tuple[Optional[float], Optional[float]]]


def _read_plot_limits(minimum: TextBox, maximum: TextBox, label: str, *, positive: bool) -> _PlotLimits:
    values = (minimum.text.strip().lower(), maximum.text.strip().lower())
    try:
        low, high = (None if value in ("", "auto") else float(value) for value in values)
    except ValueError as exc:
        raise ValueError(f"{label} limits must be numeric or auto.") from exc
    for value in (low, high):
        if value is not None and (not np.isfinite(value) or (positive and value <= 0)):
            requirement = "finite and positive" if positive else "finite"
            raise ValueError(f"{label} limits must be {requirement}.")
    if low is not None and high is not None and low >= high:
        raise ValueError(f"{label} maximum must be greater than its minimum.")
    return None if low is None and high is None else (low, high)


def _resolve_plot_limits(
    axis: Any, limits: _PlotLimits, automatic: Optional[Tuple[float, float]] = None,
) -> Optional[Tuple[float, float]]:
    if limits is None:
        return automatic
    low, high = limits
    auto_low, auto_high = axis.get_view_interval() if automatic is None else automatic
    if low is None:
        if auto_low >= high:
            auto_low, _ = axis.get_major_locator().nonsingular(high, high)
        return auto_low, high
    if high is None:
        if auto_high <= low:
            _, auto_high = axis.get_major_locator().nonsingular(low, low)
        return low, auto_high
    return low, high


def _format_k(value: float) -> str:
    """Use three decimal places, with a readable fallback below the display scale."""
    return f"{value:.3f}" if value == 0 or abs(value) >= 0.0005 else f"{value:.3g}"


def _show_k(box: TextBox, value: float) -> None:
    # TextBox.set_val() also renders an editing cursor and submits the text.
    # Slider previews only need to update the displayed text.
    box.text_disp.set_text(_format_k(value))


class _SliderPreview:
    """Batch drag events and always commit the last value on mouse release."""

    def connect_preview(self, callback: Any) -> None:
        self.drawon = False
        self._preview_callback = callback
        self._preview_pending = False
        self._preview_timer = self.ax.figure.canvas.new_timer(interval=75)
        self._preview_timer.single_shot = True
        self._preview_timer.add_callback(self._flush_preview)
        self.on_changed(self._queue_preview)

    def _queue_preview(self, _: Any) -> None:
        if not self.drag_active:
            self._preview_callback(self.val)
        elif not self._preview_pending:
            self._preview_pending = True
            self._preview_timer.start()

    def _flush_preview(self) -> None:
        if self._preview_pending:
            self._preview_pending = False
            self._preview_callback(self.val)

    def _update(self, event: Any) -> None:
        was_dragging = self.drag_active
        if was_dragging and event.button is None and event.name in (
            "motion_notify_event", "button_release_event",
        ):
            # Some backends omit the button on motion events after a grab.
            event = copy(event)
            event.button = MouseButton.LEFT
        super()._update(event)
        if was_dragging and not self.drag_active:
            self._preview_timer.stop()
            self._flush_preview()

    def disconnect_events(self) -> None:
        self._preview_timer.stop()
        super().disconnect_events()


class _PreviewSlider(_SliderPreview, Slider):
    pass


class _PreviewRangeSlider(_SliderPreview, RangeSlider):
    pass


_Progress = Callable[[str, int, int], None]
_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def _ignore_progress(_message: str, _completed: int, _total: int) -> None:
    pass


def _progress_items(items: Sequence[_Item], report: _Progress, message: str) -> Iterator[_Item]:
    total = len(items)
    report(message, 0, total)
    for count, item in enumerate(items, 1):
        yield item
        report(message, count, total)


def _run_with_progress(
    title: str, work: Callable[[_Progress], _Result], *, enabled: bool,
) -> _Result:
    if not enabled or current_thread() is not main_thread():
        return work(_ignore_progress)

    with mpl.rc_context({**_GUI_THEME, "toolbar": "None"}):
        fig = plt.figure(figsize=(5.4, 1.65))
    canvas = fig.canvas
    if canvas.required_interactive_framework is None:
        plt.close(fig)
        return work(_ignore_progress)

    try:
        canvas.manager.set_window_title(title)
        heading = fig.text(.07, .72, title, fontsize=16, weight="bold")
        detail = fig.text(.07, .47, "Starting…")
        track = fig.add_axes([.07, .23, .86, .10])
        track.set_axis_off()
        track.add_patch(Rectangle((0, 0), 1, 1, facecolor="#d9e2ee", transform=track.transAxes))
        bar = track.add_patch(Rectangle((0, 0), .2, 1, facecolor=_ACCENT, transform=track.transAxes))
        for label in (heading, detail):
            label.set_fontfamily(_GUI_THEME["font.serif"])
            label.set_color(_GUI_THEME["text.color"])

        updates = deque(maxlen=1)

        def report(message: str, completed: int, total: int) -> None:
            updates.append((message, completed, total))

        message, completed, total = "Starting…", 0, 0
        fig.show()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(work, report)
            while not future.done() and plt.fignum_exists(fig.number):
                if updates:
                    message, completed, total = updates.pop()
                if total:
                    bar.set_x(0)
                    bar.set_width(completed / total)
                    detail.set_text(f"{message} · {completed} / {total}")
                else:
                    bar.set_x(.8 * (1 - abs((monotonic() * 1.6) % 2 - 1)))
                    bar.set_width(.2)
                    detail.set_text(message)
                canvas.draw_idle()
                canvas.flush_events()
                wait((future,), timeout=.06)
            return future.result()
    finally:
        plt.close(fig)


def _in_k_range(k: np.ndarray, low: float, high: float) -> np.ndarray:
    """Inclusive bounds with tolerance only for floating-point round trips."""
    return ((k >= low) | np.isclose(k, low, rtol=1e-12, atol=0.0)) & (
        (k <= high) | np.isclose(k, high, rtol=1e-12, atol=0.0)
    )


@dataclass(frozen=True)
class PipelineRun:
    """One independently scheduled acquisition contributing to a pipeline."""

    data_directory: str
    data_suffix: str
    run_parameters: RunParameters
    name: Optional[str] = None


class _CombinedImageProcessing(ImageProcessing):
    """Expose runs through unique integer shot IDs, preserving source metadata."""

    def __init__(self, runs: Sequence[PipelineRun], two_d: bool):
        self.suffix = "combined"
        self._blanks = []
        self.inums = []
        self.sources = {}
        self._shots = {}
        assignments = {}
        rows = []
        fields = []
        seen_shots = set()
        names = runs[0].run_parameters.variable_names
        run_names = [run.name or f"run_{index + 1}" for index, run in enumerate(runs)]
        if len(set(run_names)) != len(run_names):
            raise ValueError("PipelineRun names must be unique.")
        self.run_names = run_names
        for run in runs:
            if set(run.run_parameters.variable_names) != set(names):
                raise ValueError("All runs must declare the same parameter names (values and ordering may differ).")

        for run, run_name in zip(runs, run_names):
            source = ImageProcessing(run.data_directory, run.data_suffix, twoD=two_d)
            source_fields = list(source.calc_data.dtype.names or ())
            fields.extend(field for field in source_fields if field not in fields)
            row_by_number = {
                int(row["ImageNumber"]): row
                for row in np.atleast_1d(source.calc_data)
                if np.isfinite(row["ImageNumber"])
            }
            # Only scheduled shots contribute; keep the schedule intact when
            # files contain extra images or some scheduled images are missing.
            for number in sorted(set(source.inums) & set(run.run_parameters.run_numbers)):
                source_key = (str(Path(run.data_directory).resolve()), run.data_suffix, number)
                if source_key in seen_shots:
                    raise ValueError(
                        f"Image {number} from {run.data_directory} ({run.data_suffix}) "
                        "is included in more than one run."
                    )
                seen_shots.add(source_key)
                shot_id = len(self.inums) + 1
                self.inums.append(shot_id)
                self._shots[shot_id] = (source, number)
                self.sources[str(shot_id)] = {
                    "run": run_name,
                    "data_directory": source_key[0],
                    "data_suffix": run.data_suffix,
                    "image_number": number,
                }
                assignments[shot_id] = run.run_parameters[number]
                rows.append((shot_id, row_by_number[number]))
        self.calc_data = np.full(len(rows), np.nan, dtype=[(field, float) for field in fields])
        for index, (shot_id, row) in enumerate(rows):
            for field in row.dtype.names:
                self.calc_data[field][index] = row[field]
            self.calc_data["ImageNumber"][index] = shot_id
        self.run_parameters = RunParameters.from_assignments(names, assignments)

    def __getitem__(self, shot_id: int) -> Dict[str, Any]:
        source, number = self._shots[shot_id]
        shot = source[number]
        calc = shot["calc"].copy()
        calc["ImageNumber"] = shot_id
        return {"k": shot["k"], "nk": shot["nk"], "calc": calc}


# Tuples specify inclusive endpoints; Python ranges retain their normal semantics.
BlankSelection = Iterable[Union[int, Tuple[int, int], range]]
BlanksArgument = Union[BlankSelection, Dict[str, BlankSelection]]


def _resolve_blanks(blanks: Optional[BlanksArgument], image_processing: ImageProcessing) -> List[int]:
    """Resolve original acquisition numbers to the pipeline's image IDs."""
    if blanks is None:
        return []

    def expand(selection: BlankSelection) -> set[int]:
        numbers = set()
        for item in selection:
            if isinstance(item, Integral) and not isinstance(item, bool):
                numbers.add(int(item))
            elif isinstance(item, range):
                numbers.update(item)
            elif (isinstance(item, tuple) and len(item) == 2
                  and all(isinstance(n, Integral) and not isinstance(n, bool) for n in item)):
                first, last = item
                if first > last:
                    raise ValueError("Blank range start must not exceed its end.")
                numbers.update(range(first, last + 1))
            else:
                raise ValueError("blanks entries must be integers, (first, last) tuples, or range objects.")
        return numbers

    if hasattr(image_processing, "sources"):
        if not isinstance(blanks, dict):
            raise ValueError("With runs, blanks must map PipelineRun names to original image selections.")
        known_names = set(image_processing.run_names)
        unknown = set(blanks) - known_names
        if unknown:
            raise ValueError(f"Unknown run names in blanks: {sorted(unknown)}")
        selections = {name: expand(selection) for name, selection in blanks.items()}
        return sorted(int(number) for number, source in image_processing.sources.items()
                      if source["image_number"] in selections.get(source["run"], set()))
    if isinstance(blanks, dict):
        raise ValueError("For a single-run pipeline, blanks must be an iterable of image selections.")
    return sorted(expand(blanks) & set(image_processing.inums))


def _blank_sources(image_processing: ImageProcessing) -> Dict[str, Any]:
    if hasattr(image_processing, "sources"):
        return image_processing.sources
    return {
        str(number): {"data_suffix": image_processing.suffix,
                      "run": "1", "image_number": number}
        for number in image_processing.inums
    }


def _blank_identity(source: Dict[str, Any]) -> Tuple[Any, ...]:
    # Acquisition dates and original image numbers remain stable when runs
    # grow, move directories, or are renamed/reordered.
    if not isinstance(source, dict) or not all(
        field in source for field in ("data_suffix", "run", "image_number")
    ):
        raise ValueError("Each blank source must identify its set, run and image number.")
    suffix = str(source["data_suffix"])
    date = re.search(r"\d{4}-\d{2}-\d{2}", suffix)
    acquisition = (date.group(),) if date else (suffix, str(source["run"]))
    return (*acquisition, int(source["image_number"]))


def _load_blank_numbers(payload: Dict[str, Any], image_processing: ImageProcessing) -> List[int]:
    """Read compact selections or migrate legacy combined IDs by identity."""
    if not isinstance(payload, dict):
        raise ValueError("Blanks JSON must contain an object.")
    selected = []
    if "sets" in payload:
        sets = payload["sets"]
        if not isinstance(sets, dict):
            raise ValueError("Blanks JSON 'sets' must be an object.")
        for suffix, group in sets.items():
            if not isinstance(group, dict) or not isinstance(group.get("subruns"), dict):
                raise ValueError("Each set must contain a 'subruns' object.")
            for run, entry in group["subruns"].items():
                if not isinstance(entry, dict) or not isinstance(entry.get("blanks"), list):
                    raise ValueError("Each subrun must contain a 'blanks' list.")
                selected.extend({"data_suffix": suffix, "run": run, "image_number": number}
                                for number in entry["blanks"])
    else:
        numbers = payload.get("blank_image_numbers")
        if not isinstance(numbers, list):
            raise ValueError("Blanks JSON must contain 'sets' or a 'blank_image_numbers' list.")
        saved_sources = payload.get("shot_sources")
        if saved_sources is None:
            if hasattr(image_processing, "sources"):
                raise ValueError("Legacy combined blanks require shot sources to identify images.")
            return sorted(set(map(int, numbers)) & set(image_processing.inums))
        if not isinstance(saved_sources, dict):
            raise ValueError("Blanks JSON shot sources must be an object.")
        for number in numbers:
            if str(number) not in saved_sources:
                raise ValueError(f"Missing saved source for blank {number}.")
            selected.append(saved_sources[str(number)])

    current = {}
    for number, source in _blank_sources(image_processing).items():
        key = _blank_identity(source)
        current.setdefault(key, []).append(int(number))
    result = set()
    for source in selected:
        key = _blank_identity(source)
        matches = current.get(key, [])
        if len(matches) != 1:
            reason = "missing from" if not matches else "ambiguous in"
            raise ValueError(f"Saved blank {key} is {reason} the current dataset.")
        result.add(matches[0])
    return sorted(result)


def _blank_payload(image_processing: ImageProcessing, numbers: Iterable[int]) -> Dict[str, Any]:
    sets = {}
    sources = _blank_sources(image_processing)
    for number in sorted(numbers):
        source = sources[str(number)]
        subruns = sets.setdefault(source["data_suffix"], {"subruns": {}})["subruns"]
        entry = subruns.setdefault(source["run"], {"blanks": []})
        entry["blanks"].append(int(source["image_number"]))
    return {"sets": sets}


@dataclass(frozen=True)
class ParameterGroup:
    params: Tuple[Tuple[str, Any], ...]
    run_numbers: Tuple[int, ...]

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    @property
    def key(self) -> str:
        parts = []
        for name, value in self.params:
            safe_value = str(value).replace("/", "_").replace(" ", "")
            parts.append(f"{name}={safe_value}")
        return "__".join(parts)


@dataclass
class AveragedProfile:
    group: ParameterGroup
    run_numbers: List[int]
    k: np.ndarray
    nk: np.ndarray
    stderr: np.ndarray
    n_shots_per_point: np.ndarray
    scale_factor: float = 1.0
    included_in_final: bool = True
    # Original sampling for each shot, retained for final within-shot binning.
    shot_profiles: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None


def _to_python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_json_file(path: str, description: str) -> Any:
    """Load a user-supplied pipeline result with a helpful error message."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load {description} JSON file '{path}': {exc}") from exc


def _choose_json_file(initial_directory: Path, title: str) -> str:
    """Open a native JSON-file chooser without disturbing Matplotlib's event loop."""
    if sys.platform == "darwin":
        def choose_file(default_location: str) -> str:
            result = subprocess.run(
                [
                    "osascript",
                    "-e",
                    "POSIX path of (choose file with prompt "
                    f"{json.dumps(title)} default location "
                    f"(POSIX file {json.dumps(default_location)}))",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                if "User canceled" in result.stderr:
                    return ""
                raise RuntimeError(result.stderr.strip() or "The file picker could not be opened.")
            return result.stdout.strip()

        try:
            return choose_file(str(initial_directory.resolve()))
        except RuntimeError:
            return choose_file(str(Path.home() / "Documents"))

    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            parent=root,
            title=title,
            initialdir=str(initial_directory.resolve()),
            filetypes=[("JSON files", "*.json"), ("All files", "*")],
        )
    finally:
        root.destroy()


def _ensure_numeric_array(val: Any) -> np.ndarray:
    """Ensure val is a 1D numpy array of floats.

    Accepts:
    - bytes or str containing comma-separated numbers
    - numpy scalar or ndarray (numeric or string)
    - python lists/tuples
    """
    # bytes/str scalar with commas
    if isinstance(val, (bytes, str)):
        s = val.decode() if isinstance(val, bytes) else val
        parts = [p for p in s.split(',') if p.strip() != '']
        return np.asarray([float(p) for p in parts], dtype=float)

    # python list/tuple
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=float)

    # numpy array or scalar
    if isinstance(val, np.ndarray):
        # numeric array
        if np.issubdtype(val.dtype, np.number):
            return val.astype(float)
        # object or string array: try astype(float) first
        try:
            return val.astype(float)
        except Exception:
            # try joining and splitting
            try:
                joined = ','.join([x.decode() if isinstance(x, bytes) else str(x) for x in val.flat])
                parts = [p for p in joined.split(',') if p.strip() != '']
                return np.asarray([float(p) for p in parts], dtype=float)
            except Exception:
                pass
        # 0-d array containing string
        if val.ndim == 0:
            return _ensure_numeric_array(val.item())

    # numpy scalar
    if isinstance(val, (np.floating, np.integer)):
        return np.asarray([float(val)], dtype=float)

    # fallback try
    try:
        return np.asarray(val, dtype=float)
    except Exception as e:
        raise ValueError(f"Cannot parse numeric array from value: {val!r}") from e


def group_run_numbers(
    run_parameters: RunParameters,
    run_numbers: Sequence[int],
    sort_parameter: Optional[str] = None,
    excluded_parameter_combinations: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[ParameterGroup]:
    """Group shots, excluding matches without changing the original run schedule.

    All fields in an exclusion must match; matching any exclusion skips a shot.
    """
    exclusions = list(excluded_parameter_combinations or ())
    for criteria in exclusions:
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("Each excluded parameter combination must be a non-empty dictionary.")
        unknown = set(criteria) - set(run_parameters.variable_names)
        if unknown:
            raise ValueError(f"Unknown excluded parameter names: {sorted(unknown)}")

    grouped: Dict[Tuple[Tuple[str, Any], ...], List[int]] = {}
    ordered_names = list(run_parameters.variable_names)

    for run_number in run_numbers:
        params = run_parameters[run_number]
        if any(all(params[name] == value for name, value in criteria.items())
               for criteria in exclusions):
            continue
        key = tuple((name, _to_python_scalar(params[name])) for name in ordered_names)
        grouped.setdefault(key, []).append(run_number)

    groups: List[ParameterGroup] = [
        ParameterGroup(params=key, run_numbers=tuple(sorted(group_runs)))
        for key, group_runs in grouped.items()
    ]

    if sort_parameter is None:
        groups.sort(key=lambda g: tuple(v for _, v in g.params))
    else:
        groups.sort(
            key=lambda g: (
                g.as_dict().get(sort_parameter, 0),
                tuple(v for _, v in g.params),
            )
        )

    return groups


def _interp_to_reference_grid(
    reference_k: np.ndarray,
    shot_k: np.ndarray,
    shot_nk: np.ndarray,
) -> np.ndarray:
    sort_idx = np.argsort(shot_k)
    k_sorted = np.asarray(shot_k)[sort_idx]
    nk_sorted = np.asarray(shot_nk)[sort_idx]

    unique_k, unique_indices = np.unique(k_sorted, return_index=True)
    unique_nk = nk_sorted[unique_indices]

    if unique_k.size < 2:
        return np.full_like(reference_k, np.nan, dtype=float)

    interpolated = np.interp(reference_k, unique_k, unique_nk, left=np.nan, right=np.nan)
    outside = (reference_k < unique_k[0]) | (reference_k > unique_k[-1])
    interpolated[outside] = np.nan
    return interpolated


def average_profiles(
    profiles: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not profiles:
        raise ValueError("Cannot average an empty list of profiles.")

    ref_index = int(np.argmax([len(k_vals) for k_vals, _ in profiles]))
    reference_k = np.asarray(profiles[ref_index][0], dtype=float)
    matrix = np.full((len(profiles), len(reference_k)), np.nan, dtype=float)

    for idx, (k_vals, nk_vals) in enumerate(profiles):
        matrix[idx, :] = _interp_to_reference_grid(
            reference_k,
            np.asarray(k_vals, dtype=float),
            np.asarray(nk_vals, dtype=float),
        )

    counts = np.sum(np.isfinite(matrix), axis=0)
    means = np.nanmean(matrix, axis=0)

    stderr = np.zeros_like(means)
    valid_for_stderr = counts > 1
    if np.any(valid_for_stderr):
        stderr[valid_for_stderr] = (
            np.nanstd(matrix[:, valid_for_stderr], axis=0, ddof=1)
            / np.sqrt(counts[valid_for_stderr])
        )

    valid = counts > 0
    return reference_k[valid], means[valid], stderr[valid], counts[valid]


def _write_profile_csv(
    filepath: Path,
    k: np.ndarray,
    nk: np.ndarray,
    stderr: np.ndarray,
    n_shots: np.ndarray,
) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "nk", "stderr", "n_shots"])
        for row in zip(k, nk, stderr, n_shots):
            writer.writerow(row)


def _mean_and_stderr(values: Sequence[Any]) -> Tuple[float, float]:
    """Return the finite-value mean and sample standard error for a ds column."""
    numeric_values = np.asarray(values, dtype=float)
    numeric_values = numeric_values[np.isfinite(numeric_values)]
    if numeric_values.size == 0:
        return float("nan"), float("nan")
    if numeric_values.size == 1:
        return float(numeric_values[0]), 0.0
    return (
        float(np.mean(numeric_values)),
        float(np.std(numeric_values, ddof=1) / np.sqrt(numeric_values.size)),
    )


class BadImageSelectionGUI:
    @mpl.rc_context(_GUI_THEME)
    def __init__(
        self,
        image_processing: ImageProcessing,
        groups: Sequence[ParameterGroup],
        output_dir: Path,
        excluded_from_final_group_keys: Optional[Iterable[str]] = None,
        initial_blanks: Optional[Iterable[int]] = None,
    ):
        self.image_processing = image_processing
        self.groups = list(groups)
        self.output_dir = output_dir
        self.stop_pipeline = False
        self.excluded_from_final_group_keys = set(excluded_from_final_group_keys or ())

        self.group_idx = 0
        self.manual_blanks: set[int] = set(initial_blanks or ())
        # A manual include takes precedence over a sigma-based exclusion.  Keep
        # this separately from manual_blanks so clicking an auto-blanked shot
        # can restore it without changing the current sigma thresholds.
        self.manual_includes: set[int] = set()
        self.sigma_thresholds: Tuple[float, float] = (3.0, 3.0)
        self.sigma_blanks_by_group: Dict[str, set[int]] = {group.key: set() for group in self.groups}
        self.artist_to_inum: Dict[Any, int] = {}
        self._plotted_group = None
        self._plotted_blanks: set[int] = set()
        self._shot_colors: Dict[int, Any] = {}
        self._last_pick_mouse_event = None
        self.final_status_text: Optional[Any] = None
        self.k_range: _PlotLimits = None
        self.log_nk_y_range: _PlotLimits = None
        self.linear_nk_y_range: _PlotLimits = None
        all_run_numbers = [inum for group in self.groups for inum in group.run_numbers]
        self.max_image_number = max(all_run_numbers)
        self.min_image_number = min(all_run_numbers) - 1

        # Keep the controls on the left and give each shot metric its own scale.
        self.fig = plt.figure(figsize=(20, 10))
        grid = self.fig.add_gridspec(
            2,
            3,
            left=0.04,
            right=0.97,
            bottom=0.10,
            top=0.78,
            width_ratios=(1.10, 1, 1),
            wspace=0.28,
            hspace=0.42,
        )
        self.ax_profiles = self.fig.add_subplot(grid[0, 1])
        self.ax_linear_nk = self.fig.add_subplot(grid[0, 2])
        self.shot_colorbar = self.fig.colorbar(
            mpl.cm.ScalarMappable(cmap=_SEQUENCE_COLORS),
            cax=self.fig.add_axes([.68, .855, .28, .018]),
            orientation="horizontal",
        )
        self.shot_colorbar.ax.set_title(
            "Acquisition order · " + (
                "Shot ID" if hasattr(self.image_processing, "sources") else "Image number"
            ),
            fontsize=10,
        )
        self.shot_colorbar.ax.tick_params(labelsize=9)
        shot_grid = grid[1, 1:].subgridspec(1, 3, wspace=0.38)
        self.shot_axes = {
            field: self.fig.add_subplot(shot_grid[0, index])
            for index, field in enumerate(("N", "CtrX", "CtrY"))
        }
        self.axes = [self.ax_profiles, self.ax_linear_nk, *self.shot_axes.values()]

        controls = grid[:, 0].get_position(self.fig)
        control_left, control_bottom = controls.x0, controls.y0
        control_width, control_height = controls.width, controls.height

        def control_axes(
            x_fraction: float,
            y_fraction: float,
            width_fraction: float,
            height_fraction: float,
        ) -> Any:
            return self.fig.add_axes([
                control_left + x_fraction * control_width,
                control_bottom + y_fraction * control_height,
                width_fraction * control_width,
                height_fraction * control_height,
            ])

        self.fig.text(
            control_left + control_width / 2,
            control_bottom + 0.93 * control_height,
            "Controls",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
        )

        self.low_sigma_slider = _PreviewSlider(
            control_axes(0.05, 0.83, 0.90, 0.043),
            r"Lower $\sigma$",
            0.0,
            6.0,
            valinit=3.0,
            valstep=0.1,
            valfmt="%.1f",
            initcolor="none",
            **_SLIDER_STYLE,
        )
        self.high_sigma_slider = _PreviewSlider(
            control_axes(0.05, 0.75, 0.90, 0.043),
            r"Upper $\sigma$",
            0.0,
            6.0,
            valinit=3.0,
            valstep=0.1,
            valfmt="%.1f",
            initcolor="none",
            **_SLIDER_STYLE,
        )
        self.max_image_slider = _PreviewSlider(
            control_axes(0.05, 0.67, 0.90, 0.043),
            "Max shot ID" if hasattr(self.image_processing, "sources") else "Max image",
            self.min_image_number,
            self.max_image_number,
            valinit=self.max_image_number,
            valstep=1,
            valfmt="%d",
            initcolor="none",
            **_SLIDER_STYLE,
        )
        for slider in (self.low_sigma_slider, self.high_sigma_slider, self.max_image_slider):
            slider.label.set(position=(0, 1.05), ha="left", fontsize=10)
            slider.valtext.set(position=(1, 1.05), ha="right", fontsize=10)

        self.range_panel = control_axes(0.02, 0.275, 0.96, 0.355)
        self.range_panel.set_facecolor(_GUI_THEME["figure.facecolor"])
        self.range_panel.set_xticks([])
        self.range_panel.set_yticks([])
        self.range_panel.set_title("Momentum plot ranges", fontsize=10, pad=4)
        for x, label in ((0.545, "Min"), (0.825, "Max")):
            self.fig.text(
                control_left + x * control_width, control_bottom + 0.61 * control_height,
                label, ha="center", va="center", fontsize=9,
            )

        def range_row(label: str, y_fraction: float) -> Tuple[TextBox, TextBox]:
            self.fig.text(
                control_left + 0.06 * control_width,
                control_bottom + y_fraction * control_height,
                label,
                ha="left",
                va="center",
                fontsize=9,
            )
            boxes = (
                _text_box(control_axes(0.42, y_fraction - 0.0275, 0.25, 0.055), "", initial="auto"),
                _text_box(control_axes(0.70, y_fraction - 0.0275, 0.25, 0.055), "", initial="auto"),
            )
            return boxes

        self.k_min_box, self.k_max_box = range_row(_K_LABEL, 0.545)
        self.log_nk_y_min_box, self.log_nk_y_max_box = range_row(r"$n_k$ (log)", 0.475)
        self.linear_nk_y_min_box, self.linear_nk_y_max_box = range_row(r"$n_k$ (linear)", 0.405)
        self.btn_apply_plot_ranges = _button(control_axes(0.05, 0.305, 0.42, 0.045), "Apply ranges")
        self.btn_reset_plot_ranges = _button(control_axes(0.53, 0.305, 0.42, 0.045), "Reset ranges")

        self.btn_prev = _button(control_axes(0.02, 0.163, 0.46, 0.075), "Previous")
        self.btn_next = _button(control_axes(0.52, 0.163, 0.46, 0.075), "Next")
        self.btn_reset_group = _button(control_axes(0.02, 0.093, 0.46, 0.040), "Unblank group")
        self.btn_stop = _button(control_axes(0.52, 0.093, 0.46, 0.040), "Stop pipeline")
        self.btn_load = _button(control_axes(0.02, 0.005, 0.46, 0.058), "Load JSON")
        self.btn_save = _button(control_axes(0.52, 0.005, 0.46, 0.058), "Save and close", primary=True)
        for button in (self.btn_prev, self.btn_next, self.btn_load, self.btn_save):
            button.label.set_fontsize(12)

        self.low_sigma_slider.connect_preview(self._on_sigma_changed)
        self.high_sigma_slider.connect_preview(self._on_sigma_changed)
        self.max_image_slider.connect_preview(self._on_max_image_changed)
        self.btn_apply_plot_ranges.on_clicked(self._apply_plot_ranges)
        self.btn_reset_plot_ranges.on_clicked(self._reset_plot_ranges)
        self.btn_prev.on_clicked(self._prev_group)
        self.btn_next.on_clicked(self._next_group)
        self.btn_reset_group.on_clicked(self._reset_group)
        self.btn_load.on_clicked(self._load_blanks)
        self.btn_stop.on_clicked(self._stop_pipeline)
        self.btn_save.on_clicked(self._save_and_close)
        self.fig.canvas.mpl_connect("pick_event", self._on_pick)
        self.group_title = self.fig.suptitle("", x=0.04, y=0.96, ha="left", fontsize=16)
        self.blank_count_text = self.fig.text(0.04, 0.905, "", fontsize=11)
        self.fig.legend(
            [Line2D([], [], color=_ACCENT), Line2D([], [], color=_EXCLUDED, linestyle="--")],
            ["Kept", "Removed"],
            loc="upper right", bbox_to_anchor=(0.97, 0.95), ncol=2, frameon=False,
        )

        self._recalculate_sigma_blanks()
        self._refresh_plot()

    def _current_group(self) -> ParameterGroup:
        return self.groups[self.group_idx]

    def _effective_blanks(self) -> List[int]:
        auto_blanks = set().union(*self.sigma_blanks_by_group.values())
        return sorted(
            self.manual_blanks
            | (auto_blanks - self.manual_includes)
            | self._cutoff_blanks()
        )

    def _cutoff_blanks(self) -> set[int]:
        """Images after the global image-number cutoff are always blanked."""
        return {
            inum
            for group in self.groups
            for inum in group.run_numbers
            if inum > self.max_image_number
        }

    def _effective_group_blanks(self, group: ParameterGroup) -> set[int]:
        """Return exclusions for a group after manual overrides are applied."""
        return self.manual_blanks | (
            self.sigma_blanks_by_group[group.key] - self.manual_includes
        ) | self._cutoff_blanks()

    def _calc_sigma_blanks(self, group: ParameterGroup, low_sigma: float, high_sigma: float) -> set[int]:
        # Known exclusions must not bias the atom-number statistics. Automatic outliers
        # remain in this population so recalculation is a single sigma pass,
        # rather than progressively clipping more shots on every GUI action.
        run_numbers = [inum for inum in group.run_numbers
                       if inum not in self.manual_blanks and inum <= self.max_image_number]
        if len(run_numbers) < 2:
            return set()
        values = np.array([self.image_processing[inum]["calc"]["N"] for inum in run_numbers], dtype=float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))
        if std <= 0:
            return set()
        lower = mean - low_sigma * std
        upper = mean + high_sigma * std
        return {inum for inum, value in zip(run_numbers, values) if value < lower or value > upper}

    def _recalculate_sigma_blanks(self) -> None:
        low_sigma, high_sigma = self.sigma_thresholds
        self.sigma_blanks_by_group = {
            group.key: self._calc_sigma_blanks(group, low_sigma, high_sigma)
            for group in self.groups
        }

    @mpl.rc_context(_GUI_THEME)
    def _refresh_plot(self) -> None:
        group = self._current_group()
        params = group.as_dict()
        group_blanks = self._effective_group_blanks(group)
        plot_context = (self.group_idx, self.k_range, self.log_nk_y_range, self.linear_nk_y_range)
        if plot_context == self._plotted_group:
            self._update_blank_styles(group_blanks)
            self.fig.canvas.draw_idle()
            return
        self._plotted_group = plot_context

        self.artist_to_inum.clear()
        for axis in self.axes:
            axis.clear()
            _style_plot(axis)

        self.ax_profiles.set_title("Momentum distributions · log scale")
        self.ax_profiles.set_xlabel(_K_LABEL)
        self.ax_profiles.set_ylabel(_NK_LABEL)
        self.ax_profiles.set_xscale("log")
        self.ax_profiles.set_yscale("log")

        self.ax_linear_nk.set_title("Momentum distributions · linear scale")
        self.ax_linear_nk.set_xlabel(_K_LABEL)
        self.ax_linear_nk.set_ylabel(_NK_LABEL)
        self.ax_linear_nk.set_xscale("log")
        self.ax_linear_nk.set_yscale("linear")

        shot_axis_label = r"$i$ (shot ID)" if hasattr(self.image_processing, "sources") else r"$i$ (image number)"
        metric_labels = {
            "N": ("Atom number", r"$N$ (atoms)"),
            "CtrX": ("Fitted centre · horizontal", r"$x_{\mathrm{ctr}}$"),
            "CtrY": ("Fitted centre · vertical", r"$y_{\mathrm{ctr}}$"),
        }
        for field, axis in self.shot_axes.items():
            title, label = metric_labels[field]
            axis.set_title(title)
            axis.set_xlabel(shot_axis_label)
            axis.set_ylabel(label)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if hasattr(self.image_processing, "sources"):
            def source_coordinate(x, y):
                shot_id = int(round(x))
                source = self.image_processing.sources.get(str(shot_id))
                if source is None:
                    return f"shot ID={x:.1f}, y={y:.4g}"
                return f"shot {shot_id}: {source['run']}, image {source['image_number']} | y={y:.4g}"

            for axis in self.shot_axes.values():
                axis.format_coord = source_coordinate

        shot_values = {field: [] for field in self.shot_axes}
        x_values = group.run_numbers
        first, last = min(x_values), max(x_values)
        norm = mpl.colors.Normalize(first, last) if first != last else mpl.colors.Normalize(first - .5, first + .5)
        self.shot_colorbar.mappable.set_norm(norm)
        ticks = np.linspace(first, last, min(5, last - first + 1))
        self.shot_colorbar.set_ticks(np.rint(ticks).astype(int))
        self._shot_colors = {inum: _SEQUENCE_COLORS(norm(inum)) for inum in x_values}

        for inum in group.run_numbers:
            data = self.image_processing[inum]
            k_vals = _ensure_numeric_array(data["k"])
            nk_vals = _ensure_numeric_array(data["nk"])
            calc = data["calc"]
            valid_log = np.isfinite(k_vals) & np.isfinite(nk_vals) & (k_vals > 0) & (nk_vals > 0)
            valid_linear = np.isfinite(k_vals) & np.isfinite(nk_vals) & (k_vals > 0)
            profile_line, = self.ax_profiles.plot(
                k_vals[valid_log],
                nk_vals[valid_log],
                picker=5,
            )
            linear_profile_line, = self.ax_linear_nk.plot(
                k_vals[valid_linear],
                nk_vals[valid_linear],
                picker=5,
            )
            self.artist_to_inum[profile_line] = inum
            self.artist_to_inum[linear_profile_line] = inum
            for field, axis in self.shot_axes.items():
                try:
                    value = float(calc[field])
                except (KeyError, ValueError):
                    # Older ds exports can omit the centre columns.
                    value = np.nan
                shot_values[field].append(value)
                if np.isfinite(value):
                    point, = axis.plot(inum, value, "o", linestyle="None", markersize=6, picker=5)
                    self.artist_to_inum[point] = inum

        for field, axis in self.shot_axes.items():
            axis.plot(x_values, shot_values[field], color="0.6", alpha=0.4)
        sources = getattr(self.image_processing, "sources", {})
        source_ids = sorted(int(shot_id) for shot_id in sources)
        for left_id, right_id in zip(source_ids, source_ids[1:]):
            if sources[str(left_id)]["run"] == sources[str(right_id)]["run"]:
                continue
            # Use the full dataset's boundary, even when this group contains
            # only a few of the shots on either side of it.
            boundary = (left_id + right_id) / 2
            if x_values and min(x_values) < boundary < max(x_values):
                for axis in self.shot_axes.values():
                    axis.axvline(
                        boundary, color="0.5", alpha=0.3,
                        linewidth=0.8, linestyle="--", zorder=0,
                    )
        for axis, y_range in (
            (self.ax_profiles, self.log_nk_y_range),
            (self.ax_linear_nk, self.linear_nk_y_range),
        ):
            if self.k_range is not None:
                axis.set_xlim(_resolve_plot_limits(axis.xaxis, self.k_range))
            if y_range is not None:
                axis.set_ylim(_resolve_plot_limits(axis.yaxis, y_range))

        title = ", ".join(f"{k}={v}" for k, v in params.items())
        self.group_title.set_text(f"Group {self.group_idx + 1}/{len(self.groups)} · {title}")
        self._update_blank_styles(group_blanks, force=True)
        if self.final_status_text is not None:
            self.final_status_text.remove()
        self.final_status_text = None
        if group.key in self.excluded_from_final_group_keys:
            self.final_status_text = self.fig.text(
                0.5,
                0.855,
                "Not included in final patching",
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
                color="red",
            )
        self.fig.canvas.draw_idle()

    def _update_blank_styles(self, group_blanks: set[int], *, force: bool = False) -> None:
        changed = self._plotted_blanks ^ group_blanks
        for artist, inum in self.artist_to_inum.items():
            if not force and inum not in changed:
                continue
            removed = inum in group_blanks
            color = _EXCLUDED if removed else self._shot_colors[inum]
            artist.set(color=color, alpha=0.8 if removed else 0.95, zorder=2 if removed else 3)
            if artist.get_marker() == "o":
                artist.set(markeredgecolor=color, markerfacecolor="white" if removed else color)
            else:
                artist.set(linestyle="--" if removed else "-", linewidth=1.0 if removed else 1.4)
        self._plotted_blanks = group_blanks
        shots = self._current_group().run_numbers
        count = sum(inum in group_blanks for inum in shots)
        self.blank_count_text.set_text(f"{count} of {len(shots)} images removed")

    def _on_pick(self, event: Any) -> None:
        inum = self.artist_to_inum.get(event.artist)
        if inum is None:
            return
        if inum in self._cutoff_blanks():
            return
        mouse_event = getattr(event, "mouseevent", None)
        if mouse_event is not None and mouse_event is self._last_pick_mouse_event:
            return
        self._last_pick_mouse_event = mouse_event
        if inum in self._effective_blanks():
            self.manual_blanks.discard(inum)
            # Restoring a known blank changes the reference population and may
            # make this shot an automatic outlier. Honor the explicit include.
            self.manual_includes.add(inum)
        else:
            self.manual_blanks.add(inum)
            self.manual_includes.discard(inum)
        self._recalculate_sigma_blanks()
        self._refresh_plot()

    def _on_sigma_changed(self, _: float) -> None:
        self.sigma_thresholds = (
            float(self.low_sigma_slider.val),
            float(self.high_sigma_slider.val),
        )
        self._recalculate_sigma_blanks()
        self._refresh_plot()

    def _on_max_image_changed(self, value: float) -> None:
        self.max_image_number = int(round(value))
        self._recalculate_sigma_blanks()
        self._refresh_plot()

    def _apply_plot_ranges(self, _: Any) -> None:
        """Apply all requested momentum-plot axis ranges at once."""
        try:
            k_range = _read_plot_limits(
                self.k_min_box, self.k_max_box, "k", positive=True
            )
            log_range = _read_plot_limits(
                self.log_nk_y_min_box,
                self.log_nk_y_max_box,
                "log n(k)",
                positive=True,
            )
            linear_range = _read_plot_limits(
                self.linear_nk_y_min_box,
                self.linear_nk_y_max_box,
                "linear n(k)",
                positive=False,
            )
        except ValueError as exc:
            self.range_panel.set_title(str(exc), fontsize=7, color="red", pad=4)
            self.fig.canvas.draw_idle()
            return
        self.k_range, self.log_nk_y_range, self.linear_nk_y_range = k_range, log_range, linear_range
        self.range_panel.set_title("Momentum plot ranges", fontsize=10, color=_GUI_THEME["text.color"], pad=4)
        self._refresh_plot()

    def _reset_plot_ranges(self, _: Any) -> None:
        self.k_range = None
        self.log_nk_y_range = None
        self.linear_nk_y_range = None
        self.k_min_box.set_val("auto")
        self.k_max_box.set_val("auto")
        self.log_nk_y_min_box.set_val("auto")
        self.log_nk_y_max_box.set_val("auto")
        self.linear_nk_y_min_box.set_val("auto")
        self.linear_nk_y_max_box.set_val("auto")
        self.range_panel.set_title("Momentum plot ranges", fontsize=10, color=_GUI_THEME["text.color"], pad=4)
        self._refresh_plot()

    def _prev_group(self, _: Any) -> None:
        self.group_idx = (self.group_idx - 1) % len(self.groups)
        self._refresh_plot()

    def _next_group(self, _: Any) -> None:
        self.group_idx = (self.group_idx + 1) % len(self.groups)
        self._refresh_plot()

    def _reset_group(self, _: Any) -> None:
        group = self._current_group()
        for inum in group.run_numbers:
            self.manual_blanks.discard(inum)
            self.manual_includes.discard(inum)
        self._recalculate_sigma_blanks()
        self._refresh_plot()

    @staticmethod
    def _set_slider_silently(slider: Slider, value: float) -> None:
        """Update a control while importing JSON without redrawing per field."""
        eventson = slider.eventson
        slider.eventson = False
        try:
            slider.set_val(value)
        finally:
            slider.eventson = eventson

    def _load_blanks(self, _: Any) -> None:
        try:
            path = _choose_json_file(self.output_dir, "Load blanks JSON")
            if not path:
                return
            payload = _load_json_file(path, "blanks")
            blank_numbers = _load_blank_numbers(payload, self.image_processing)
            known_images = {inum for group in self.groups for inum in group.run_numbers}
            self.manual_blanks = set(blank_numbers) & known_images
            # Import the saved decisions, not obsolete sigma/cutoff controls.
            # Freeze current automatic suggestions so loading is exact; users
            # can still click images or reset/recalculate selections afterward.
            self.max_image_number = int(self.max_image_slider.valmax)
            self._set_slider_silently(self.max_image_slider, self.max_image_number)
            self._recalculate_sigma_blanks()
            self.manual_includes = set().union(*self.sigma_blanks_by_group.values()) - self.manual_blanks
            self._refresh_plot()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.range_panel.set_title(f"Could not load JSON: {exc}", fontsize=7, color="red", pad=4)
            self.fig.canvas.draw_idle()

    def save(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        outpath = self.output_dir / "blanks.json"
        payload = _blank_payload(self.image_processing, self._effective_blanks())
        outpath.write_text(json.dumps(payload, indent=2))
        return outpath

    def _save_and_close(self, _: Any) -> None:
        self.save()
        plt.close(self.fig)

    def _stop_pipeline(self, _: Any) -> None:
        self.stop_pipeline = True
        plt.close(self.fig)

    def launch(self) -> List[int]:
        plt.show()
        if self.stop_pipeline:
            raise SystemExit("Pipeline stopped by user.")
        self.save()
        return self._effective_blanks()


def _default_detuning_selections(profiles):
    selections = {}
    for profile in profiles:
        k = profile.k[np.isfinite(profile.k) & (profile.k > 0)]
        if k.size:
            selections[profile.group.key] = {
                "enabled": bool(profile.included_in_final),
                "k_min": float(k.min()), "k_max": float(k.max()),
            }
    return selections


def _read_detuning_settings(payload):
    """Accept both legacy factor-only files and versioned selection files."""
    if not isinstance(payload, dict):
        raise ValueError("Detuning settings must be a JSON object.")
    factors = {str(k): float(v) for k, v in payload.get("scale_factors", payload).items()}
    if any(not np.isfinite(v) or v <= 0 for v in factors.values()):
        raise ValueError("Scale factors must be finite and positive.")
    selections = payload.get("selections", {}) if "scale_factors" in payload else {}
    if not isinstance(selections, dict):
        raise ValueError("Detuning selections must be a mapping.")
    validated = {}
    for key, item in selections.items():
        if (not isinstance(item, dict) or not isinstance(item.get("enabled"), bool)
                or "k_min" not in item or "k_max" not in item):
            raise ValueError("Each detuning selection requires an enabled boolean.")
        low, high = float(item["k_min"]), float(item["k_max"])
        if not np.isfinite([low, high]).all() or not 0 < low <= high:
            raise ValueError("Detuning k ranges must be finite, positive and ordered.")
        validated[key] = {"enabled": item["enabled"], "k_min": low, "k_max": high}
    return factors, validated


def _combine_largest_tof(profiles, selections, tof_parameter, detuning_parameter,
                         reference_detuning, *, report: _Progress = _ignore_progress):
    """Pool selected shots at the largest TOF, retaining them for final binning."""
    result = []
    patch_sets = _group_for_patching(profiles, tof_parameter, detuning_parameter)
    for _, members in _progress_items(patch_sets, report, "Combining detunings by patch set"):
        largest = max(float(p.group.as_dict()[tof_parameter]) for p in members)
        selected, ranges, shots = [], {}, []
        largest_members = []
        for profile in members:
            if float(profile.group.as_dict()[tof_parameter]) != largest:
                result.append(profile)
                continue
            largest_members.append(profile)
            setting = selections[profile.group.key]
            if not setting["enabled"]:
                continue
            low, high = setting["k_min"], setting["k_max"]
            masked_shots = []
            if profile.shot_profiles is None:
                raise ValueError("Combining detunings requires individual shot profiles; recompute averages.")
            for k, nk in profile.shot_profiles:
                mask = (k >= low) & (k <= high)
                masked_shots.append((k[mask].copy(), nk[mask].copy()))
            selected.append(replace(profile, included_in_final=True, shot_profiles=masked_shots))
            shots.extend(masked_shots)
            ranges[_patch_range_key(profile.group.as_dict(), tof_parameter, detuning_parameter)] = (low, high)
        if not selected:
            continue
        try:
            k, nk, err, counts = _patch_profiles(selected, ranges, tof_parameter, detuning_parameter)
        except ValueError as exc:
            if str(exc).startswith("No valid points"):
                continue
            raise
        params = tuple((name, reference_detuning if name == detuning_parameter else value)
                       for name, value in largest_members[0].group.params)
        numbers = [n for profile in selected for n in profile.run_numbers]
        result.append(AveragedProfile(ParameterGroup(params, tuple(numbers)), numbers,
                                      k, nk, err, counts, shot_profiles=shots))
    return result


class DetuningRescaleGUI:
    @mpl.rc_context(_GUI_THEME)
    def __init__(
        self,
        averaged_profiles: Sequence[AveragedProfile],
        detuning_parameter: str,
        non_detuned_value: Any,
        output_dir: Path,
        sort_parameter: Optional[str] = None,
        tof_parameter: str = "ToF",
    ):
        self.tof_parameter = tof_parameter
        self.detuning_parameter = detuning_parameter
        self.non_detuned_value = non_detuned_value
        self.output_dir = output_dir
        self.stop_pipeline = False
        self.all_profiles = list(averaged_profiles)
        self.sort_parameter = sort_parameter
        self.selections = _default_detuning_selections(self.all_profiles)
        self.selection_widgets = []
        self.selection_controls = {}

        # map profile params -> profile for lookup
        self.profile_map: Dict[Tuple[Tuple[str, Any], ...], AveragedProfile] = {
            profile.group.params: profile for profile in self.all_profiles
        }
        # pairs: list of (detuned_profile, reference_profile)
        self.pairs = self._build_pairs()
        # Saved scales are keyed by detuning value (one scale per detuning).
        self.confirmed_scales: Dict[Any, float] = {}
        # Each comparison contains all detunings with the same reference
        # (TOF and every other non-detuning parameter must match).
        grouped = {}
        for detuned, reference in self.pairs:
            grouped.setdefault(reference.group.params, []).append((detuned, reference))
        # Include groups without a reference so their selection is still editable.
        represented = {p.group.params for pairs in grouped.values() for pair in pairs for p in pair}
        for profile in self.all_profiles:
            if profile.group.params not in represented:
                key = tuple((n, v) for n, v in profile.group.params if n != self.detuning_parameter)
                grouped.setdefault(key, []).append((profile, profile))
        eligible = set()
        for _, profiles in _group_for_patching(self.all_profiles, tof_parameter, detuning_parameter):
            largest = max(float(p.group.as_dict()[tof_parameter]) for p in profiles)
            highest = [p for p in profiles if float(p.group.as_dict()[tof_parameter]) == largest]
            if len({p.group.as_dict()[detuning_parameter] for p in highest}) > 1:
                eligible.update(p.group.key for p in highest)
        self.comparisons = [pairs for pairs in grouped.values()
                            if pairs[0][0].group.key in eligible]
        self.comparison_idx = 0
        self.current_scales: Dict[Any, float] = {}
        self.scale_boxes: Dict[Any, TextBox] = {}
        self.scale_labels = []

        max_detunings = max((len(group) for group in self.comparisons), default=1)
        self.fig, self.ax = plt.subplots(figsize=(17, max(8, 4 + 1.2 * max_detunings)))
        self.fig.subplots_adjust(bottom=0.31, top=0.92, right=0.55)
        self.status_text = self.fig.text(0.06, 0.275, "", color="tab:green")
        self.ax.set_xscale("log")
        self.ax.set_yscale("log")
        self.ax.set_xlabel(_K_LABEL)
        self.ax.set_ylabel(_NK_LABEL)

        self.fig.text(0.58, 0.94, "Detunings — scale: Enter to preview, Confirm to save", fontsize=9)
        self.btn_confirm = _button(self.fig.add_axes([0.25, 0.17, 0.18, 0.055]), "Confirm", primary=True)
        self.btn_prev = _button(self.fig.add_axes([0.45, 0.17, 0.13, 0.055]), "Previous")
        self.btn_next = _button(self.fig.add_axes([0.60, 0.17, 0.13, 0.055]), "Next")
        self.btn_save = _button(self.fig.add_axes([0.83, 0.17, 0.09, 0.055]), "Save and close", primary=True)

        # Put labels above the text boxes so they cannot be clipped by them.
        for x_position, label in (
            (0.06, r"$k_{\min}$"), (0.20, r"$k_{\max}$"),
            (0.34, r"$n_k$ min"), (0.48, r"$n_k$ max"),
        ):
            self.fig.text(x_position, 0.115, label, ha="left", va="bottom")
        self.xmin_box = _text_box(self.fig.add_axes([0.06, 0.055, 0.12, 0.045]), "", initial="auto")
        self.xmax_box = _text_box(self.fig.add_axes([0.20, 0.055, 0.12, 0.045]), "", initial="auto")
        self.ymin_box = _text_box(self.fig.add_axes([0.34, 0.055, 0.12, 0.045]), "", initial="auto")
        self.ymax_box = _text_box(self.fig.add_axes([0.48, 0.055, 0.12, 0.045]), "", initial="auto")
        self.btn_apply_limits = _button(self.fig.add_axes([0.63, 0.055, 0.10, 0.045]), "Apply limits")
        self.btn_reset_limits = _button(self.fig.add_axes([0.74, 0.055, 0.08, 0.045]), "Reset limits")
        self.btn_load = _button(self.fig.add_axes([0.83, 0.055, 0.09, 0.045]), "Load JSON")
        self.btn_stop = _button(self.fig.add_axes([0.72, 0.125, 0.20, 0.03]), "Stop pipeline")
        # callbacks
        self.btn_confirm.on_clicked(self._confirm_scale)
        self.btn_prev.on_clicked(self._prev_comparison)
        self.btn_next.on_clicked(self._next_comparison)
        self.btn_stop.on_clicked(self._stop_pipeline)
        self.btn_save.on_clicked(self._save_and_close)
        self.btn_apply_limits.on_clicked(self._apply_limits)
        self.btn_reset_limits.on_clicked(self._reset_limits)
        self.btn_load.on_clicked(self._load_scale_factors)

        self._default_ylim = (100.0, 1e8)
        # persistent user-specified limits (None means not set)
        self.user_xlim: _PlotLimits = None
        self.user_ylim: _PlotLimits = None

        self._refresh_plot()

    def _apply_limits(self, _: Any) -> None:
        self._refresh_plot(keep_preview=True, validate_limits=True)

    def _reset_limits(self, _: Any) -> None:
        for box in (self.xmin_box, self.xmax_box, self.ymin_box, self.ymax_box):
            box.set_val("auto")
        self._apply_limits(None)

    def _build_pairs(self) -> List[Tuple[AveragedProfile, AveragedProfile]]:
        pairs: List[Tuple[AveragedProfile, AveragedProfile]] = []
        for profile in self.all_profiles:
            params = profile.group.as_dict()
            if params.get(self.detuning_parameter) == self.non_detuned_value:
                continue

            reference_params = []
            for name, value in profile.group.params:
                if name == self.detuning_parameter:
                    reference_params.append((name, self.non_detuned_value))
                else:
                    reference_params.append((name, value))
            reference_key = tuple(reference_params)
            reference_profile = self.profile_map.get(reference_key)
            if reference_profile is None:
                continue
            pairs.append((profile, reference_profile))

        # Sort pairs by the requested sort_parameter (if provided) so user sees a sensible order
        if self.sort_parameter is not None:
            def sort_key(pair: Tuple[AveragedProfile, AveragedProfile]):
                params = pair[0].group.as_dict()
                return params.get(self.sort_parameter, 0)
            pairs.sort(key=sort_key)
        else:
            pairs.sort(key=lambda pair: pair[0].group.key)
        return pairs

    def _estimate_initial_scale(
        self,
        detuned: AveragedProfile,
        reference: AveragedProfile,
    ) -> float:
        # Estimate ratio detuned->reference on overlapping k points
        det_on_ref = _interp_to_reference_grid(reference.k, detuned.k, detuned.nk)
        valid = np.isfinite(det_on_ref) & (det_on_ref > 0) & np.isfinite(reference.nk) & (reference.nk > 0)
        if np.sum(valid) < 3:
            return 1.0
        ratio = reference.nk[valid] / det_on_ref[valid]
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        if ratio.size == 0:
            return 1.0
        return float(np.median(ratio))

    def _initial_scale_for_detuning(self, detuning_value: Any) -> float:
        # compute initial median of estimated scales across all pairs with this detuning
        estimates = []
        for detuned, reference in self.pairs:
            params = detuned.group.as_dict()
            if params.get(self.detuning_parameter) != detuning_value:
                continue
            est = self._estimate_initial_scale(detuned, reference)
            if np.isfinite(est) and est > 0:
                estimates.append(est)
        if not estimates:
            return 1.0
        return float(np.median(estimates))

    def _confirmed_scale_for_detuning(self, detuning_value: Any) -> Optional[float]:
        """Look up a loaded/confirmed factor despite numeric key formatting differences."""
        if detuning_value in self.confirmed_scales:
            return float(self.confirmed_scales[detuning_value])
        for saved_detuning, factor in self.confirmed_scales.items():
            try:
                if float(saved_detuning) == float(detuning_value):
                    return float(factor)
            except (TypeError, ValueError):
                continue
        return None

    def _current_comparison(self) -> List[Tuple[AveragedProfile, AveragedProfile]]:
        return self.comparisons[self.comparison_idx]

    def _reset_scale_controls(self) -> None:
        for box in self.scale_boxes.values():
            box.disconnect_events()
            box.ax.remove()
        for label in self.scale_labels:
            label.remove()
        self.scale_boxes = {}
        self.scale_labels = []
        self.current_scales = {}
        self._reset_selection_controls()

    def _comparison_profiles(self):
        profiles = {p.group.key: p for pair in self._current_comparison() for p in pair}
        def order(profile):
            value = profile.group.as_dict()[self.detuning_parameter]
            try:
                return (0, float(value))
            except (TypeError, ValueError):
                return (1, str(value))
        return sorted(profiles.values(), key=order)

    def _reset_selection_controls(self):
        for widget in self.selection_widgets:
            widget.disconnect_events()
            widget.ax.remove()
        self.selection_widgets = []
        self.selection_controls = {}
        profiles = self._comparison_profiles()
        params = profiles[0].group.as_dict()
        other = {n: v for n, v in params.items() if n not in (self.tof_parameter, self.detuning_parameter)}
        largest = max(float(p.group.as_dict()[self.tof_parameter]) for p in self.all_profiles
                      if all(p.group.as_dict()[n] == v for n, v in other.items()))
        is_largest = float(params[self.tof_parameter]) == largest
        spacing = min(.15, .6 / len(profiles))
        row_scale = spacing / .15
        for index, profile in enumerate(profiles):
            key = profile.group.key
            setting = self.selections[key]
            y = .86 - index * spacing
            detuning = profile.group.as_dict()[self.detuning_parameter]
            color = _DETUNING_COLORS[index % len(_DETUNING_COLORS)]
            label = f"{self.detuning_parameter}={detuning}"
            if is_largest:
                check = CheckButtons(self.fig.add_axes([.60, y, .21, .035 * row_scale]),
                                     [label], [setting["enabled"]])
                check.labels[0].set_color(color)
            else:
                self.scale_labels.append(self.fig.text(.62, y + .01, label, color=color, fontsize=10))
            if detuning != self.non_detuned_value:
                scale = self._confirmed_scale_for_detuning(detuning)
                if scale is None:
                    scale = self._initial_scale_for_detuning(detuning)
                self.current_scales[detuning] = scale
                box = _text_box(self.fig.add_axes([.87, y, .08, .035 * row_scale]),
                              "Scale ", initial=f"{scale:.6g}")
                box.on_submit(lambda text: self._preview_scale())
                self.scale_boxes[detuning] = box
            if not is_largest:
                continue
            bounds = _default_detuning_selections([profile])[key]
            lo = min(bounds["k_min"], setting["k_min"])
            hi = max(bounds["k_max"], setting["k_max"])
            slider = _PreviewRangeSlider(
                self.fig.add_axes([.63, y - .037 * row_scale, .32, .035 * row_scale]), "",
                np.log10(lo), np.log10(hi if hi > lo else lo * 1.01),
                valinit=np.log10([setting["k_min"], setting["k_max"]]), valfmt="",
                **_SLIDER_STYLE,
            )
            slider.valtext.set_visible(False)
            low = _text_box(
                self.fig.add_axes([.66, y - .076 * row_scale, .10, .032 * row_scale]),
                r"$k_{\min}$", initial=_format_k(setting["k_min"]),
            )
            high = _text_box(
                self.fig.add_axes([.85, y - .076 * row_scale, .10, .032 * row_scale]),
                r"$k_{\max}$", initial=_format_k(setting["k_max"]),
            )
            def toggle(_, key=key, check=check):
                self.selections[key]["enabled"] = bool(check.get_status()[0])
                self._refresh_plot(keep_preview=True)
            def update_range(a, b, key=key, low=low, high=high):
                self.selections[key].update(k_min=float(a), k_max=float(b))
                for box, value in ((low, a), (high, b)):
                    _show_k(box, value)
                self._refresh_plot(keep_preview=True)

            def slide(values, key=key, bounds=bounds, update=update_range):
                # A logarithmic round-trip can move an untouched endpoint just
                # inside the data. Preserve it exactly; snap slider extremes to
                # the original data bounds so endpoint samples remain inclusive.
                endpoints = []
                for log_value, name in zip(values, ("k_min", "k_max")):
                    value = float(10 ** log_value)
                    for candidate in (self.selections[key][name], bounds[name]):
                        if log_value == np.log10(candidate):
                            value = candidate
                            break
                    endpoints.append(value)
                update(*endpoints)

            def submit(text, endpoint, key=key, slider=slider, update=update_range):
                if text.strip() == _format_k(self.selections[key][endpoint]):
                    return
                try:
                    a = float(text) if endpoint == "k_min" else self.selections[key]["k_min"]
                    b = float(text) if endpoint == "k_max" else self.selections[key]["k_max"]
                    if not np.isfinite([a, b]).all() or not 0 < a <= b:
                        raise ValueError
                    slider.ax.set_xlim(min(slider.valmin, np.log10(a)), max(slider.valmax, np.log10(b)))
                    slider.valmin = min(slider.valmin, np.log10(a))
                    slider.valmax = max(slider.valmax, np.log10(b))
                    slider.eventson = False
                    slider.set_val(np.log10([a, b]))
                    slider.eventson = True
                    update(a, b)
                except ValueError:
                    self.status_text.set_text("k ranges must be finite, positive and ordered.")
                    self.fig.canvas.draw_idle()
            check.on_clicked(toggle)
            slider.connect_preview(slide)
            low.on_submit(lambda text, submit=submit: submit(text, "k_min"))
            high.on_submit(lambda text, submit=submit: submit(text, "k_max"))
            self.selection_widgets.extend([check, slider, low, high])
            self.selection_controls[key] = (check, slider, low, high)

    @mpl.rc_context(_GUI_THEME)
    def _refresh_plot(self, keep_preview: bool = False, *, validate_limits: bool = False) -> None:
        try:
            xlim = _read_plot_limits(self.xmin_box, self.xmax_box, "k", positive=True)
            ylim = _read_plot_limits(self.ymin_box, self.ymax_box, "n(k)", positive=True)
        except ValueError as exc:
            if validate_limits:
                self.status_text.set_text(str(exc))
                self.status_text.set_color("tab:red")
                self.fig.canvas.draw_idle()
                return
        else:
            self.user_xlim, self.user_ylim = xlim, ylim
            if validate_limits:
                self.status_text.set_text("")

        self.ax.clear()
        _style_plot(self.ax)
        self.ax.set_xscale("log")
        self.ax.set_yscale("log")
        self.ax.set_xlabel(_K_LABEL)
        self.ax.set_ylabel(_NK_LABEL)

        if not self.comparisons:
            self.ax.text(0.5, 0.5, "No detuned/reference pairs found.", ha="center", va="center")
            self.fig.canvas.draw_idle()
            return

        pairs = self._current_comparison()
        reference = pairs[0][1]
        if not keep_preview:
            self._reset_scale_controls()

        profiles = self._comparison_profiles()
        for index, profile in enumerate(profiles):
            detuning = profile.group.as_dict()[self.detuning_parameter]
            scale = self.current_scales.get(detuning, 1.0)
            color = _DETUNING_COLORS[index % len(_DETUNING_COLORS)]
            label = f"{self.detuning_parameter}={detuning}"
            label += " (reference)" if detuning == self.non_detuned_value else f" (×{scale:.6g})"
            mask = np.ones(profile.k.shape, dtype=bool)
            if profile.group.key in self.selection_controls:
                setting = self.selections[profile.group.key]
                mask &= (profile.k >= setting["k_min"]) & (profile.k <= setting["k_max"])
                if not setting["enabled"]:
                    continue
            k = profile.k[mask]
            nk = profile.nk[mask] * scale
            self.ax.loglog(k, nk, "o-", ms=3, label=label, color=color)
            if profile.stderr is not None:
                err = profile.stderr[mask] * scale
                self.ax.fill_between(k, nk - err, nk + err, color=color, alpha=.2)

        default_xlim = (min(np.nanmin(profile.k) for profile in profiles),
                        max(np.nanmax(profile.k) for profile in profiles))

        self.ax.set_xlim(_resolve_plot_limits(self.ax.xaxis, self.user_xlim, default_xlim))
        self.ax.set_ylim(_resolve_plot_limits(self.ax.yaxis, self.user_ylim, self._default_ylim))

        title = ", ".join(f"{k}={v}" for k, v in reference.group.params
                          if k != self.detuning_parameter)
        self.ax.set_title(f"Comparison {self.comparison_idx + 1}/{len(self.comparisons)} | {title}")
        if self.ax.lines:
            self.ax.legend(loc="best")
        self.fig.canvas.draw_idle()

    def _preview_scale(self) -> bool:
        if not self.comparisons:
            return False
        try:
            scales = {detuning: float(box.text.strip())
                      for detuning, box in self.scale_boxes.items()}
            if any(not np.isfinite(value) or value <= 0 for value in scales.values()):
                raise ValueError
        except ValueError:
            self.status_text.set_text("Scale factors must be finite, positive numbers.")
            self.status_text.set_color("tab:red")
            self.fig.canvas.draw_idle()
            return False
        self.current_scales = scales
        self.status_text.set_text("Preview — press Confirm to save these factors.")
        self.status_text.set_color("tab:green")
        self._refresh_plot(keep_preview=True)
        return True

    def _confirm_scale(self, _: Any) -> None:
        if not self._preview_scale():
            return
        self.confirmed_scales.update(self.current_scales)
        self.status_text.set_text("Confirmed factors for all displayed detunings (shared across TOFs).")
        self.fig.canvas.draw_idle()

    def _prev_comparison(self, _: Any) -> None:
        self._move_comparison(-1)

    def _next_comparison(self, _: Any) -> None:
        self._move_comparison(1)

    def _move_comparison(self, step: int) -> None:
        if not self.comparisons:
            return
        self.comparison_idx = (self.comparison_idx + step) % len(self.comparisons)
        self.status_text.set_text("")
        self._refresh_plot()

    def _load_scale_factors(self, _: Any) -> None:
        try:
            path = _choose_json_file(self.output_dir, "Load detuning scale factors")
            if not path:
                return
            payload = _load_json_file(path, "detuning rescale factors")
            if not isinstance(payload, dict):
                raise ValueError("Scale-factor JSON must contain a mapping of detunings to factors.")
            loaded, selections = _read_detuning_settings(payload)
            self.selections.update({k: v for k, v in selections.items() if k in self.selections})
            if any(not np.isfinite(factor) or factor <= 0 for factor in loaded.values()):
                raise ValueError("Scale factors must be finite, positive numbers.")

            available_detunings = {
                profile.group.as_dict().get(self.detuning_parameter)
                for profile in self.all_profiles
            }
            matched_factors: Dict[Any, float] = {}
            for detuning in available_detunings:
                if detuning == self.non_detuned_value:
                    continue
                factor = loaded.get(str(detuning))
                if factor is None:
                    # Saved JSON keys sometimes differ only in numeric display,
                    # such as -55 versus -55.0.  Match those values by number.
                    try:
                        numeric_detuning = float(detuning)
                        factor = next(
                            (
                                candidate_factor
                                for saved_detuning, candidate_factor in loaded.items()
                                if float(saved_detuning) == numeric_detuning
                            ),
                            None,
                        )
                    except (TypeError, ValueError):
                        pass
                if factor is not None:
                    matched_factors[detuning] = factor
            self.confirmed_scales = matched_factors
            self._refresh_plot()
            message = f"Loaded {len(matched_factors)} matching detuning scale factor(s)."
            self.status_text.set_text(message)
            self.status_text.set_color("tab:green")
            self.fig.canvas.draw_idle()
        except (OSError, RuntimeError, ValueError) as exc:
            self.status_text.set_text(f"Could not load JSON: {exc}")
            self.status_text.set_color("tab:red")
            self.fig.canvas.draw_idle()

    def _detuning_scale_factors(self) -> Dict[Any, float]:
        # Return a mapping detuning_value -> factor, shared across all other parameters.
        factors: Dict[Any, float] = {}
        detuning_values = {
            profile.group.as_dict().get(self.detuning_parameter)
            for profile in self.all_profiles
        }
        for detuning_value in detuning_values:
            if detuning_value == self.non_detuned_value:
                factor = 1.0
            elif (confirmed_scale := self._confirmed_scale_for_detuning(detuning_value)) is not None:
                factor = confirmed_scale
            else:
                # Use the same default shown in every comparison. Estimating
                # from only the first pair silently changes the scale on save.
                factor = self._initial_scale_for_detuning(detuning_value)
            factors[detuning_value] = factor
        return factors

    def save(self) -> Tuple[Path, Dict[Any, float]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        factors = self._detuning_scale_factors()
        outpath = self.output_dir / "detuning_rescale_factors.json"
        json_payload = {"version": 2, "scale_factors": {str(d): f for d, f in factors.items()},
                        "selections": self.selections}
        outpath.write_text(json.dumps(json_payload, indent=2))
        return outpath, factors

    def _save_and_close(self, _: Any) -> None:
        self.save()
        plt.close(self.fig)

    def _stop_pipeline(self, _: Any) -> None:
        self.stop_pipeline = True
        plt.close(self.fig)

    def launch(self) -> Dict[Any, float]:
        if self.comparisons:
            plt.show()
        else:
            plt.close(self.fig)
        if self.stop_pipeline:
            raise SystemExit("Pipeline stopped by user.")
        _, factors = self.save()
        return factors


class PatchRangesGUI:
    @mpl.rc_context(_GUI_THEME)
    def __init__(
        self,
        patch_sets: Sequence[Tuple[Tuple[Tuple[str, Any], ...], List[AveragedProfile]]],
        tof_parameter: str,
        detuning_parameter: str,
        output_dir: Path,
        range_parameters: Sequence[str] = (),
    ):
        self.patch_sets = list(patch_sets)
        self.tof_parameter = tof_parameter
        self.detuning_parameter = detuning_parameter
        self.output_dir = output_dir
        self.range_parameters = tuple(
            name
            for name in range_parameters
            if name not in (tof_parameter, detuning_parameter)
        )
        self.patch_idx = 0
        self.stop_pipeline = False

        self.combo_bounds = self._compute_combo_bounds()
        self.validity_ranges: Dict[str, Tuple[float, float]] = dict(self.combo_bounds)
        # Present time of flight first. Detuning still distinguishes internal keys
        # for legacy ranges and for series that were not combined upstream.
        self.combo_keys = sorted(
            sorted(
                self.combo_bounds,
                key=lambda key: self._sortable_value(self.combo_values[key][0]),
            ),
            key=lambda key: self._sortable_value(self.combo_values[key][1]),
            reverse=True,
        )
        self.combo_labels = {}
        for label, keys in self._keys_by_label.items():
            for index, key in enumerate(keys, 1):
                self.combo_labels[key] = label if len(keys) == 1 else f"{label} · series {index}"
        self.combo_colors = {
            combo_key: _sequence_color(index, len(self.combo_keys))
            for index, combo_key in enumerate(reversed(self.combo_keys))
        }
        self.selected_combo = self.combo_keys[0] if self.combo_keys else ""
        self.nk_y_limits: _PlotLimits = None
        self.k2nk_y_limits: _PlotLimits = None

        self.fig, (self.ax, self.ax_k2nk) = plt.subplots(1, 2, figsize=(18, 9))
        self.fig.subplots_adjust(bottom=0.38, left=0.06, right=0.88, top=0.72, wspace=0.28)
        self.fig.text(
            0.06,
            0.955,
            f"Patch validity ranges · Select {self._range_label()}",
            fontsize=15,
            weight="bold",
            color="#1f2937",
        )
        self._build_combo_selector()
        self.patch_set_title = self.fig.text(0.42, 0.735, "", ha="center", fontsize=14, weight="bold")
        self.status_text = self.fig.text(0.06, 0.082, "", color="tab:green")
        self.shared_legend: Optional[Any] = None
        self.box_radius_um = 21.0

        self.slider_ax_min = self.fig.add_axes([0.087, 0.260, 0.473, 0.044])
        self.slider_ax_max = self.fig.add_axes([0.087, 0.214, 0.473, 0.044])
        self.fig.text(0.59, 0.315, r"$\mu\mathrm{m}^{-1}$")
        self.k_min_box = _text_box(self.fig.add_axes([0.59, 0.262, 0.07, 0.04]), "", initial="")
        self.k_max_box = _text_box(self.fig.add_axes([0.59, 0.217, 0.07, 0.04]), "", initial="")
        self.fig.text(0.68, 0.280, "or set to", color="#374151")
        self.fig.text(0.68, 0.235, "or set to", color="#374151")
        self.k_min_box_radii_box = _text_box(
            self.fig.add_axes([0.76, 0.262, 0.05, 0.04]), "", initial="3"
        )
        self.k_max_box_radii_box = _text_box(
            self.fig.add_axes([0.76, 0.217, 0.05, 0.04]), "", initial="7"
        )
        self.fig.text(0.82, 0.280, "box radii", color="#374151")
        self.fig.text(0.82, 0.235, "box radii", color="#374151")
        self.btn_set_k_min_from_radii = _button(
            self.fig.add_axes([0.89, 0.262, 0.05, 0.04]), "Set"
        )
        self.btn_set_k_max_from_radii = _button(
            self.fig.add_axes([0.89, 0.217, 0.05, 0.04]), "Set"
        )
        self.slider_min: Optional[Slider] = None
        self.slider_max: Optional[Slider] = None
        self.k_min_box.on_submit(self._on_k_min_text_submit)
        self.k_max_box.on_submit(self._on_k_max_text_submit)
        self.k_min_box_radii_box.on_submit(self._on_k_min_box_radii_submit)
        self.k_max_box_radii_box.on_submit(self._on_k_max_box_radii_submit)
        self.btn_set_k_min_from_radii.on_clicked(self._set_k_min_from_box_radii)
        self.btn_set_k_max_from_radii.on_clicked(self._set_k_max_from_box_radii)
        self._build_sliders_for_combo(self.selected_combo)

        self.fig.text(0.06, 0.20, r"$n_k$ y limits (log)", color="#374151")
        self.fig.text(0.33, 0.20, r"$k^2 n_k$ y limits (linear)", color="#374151")
        self.nk_y_min_box = _text_box(self.fig.add_axes([0.06, 0.157, 0.12, 0.03]), "min", initial="auto")
        self.nk_y_max_box = _text_box(self.fig.add_axes([0.06, 0.117, 0.12, 0.03]), "max", initial="auto")
        self.k2nk_y_min_box = _text_box(self.fig.add_axes([0.33, 0.157, 0.12, 0.03]), "min", initial="auto")
        self.k2nk_y_max_box = _text_box(self.fig.add_axes([0.33, 0.117, 0.12, 0.03]), "max", initial="auto")
        self.btn_apply_y_limits = _button(self.fig.add_axes([0.50, 0.157, 0.12, 0.03]), "Apply y limits")
        self.btn_auto_y_limits = _button(self.fig.add_axes([0.50, 0.117, 0.12, 0.03]), "Auto y limits")
        self.fig.text(0.66, 0.175, "Box radius (μm)", color="#374151")
        self.box_radius_box = _text_box(self.fig.add_axes([0.78, 0.157, 0.08, 0.03]), "", initial="21")
        self.btn_set_box_radius = _button(self.fig.add_axes([0.88, 0.157, 0.06, 0.03]), "Set")
        self.box_radius_box.on_submit(self._set_box_radius)
        self.btn_set_box_radius.on_clicked(self._set_box_radius)
        self.nk_y_min_box.on_submit(self._apply_y_limits)
        self.nk_y_max_box.on_submit(self._apply_y_limits)
        self.k2nk_y_min_box.on_submit(self._apply_y_limits)
        self.k2nk_y_max_box.on_submit(self._apply_y_limits)
        self.btn_apply_y_limits.on_clicked(self._apply_y_limits)
        self.btn_auto_y_limits.on_clicked(self._reset_y_limits)

        self.btn_prev = _button(self.fig.add_axes([0.06, 0.02, 0.15, 0.05]), "Previous set")
        self.btn_next = _button(self.fig.add_axes([0.23, 0.02, 0.15, 0.05]), "Next set")
        self.btn_load = _button(self.fig.add_axes([0.40, 0.02, 0.15, 0.045]), "Load ranges")
        self.btn_stop = _button(self.fig.add_axes([0.58, 0.02, 0.15, 0.045]), "Stop pipeline")
        self.btn_save = _button(self.fig.add_axes([0.76, 0.02, 0.12, 0.045]), "Save and close", primary=True)
        self.btn_prev.on_clicked(self._prev_set)
        self.btn_next.on_clicked(self._next_set)
        self.btn_load.on_clicked(self._load_ranges)
        self.btn_stop.on_clicked(self._stop_pipeline)
        self.btn_save.on_clicked(self._save_and_close)

        self._refresh_plot()

    def _build_combo_selector(self) -> None:
        """Create a compact grid of large buttons for selecting a series."""
        self.combo_buttons: Dict[str, Button] = {}
        if not self.combo_keys:
            return

        columns = min(4, max(1, ceil(sqrt(len(self.combo_keys)))))
        rows = ceil(len(self.combo_keys) / columns)
        left, bottom, width, height = 0.06, 0.775, 0.88, 0.15
        gap_x, gap_y = 0.01, min(0.012, height / (4 * rows))
        button_width = (width - gap_x * (columns - 1)) / columns
        button_height = (height - gap_y * (rows - 1)) / rows
        for index, combo_key in enumerate(self.combo_keys):
            row, column = divmod(index, columns)
            x = left + column * (button_width + gap_x)
            y = bottom + (rows - 1 - row) * (button_height + gap_y)
            button = _button(
                self.fig.add_axes([x, y, button_width, button_height]),
                self.combo_labels[combo_key],
            )
            button.on_clicked(lambda _, key=combo_key: self._on_combo_selected(key))
            self.combo_buttons[combo_key] = button
        self._update_combo_button_styles()

    def _update_combo_button_styles(self) -> None:
        for combo_key, button in self.combo_buttons.items():
            selected = combo_key == self.selected_combo
            # Button restores ``color`` after mouse events, so update that
            # property too; changing only the axes facecolor flashes briefly.
            button.color = _ACCENT if selected else "#e6edf6"
            button.hovercolor = "#1a437f" if selected else "#d3e1f3"
            button.ax.set_facecolor(button.color)
            button.label.set_color("white" if selected else "#1f2937")

    def _compute_combo_bounds(self) -> Dict[str, Tuple[float, float]]:
        bounds: Dict[str, Tuple[float, float]] = {}
        self.combo_values: Dict[str, Tuple[Any, Any]] = {}
        self._keys_by_label: Dict[str, List[str]] = {}
        for _, profiles in self.patch_sets:
            for profile in profiles:
                params = profile.group.as_dict()
                combo_key = self._combo_key(params)
                self.combo_values[combo_key] = (
                    params[self.detuning_parameter],
                    params[self.tof_parameter],
                )
                kmin = float(np.nanmin(profile.k))
                kmax = float(np.nanmax(profile.k))
                if combo_key not in bounds:
                    bounds[combo_key] = (kmin, kmax)
                    label = ", ".join(
                        f"{name}={params[name]}" for name in (self.tof_parameter, *self.range_parameters)
                    )
                    self._keys_by_label.setdefault(label, []).append(combo_key)
                else:
                    low, high = bounds[combo_key]
                    bounds[combo_key] = (min(low, kmin), max(high, kmax))
        return bounds

    @staticmethod
    def _sortable_value(value: Any) -> Tuple[int, Any]:
        """Sort numerical parameter values numerically, with a text fallback."""
        try:
            return (0, float(value))
        except (TypeError, ValueError):
            return (1, str(value))

    def _combo_key(self, params: Dict[str, Any]) -> str:
        return _patch_range_key(
            params,
            tof_parameter=self.tof_parameter,
            detuning_parameter=self.detuning_parameter,
            range_parameters=self.range_parameters,
        )

    def _range_label(self) -> str:
        return ", ".join((self.tof_parameter, *self.range_parameters))

    @mpl.rc_context(_GUI_THEME)
    def _build_sliders_for_combo(self, combo_key: str) -> None:
        for slider in (self.slider_min, self.slider_max):
            if slider is not None:
                slider.disconnect_events()
        self.slider_ax_min.clear()
        self.slider_ax_max.clear()
        if combo_key == "":
            return
        low, high = self.combo_bounds[combo_key]
        current_low, current_high = self.validity_ranges[combo_key]

        if low <= 0 or high <= 0:
            raise ValueError("Patch validity ranges require strictly positive k values.")
        log_low, log_high = np.log10((low, high))
        if log_low == log_high:
            log_high = log_low + 0.01

        self.slider_min = _PreviewSlider(
            self.slider_ax_min,
            r"$k_{\min}$",
            log_low,
            log_high,
            valinit=np.log10(current_low),
            initcolor="none",
            **_SLIDER_STYLE,
        )
        self.slider_max = _PreviewSlider(
            self.slider_ax_max,
            r"$k_{\max}$",
            log_low,
            log_high,
            valinit=np.log10(current_high),
            initcolor="none",
            **_SLIDER_STYLE,
        )
        # The editable fields beside the sliders show the physical k values;
        # hide Slider's duplicate log-coordinate readout.
        self.slider_min.valtext.set_visible(False)
        self.slider_max.valtext.set_visible(False)
        self._update_slider_value_labels()
        self.slider_min.connect_preview(self._on_slider_change)
        self.slider_max.connect_preview(self._on_slider_change)

    def _update_slider_value_labels(self) -> None:
        """Show physical k values while the slider positions use log10(k)."""
        for slider, box in ((self.slider_min, self.k_min_box),
                            (self.slider_max, self.k_max_box)):
            if slider is not None:
                _show_k(box, self._slider_k_value(slider))

    def _slider_k_value(self, slider: Slider) -> float:
        low, high = self.combo_bounds[self.selected_combo]
        if low == high or slider.val <= slider.valmin:
            return low
        if slider.val >= slider.valmax:
            return high
        return float(10 ** slider.val)

    def _set_k_limit_from_text(self, value_text: str, is_minimum: bool) -> None:
        if self.selected_combo == "" or self.slider_min is None or self.slider_max is None:
            return
        slider = self.slider_min if is_minimum else self.slider_max
        if value_text.strip() == _format_k(self._slider_k_value(slider)):
            return
        try:
            value = float(value_text)
        except ValueError:
            value = float("nan")
        self._set_k_limit(value, is_minimum)

    def _set_k_limit(self, value: float, is_minimum: bool) -> None:
        slider = self.slider_min if is_minimum else self.slider_max
        bound_low, bound_high = self.combo_bounds[self.selected_combo]
        other_value = self._slider_k_value(self.slider_max if is_minimum else self.slider_min)
        valid_order = value <= other_value if is_minimum else value >= other_value
        if not np.isfinite(value) or not bound_low <= value <= bound_high or not valid_order:
            self.status_text.set_text(
                f"Enter a k value within {_format_k(bound_low)}–{_format_k(bound_high)} μm⁻¹ "
                "and keep the limits in order."
            )
            self.status_text.set_color("tab:red")
            self._update_slider_value_labels()
            self.fig.canvas.draw_idle()
            return
        self.status_text.set_text("")
        slider.set_val(np.log10(value))

    def _on_k_min_text_submit(self, value_text: str) -> None:
        self._set_k_limit_from_text(value_text, is_minimum=True)

    def _on_k_max_text_submit(self, value_text: str) -> None:
        self._set_k_limit_from_text(value_text, is_minimum=False)

    def _set_box_radius(self, _: Any) -> None:
        try:
            box_radius = float(self.box_radius_box.text)
        except ValueError:
            box_radius = float("nan")
        if not np.isfinite(box_radius) or box_radius <= 0:
            self.status_text.set_text("Box radius must be a positive number of μm.")
            self.status_text.set_color("tab:red")
            self.fig.canvas.draw_idle()
            return
        self.box_radius_um = box_radius
        self.box_radius_box.set_val(f"{box_radius:.6g}")
        self.status_text.set_text(f"Box radius set to {box_radius:.6g} μm.")
        self.status_text.set_color("tab:green")
        self.fig.canvas.draw_idle()

    def _set_k_limit_from_box_radii(self, radii_text: str, is_minimum: bool) -> None:
        if self.selected_combo == "" or self.slider_min is None or self.slider_max is None:
            return
        try:
            box_radii = float(radii_text)
            tof = float(self.combo_values[self.selected_combo][1])
        except (KeyError, TypeError, ValueError):
            box_radii = float("nan")
            tof = float("nan")
        if not np.isfinite(box_radii) or box_radii <= 0 or not np.isfinite(tof) or tof <= 0:
            self.status_text.set_text("Box radii and ToF must both be positive numbers.")
            self.status_text.set_color("tab:red")
            self.fig.canvas.draw_idle()
            return
        k_value = 0.613526 * box_radii * self.box_radius_um / tof
        self._set_k_limit(k_value, is_minimum)

    def _on_k_min_box_radii_submit(self, radii_text: str) -> None:
        self._set_k_limit_from_box_radii(radii_text, is_minimum=True)

    def _on_k_max_box_radii_submit(self, radii_text: str) -> None:
        self._set_k_limit_from_box_radii(radii_text, is_minimum=False)

    def _set_k_min_from_box_radii(self, _: Any) -> None:
        self._on_k_min_box_radii_submit(self.k_min_box_radii_box.text)

    def _set_k_max_from_box_radii(self, _: Any) -> None:
        self._on_k_max_box_radii_submit(self.k_max_box_radii_box.text)

    def _on_slider_change(self, _: float) -> None:
        if self.selected_combo == "" or self.slider_min is None or self.slider_max is None:
            return
        low = self._slider_k_value(self.slider_min)
        high = self._slider_k_value(self.slider_max)
        if low > high:
            low, high = high, low
        # Slider positions are stored as log10(k).  Converting an untouched
        # endpoint back with 10**x can differ from the original k value by a
        # few floating-point bits, excluding the first/last sample from an
        # otherwise inclusive range.
        bound_low, bound_high = self.combo_bounds[self.selected_combo]
        if np.isclose(low, bound_low, rtol=1e-12, atol=0.0):
            low = bound_low
        if np.isclose(high, bound_high, rtol=1e-12, atol=0.0):
            high = bound_high
        self.validity_ranges[self.selected_combo] = (low, high)
        self._update_slider_value_labels()
        self._refresh_plot()

    def _on_combo_selected(self, combo_key: str) -> None:
        self.selected_combo = combo_key
        self._update_combo_button_styles()
        self._build_sliders_for_combo(combo_key)
        self._refresh_plot()

    def _apply_y_limits(self, _: Any) -> None:
        try:
            nk_limits = _read_plot_limits(self.nk_y_min_box, self.nk_y_max_box, "n(k)", positive=True)
            k2nk_limits = _read_plot_limits(self.k2nk_y_min_box, self.k2nk_y_max_box, "k²n(k)", positive=False)
        except ValueError as exc:
            self.status_text.set_text(f"Could not apply y limits: {exc}")
            self.status_text.set_color("tab:red")
            self.fig.canvas.draw_idle()
            return
        self.nk_y_limits, self.k2nk_y_limits = nk_limits, k2nk_limits
        self.status_text.set_text("Applied y limits." if self.nk_y_limits or self.k2nk_y_limits else "Using automatic y limits.")
        self.status_text.set_color("tab:green")
        self._refresh_plot()

    def _reset_y_limits(self, _: Any) -> None:
        self.nk_y_limits = None
        self.k2nk_y_limits = None
        self.nk_y_min_box.set_val("auto")
        self.nk_y_max_box.set_val("auto")
        self.k2nk_y_min_box.set_val("auto")
        self.k2nk_y_max_box.set_val("auto")
        self.status_text.set_text("Using automatic y limits.")
        self.status_text.set_color("tab:green")
        self._refresh_plot()

    def _import_validity_ranges(self, path: str) -> Tuple[int, int]:
        """Load matching ranges from a saved patch-validity-ranges JSON file."""
        payload = _load_json_file(path, "patch validity ranges")
        if not isinstance(payload, dict):
            raise ValueError("Patch-ranges JSON must contain a mapping of combinations to k ranges.")

        imported = 0
        skipped = 0
        for combo_key, values in payload.items():
            if combo_key not in self.combo_bounds:
                skipped += 1
                continue
            try:
                range_low = float(values["k_min"])
                range_high = float(values["k_max"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Each patch range must contain numeric 'k_min' and 'k_max' values."
                ) from exc
            if not np.isfinite(range_low) or not np.isfinite(range_high) or range_low <= 0 or range_high <= 0:
                raise ValueError("Patch range limits must be finite, strictly positive numbers.")
            if range_low > range_high:
                raise ValueError("Each patch range's k_min must be less than or equal to k_max.")

            available_low, available_high = self.combo_bounds[combo_key]
            range_low = max(range_low, available_low)
            range_high = min(range_high, available_high)
            if range_low > range_high:
                skipped += 1
                continue
            self.validity_ranges[combo_key] = (range_low, range_high)
            imported += 1
        return imported, skipped

    def _choose_ranges_file(self) -> str:
        return _choose_json_file(self.output_dir, "Load patch validity ranges")

    def _load_ranges(self, _: Any) -> None:
        """Choose and import saved ranges without closing the review GUI."""
        try:
            path = self._choose_ranges_file()
            if not path:
                return

            imported, skipped = self._import_validity_ranges(path)
        except (OSError, RuntimeError, ValueError) as exc:
            self.status_text.set_text(f"Could not load ranges: {exc}")
            self.status_text.set_color("tab:red")
            self.fig.canvas.draw_idle()
            return

        self._build_sliders_for_combo(self.selected_combo)
        self._refresh_plot()
        message = f"Loaded {imported} range{'s' if imported != 1 else ''}."
        if skipped:
            message += f" Skipped {skipped} unmatched or out-of-range entr{'ies' if skipped != 1 else 'y'}."
        self.status_text.set_text(message)
        self.status_text.set_color("tab:green")
        self.fig.canvas.draw_idle()

    def _current_patch_set(self) -> Tuple[Tuple[Tuple[str, Any], ...], List[AveragedProfile]]:
        return self.patch_sets[self.patch_idx]

    @staticmethod
    def _auto_log_y_limits(values: Sequence[np.ndarray]) -> Optional[Tuple[float, float]]:
        """Calculate log-scale limits from data values, deliberately excluding errors."""
        positive = [array[np.isfinite(array) & (array > 0)] for array in values]
        positive = [array for array in positive if array.size]
        if not positive:
            return None
        low = float(min(np.min(array) for array in positive))
        high = float(max(np.max(array) for array in positive))
        if np.isclose(low, high):
            return low / 2.0, high * 2.0
        padding = (high / low) ** 0.06
        return low / padding, high * padding

    @staticmethod
    def _auto_linear_y_limits(values: Sequence[np.ndarray]) -> Optional[Tuple[float, float]]:
        """Calculate linear-scale limits from data values, deliberately excluding errors."""
        finite = [array[np.isfinite(array)] for array in values]
        finite = [array for array in finite if array.size]
        if not finite:
            return None
        low = float(min(np.min(array) for array in finite))
        high = float(max(np.max(array) for array in finite))
        padding = 0.06 * (high - low)
        if padding == 0:
            padding = max(abs(low), 1.0) * 0.06
        return low - padding, high + padding

    def _apply_y_axis_limits(
        self,
        nk_values: Sequence[np.ndarray],
        k2nk_values: Sequence[np.ndarray],
    ) -> None:
        nk_limits = _resolve_plot_limits(self.ax.yaxis, self.nk_y_limits, self._auto_log_y_limits(nk_values))
        k2nk_limits = _resolve_plot_limits(
            self.ax_k2nk.yaxis, self.k2nk_y_limits, self._auto_linear_y_limits(k2nk_values),
        )
        if nk_limits is not None:
            self.ax.set_ylim(nk_limits)
        if k2nk_limits is not None:
            self.ax_k2nk.set_ylim(k2nk_limits)

    @mpl.rc_context(_GUI_THEME)
    def _refresh_plot(self) -> None:
        if self.shared_legend is not None:
            self.shared_legend.remove()
            self.shared_legend = None
        self.ax.clear()
        self.ax_k2nk.clear()
        _style_plot(self.ax)
        _style_plot(self.ax_k2nk)
        self.ax.set_xscale("log")
        self.ax.set_yscale("log")
        self.ax.set_xlabel(_K_LABEL)
        self.ax.set_ylabel(_NK_LABEL)
        self.ax_k2nk.set_xlabel(_K_LABEL)
        self.ax_k2nk.set_ylabel(_K2NK_LABEL)

        if not self.patch_sets:
            self.patch_set_title.set_text("No data for patching")
            self.ax.text(0.5, 0.5, "No data for patching.", ha="center", va="center")
            self.ax_k2nk.text(0.5, 0.5, "No data for patching.", ha="center", va="center")
            self.fig.canvas.draw_idle()
            return

        other_params, profiles = self._current_patch_set()
        # Draw unselected profiles first, then redraw the selected profile last.
        # This gives it the highest z-order even where curves overlap.
        ordered_profiles = sorted(
            profiles,
            key=lambda profile: self._combo_key(profile.group.as_dict()) == self.selected_combo,
        )
        nk_values: List[np.ndarray] = []
        k2nk_values: List[np.ndarray] = []
        legend_by_tof = {}
        included_tofs = set()
        for profile in ordered_profiles:
            params = profile.group.as_dict()
            combo_key = self._combo_key(params)
            low, high = self.validity_ranges[combo_key]
            linewidth = 2.8 if combo_key == self.selected_combo else 1.4
            zorder = 3 if combo_key == self.selected_combo else 2
            in_valid_range = _in_k_range(profile.k, low, high)
            if np.any(in_valid_range):
                included_in_final = profile.included_in_final
                tof = params[self.tof_parameter]
                if included_in_final:
                    included_tofs.add(tof)
                k_values = profile.k[in_valid_range]
                nk_values_for_profile = profile.nk[in_valid_range]
                errors = np.abs(profile.stderr[in_valid_range])
                k2nk_values_for_profile = k_values ** 2 * nk_values_for_profile
                nk_values.append(nk_values_for_profile)
                k2nk_values.append(k2nk_values_for_profile)
                handle = self.ax.errorbar(
                    k_values,
                    nk_values_for_profile,
                    yerr=errors,
                    fmt=".-" if included_in_final else ".--",
                    linewidth=linewidth,
                    elinewidth=max(0.6, linewidth * 0.5),
                    capsize=2,
                    color=self.combo_colors[combo_key],
                    zorder=zorder,
                    alpha=1.0 if included_in_final else 0.35,
                )
                legend_by_tof.setdefault(tof, []).append(handle)
                self.ax_k2nk.errorbar(
                    k_values,
                    k2nk_values_for_profile,
                    yerr=k_values ** 2 * errors,
                    fmt=".-" if included_in_final else ".--",
                    linewidth=linewidth,
                    elinewidth=max(0.6, linewidth * 0.5),
                    capsize=2,
                    color=self.combo_colors[combo_key],
                    zorder=zorder,
                    alpha=1.0 if included_in_final else 0.35,
                )

        other_text = ", ".join(f"{k}={v}" for k, v in other_params)
        title = f"Patch set {self.patch_idx + 1}/{len(self.patch_sets)}"
        if other_text:
            title += f" | {other_text}"
        self.patch_set_title.set_text(title)
        self._apply_y_axis_limits(nk_values, k2nk_values)
        if legend_by_tof:
            tofs = sorted(legend_by_tof, key=self._sortable_value, reverse=True)
            self.shared_legend = self.fig.legend(
                [tuple(legend_by_tof[tof]) for tof in tofs],
                [f"{self.tof_parameter}={tof}" for tof in tofs],
                loc="center left",
                bbox_to_anchor=(0.89, 0.56),
                fontsize=9,
                handler_map={tuple: HandlerTuple(ndivide=None)},
            )
            for tof, label in zip(tofs, self.shared_legend.get_texts()):
                if tof not in included_tofs:
                    label.set_color("tab:red")
        self.fig.canvas.draw_idle()

    def _prev_set(self, _: Any) -> None:
        if not self.patch_sets:
            return
        self.patch_idx = (self.patch_idx - 1) % len(self.patch_sets)
        self._refresh_plot()

    def _next_set(self, _: Any) -> None:
        if not self.patch_sets:
            return
        self.patch_idx = (self.patch_idx + 1) % len(self.patch_sets)
        self._refresh_plot()

    def save(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        outpath = self.output_dir / "patch_validity_ranges.json"
        payload = {
            key: {"k_min": values[0], "k_max": values[1]}
            for key, values in self.validity_ranges.items()
        }
        outpath.write_text(json.dumps(payload, indent=2))
        return outpath

    def _save_and_close(self, _: Any) -> None:
        self.save()
        plt.close(self.fig)

    def _stop_pipeline(self, _: Any) -> None:
        self.stop_pipeline = True
        plt.close(self.fig)

    def launch(self) -> Dict[str, Tuple[float, float]]:
        plt.show()
        if self.stop_pipeline:
            raise SystemExit("Pipeline stopped by user.")
        self.save()
        return dict(self.validity_ranges)


def _group_for_patching(
    profiles: Iterable[AveragedProfile],
    tof_parameter: str,
    detuning_parameter: str,
) -> List[Tuple[Tuple[Tuple[str, Any], ...], List[AveragedProfile]]]:
    grouped: Dict[Tuple[Tuple[str, Any], ...], List[AveragedProfile]] = {}
    for profile in profiles:
        other_params = tuple(
            (name, value)
            for name, value in profile.group.params
            if name not in (tof_parameter, detuning_parameter)
        )
        grouped.setdefault(other_params, []).append(profile)

    out = []
    for key, grouped_profiles in grouped.items():
        grouped_profiles.sort(
            key=lambda p: (
                p.group.as_dict()[tof_parameter],
                p.group.as_dict()[detuning_parameter],
            )
        )
        out.append((key, grouped_profiles))
    out.sort(key=lambda item: item[0])
    return out


def _patch_range_key(
    params: Dict[str, Any],
    tof_parameter: str,
    detuning_parameter: str,
    range_parameters: Sequence[str] = (),
) -> str:
    """Return the saved-range key for a profile's patching configuration."""
    names = (tof_parameter, detuning_parameter, *range_parameters)
    return ", ".join(f"{name}={params[name]}" for name in names)


def _patch_profiles(
    profiles: Sequence[AveragedProfile],
    validity_ranges: Dict[str, Tuple[float, float]],
    tof_parameter: str,
    detuning_parameter: str,
    range_parameters: Sequence[str] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use the lowest-TOF valid sampling grid available in each k range."""
    all_k: List[float] = []
    contributing_profiles = []
    grids_by_tof: Dict[float, List[np.ndarray]] = {}

    for profile in profiles:
        if not profile.included_in_final:
            continue
        params = profile.group.as_dict()
        combo_key = _patch_range_key(
            params,
            tof_parameter=tof_parameter,
            detuning_parameter=detuning_parameter,
            range_parameters=range_parameters,
        )
        if combo_key in validity_ranges:
            k_low, k_high = validity_ranges[combo_key]
        else:
            # JSON files from before range parameters were added used only
            # (ToF, detuning).  Keep those reusable when no more-specific
            # range has been selected yet.
            legacy_key = _patch_range_key(
                params,
                tof_parameter=tof_parameter,
                detuning_parameter=detuning_parameter,
            )
            try:
                k_low, k_high = validity_ranges[legacy_key]
            except KeyError as exc:
                raise KeyError(
                    f"No patch validity range for '{combo_key}'."
                ) from exc
        valid = (
            np.isfinite(profile.k)
            & np.isfinite(profile.nk)
            & np.isfinite(profile.stderr)
            & _in_k_range(profile.k, k_low, k_high)
            & (profile.k > 0)
            & np.isfinite(profile.n_shots_per_point)
            & (profile.n_shots_per_point > 0)
        )
        if np.any(valid):
            tof = float(params[tof_parameter])
            # Keep separate contiguous valid runs so masked gaps can use
            # another TOF's grid instead of being treated as covered.
            order = np.argsort(profile.k)
            valid_indices = np.flatnonzero(valid[order])
            runs = np.split(valid_indices, np.flatnonzero(np.diff(valid_indices) > 1) + 1)
            grids_by_tof.setdefault(tof, []).extend(
                np.unique(profile.k[order[run]]) for run in runs
            )
        all_k.extend(profile.k[valid].tolist())
        if np.any(valid):
            contributing_profiles.append((profile, k_low, k_high))

    if not all_k:
        raise ValueError("No valid points available after applying patch validity ranges.")

    reference_grids = []
    covered_ranges = []
    for tof in sorted(grids_by_tof):
        grids = grids_by_tof[tof]
        for grid in grids:
            uncovered = np.ones(grid.size, dtype=bool)
            for low, high in covered_ranges:
                uncovered &= (grid < low) | (grid > high)
            reference_grids.append(grid[uncovered])
        # Equal-TOF detunings share priority. Add their coverage only after
        # all their grids have been considered, keeping input order irrelevant.
        covered_ranges.extend((grid[0], grid[-1]) for grid in grids)

    centers = np.unique(np.concatenate(reference_grids))
    num_bins = centers.size
    boundaries = centers[:-1] + np.diff(centers) / 2.0
    # Preserve shot identity: multiple momentum samples from one shot yield
    # one value, regardless of that shot's sampling density.
    values_by_bin: List[List[float]] = [[] for _ in range(num_bins)]
    for profile, k_low, k_high in contributing_profiles:
        if profile.shot_profiles is None:
            raise ValueError(
                "Final binning requires individual shot profiles; recompute averaged profiles."
            )
        for shot_k, shot_nk in profile.shot_profiles:
            shot_k = np.asarray(shot_k, dtype=float)
            shot_nk = np.asarray(shot_nk, dtype=float)
            valid = (
                np.isfinite(shot_k) & np.isfinite(shot_nk)
                & (shot_k > 0) & _in_k_range(shot_k, k_low, k_high)
            )
            # Midpoint ties belong to the higher bin, as before.
            bin_ids = np.searchsorted(boundaries, shot_k[valid], side="right")
            counts = np.bincount(bin_ids, minlength=num_bins)
            sums = np.bincount(bin_ids, weights=shot_nk[valid], minlength=num_bins)
            for bin_idx in np.flatnonzero(counts):
                values_by_bin[bin_idx].append(float(sums[bin_idx] / counts[bin_idx]))

    out_k: List[float] = []
    out_nk: List[float] = []
    out_err: List[float] = []
    out_count: List[int] = []
    for bin_idx, values in enumerate(values_by_bin):
        if not values:
            continue
        count = len(values)
        out_k.append(float(centers[bin_idx]))
        out_nk.append(float(np.mean(values)))
        out_err.append(float(np.std(values, ddof=1) / np.sqrt(count)) if count > 1 else 0.0)
        out_count.append(count)

    return (
        np.array(out_k, dtype=float),
        np.array(out_nk, dtype=float),
        np.array(out_err, dtype=float),
        np.array(out_count, dtype=int),
    )


class MomentumDistributionPipeline:
    _show_processing_progress = False

    def __init__(
        self,
        data_directory: Optional[str] = None,
        data_suffix: Optional[str] = None,
        run_parameters: Optional[RunParameters] = None,
        output_directory: Optional[str] = None,
        *,
        runs: Optional[Sequence[PipelineRun]] = None,
        sort_parameter: Optional[str] = None,
        detuning_parameter: str = "detuning",
        tof_parameter: str = "ToF",
        detuning_activation_times: Optional[Dict[Any, Tuple[float, float]]] = None,
        detuning_activation_conditions: Optional[Sequence[Dict[str, Any]]] = None,
        activation_time_parameter: Optional[str] = None,
        two_d: bool = False,
        blanks_json: Optional[str] = None,
        blanks: Optional[BlanksArgument] = None,
        detuning_rescale_factors_json: Optional[str] = None,
        patch_validity_ranges_json: Optional[str] = None,
        excluded_parameter_combinations: Optional[Sequence[Dict[str, Any]]] = None,
    ):
        if output_directory is None:
            raise ValueError("output_directory is required.")
        if runs is not None:
            if any(value is not None for value in (data_directory, data_suffix, run_parameters)):
                raise ValueError("Pass either runs or the single-run arguments, not both.")
            runs = list(runs)
            if not runs or not all(isinstance(run, PipelineRun) for run in runs):
                raise ValueError("runs must be a non-empty sequence of PipelineRun instances.")
            self.image_processing = _CombinedImageProcessing(runs, two_d)
            self.run_parameters = self.image_processing.run_parameters
        else:
            if any(value is None for value in (data_directory, data_suffix, run_parameters)):
                raise ValueError("Provide runs, or data_directory, data_suffix and run_parameters.")
            self.image_processing = ImageProcessing(data_directory, data_suffix, twoD=two_d)
            self.run_parameters = run_parameters
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.detuning_parameter = detuning_parameter
        self.tof_parameter = tof_parameter
        self.sort_parameter = sort_parameter
        self.activation_time_parameter = activation_time_parameter
        self.detuning_activation_times = self._validate_activation_times(
            detuning_activation_times
        )

        self.detuning_activation_conditions = self._validate_activation_conditions(
            detuning_activation_conditions
        )

        self.groups = group_run_numbers(
            run_parameters=self.run_parameters,
            run_numbers=self.image_processing.inums,
            sort_parameter=sort_parameter,
            excluded_parameter_combinations=excluded_parameter_combinations,
        )
        if not self.groups:
            raise ValueError("No parameter groups remain after applying parameter exclusions.")
        # A range must distinguish physical configurations such as a
        # calibration setting, but can be shared across the swept sort axis
        # (normally waittime).
        self.patch_range_parameters = tuple(
            name
            for name in self.run_parameters.variable_names
            if name not in (self.tof_parameter, self.detuning_parameter, self.sort_parameter)
        )
        if self.activation_time_parameter is None:
            self.activation_time_parameter = (
                "waittime"
                if "waittime" in self.run_parameters.variable_names
                else sort_parameter or "waittime"
            )
        # The largest numerical detuning is always the non-detuned reference,
        # independent of acquisition order and activation intervals.
        self.non_detuned_value = max(
            (group.as_dict()[self.detuning_parameter] for group in self.groups),
            key=float,
        )
        # Retained for callers that inspect the pipeline state.  All groups are
        # shown and processed; this list identifies groups used in final patches.
        self.active_groups = [
            group for group in self.groups if self._group_is_active(group)
        ]

        self.blanks: List[int] = _resolve_blanks(blanks, self.image_processing)
        self.averaged_profiles: List[AveragedProfile] = []
        self.rescaled_profiles: List[AveragedProfile] = []
        self.patch_ranges: Dict[str, Tuple[float, float]] = {}
        self.blanks_json = blanks_json
        self.detuning_rescale_factors_json = detuning_rescale_factors_json
        self.patch_validity_ranges_json = patch_validity_ranges_json
        self._show_processing_progress = any(
            path is None
            for path in (blanks_json, detuning_rescale_factors_json, patch_validity_ranges_json)
        )
        self.detuning_scale_factors: Optional[Dict[str, float]] = None
        self.detuning_selections = {}

        if blanks_json is not None:
            blanks_payload = _load_json_file(blanks_json, "blanks")
            self.blanks = sorted(set(self.blanks) | set(
                _load_blank_numbers(blanks_payload, self.image_processing)
            ))

        if detuning_rescale_factors_json is not None:
            factors_payload = _load_json_file(
                detuning_rescale_factors_json,
                "detuning rescale factors",
            )
            if not isinstance(factors_payload, dict):
                raise ValueError("Detuning-rescale JSON must contain a mapping of detuning values to scale factors.")
            self.detuning_scale_factors, self.detuning_selections = _read_detuning_settings(factors_payload)

        if patch_validity_ranges_json is not None:
            ranges_payload = _load_json_file(patch_validity_ranges_json, "patch validity ranges")
            if not isinstance(ranges_payload, dict):
                raise ValueError("Patch-ranges JSON must contain a mapping of combinations to k ranges.")
            try:
                self.patch_ranges = {
                    str(combo_key): (float(values["k_min"]), float(values["k_max"]))
                    for combo_key, values in ranges_payload.items()
                }
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Each patch range must contain numeric 'k_min' and 'k_max' values."
                ) from exc

        if hasattr(self.image_processing, "sources"):
            (self.output_directory / "shot_sources.json").write_text(
                json.dumps(self.image_processing.sources, indent=2)
            )

    @staticmethod
    def _validate_activation_times(
        activation_times: Optional[Dict[Any, Tuple[float, float]]],
    ) -> Dict[Any, Tuple[float, float]]:
        if activation_times is None:
            return {}
        if not isinstance(activation_times, dict):
            raise ValueError("detuning_activation_times must map detunings to (tmin, tmax) pairs.")
        intervals = {}
        for detuning, bounds in activation_times.items():
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError("Each detuning interval must be a (tmin, tmax) pair.")
            try:
                tmin, tmax = map(float, bounds)
            except (TypeError, ValueError) as exc:
                raise ValueError("Detuning interval bounds must be numeric.") from exc
            if not tmin < tmax:
                raise ValueError("Detuning intervals must satisfy tmin < tmax and cannot contain NaN.")
            intervals[detuning] = (tmin, tmax)
        return intervals

    def _validate_activation_conditions(self, rules):
        if rules is None:
            return []
        if not isinstance(rules, (list, tuple)):
            raise ValueError("detuning_activation_conditions must be a list of rules.")
        validated = []
        for rule in rules:
            if not isinstance(rule, dict) or set(rule) != {"conditions", "activation_times"}:
                raise ValueError("Each activation rule must contain conditions and activation_times.")
            conditions = rule["conditions"]
            if not isinstance(conditions, dict) or not conditions:
                raise ValueError("Activation rule conditions must be a non-empty parameter mapping.")
            unknown = set(conditions) - set(self.run_parameters.variable_names)
            if unknown:
                raise ValueError(f"Unknown activation condition parameters: {sorted(unknown)}")
            if not isinstance(rule["activation_times"], dict):
                raise ValueError("Rule activation_times must be a detuning interval mapping.")
            validated.append({
                "conditions": dict(conditions),
                "activation_times": self._validate_activation_times(rule["activation_times"]),
            })
        return validated

    def _activation_times_for_group(self, params):
        for rule in self.detuning_activation_conditions:
            if all(params.get(name) == value for name, value in rule["conditions"].items()):
                return rule["activation_times"]
        return self.detuning_activation_times

    @staticmethod
    def _detunings_match(left: Any, right: Any) -> bool:
        return left == right or str(left) == str(right)

    def _group_is_active(self, group: ParameterGroup) -> bool:
        """Apply intervals, retaining reference groups without detuned counterparts."""
        params = group.as_dict()
        activation_times = self._activation_times_for_group(params)
        if not activation_times:
            return True
        if self._detunings_match(params.get(self.detuning_parameter), self.non_detuned_value):
            has_detuned_counterpart = any(
                not self._detunings_match(
                    candidate.as_dict().get(self.detuning_parameter), self.non_detuned_value
                )
                and all(
                    candidate.as_dict().get(name) == value
                    for name, value in params.items()
                    if name != self.detuning_parameter
                )
                for candidate in self.groups
            )
            if not has_detuned_counterpart:
                return True
        try:
            group_time = float(params[self.activation_time_parameter])
        except KeyError as exc:
            raise ValueError(
                f"Activation time parameter '{self.activation_time_parameter}' was not found in a parameter group."
            ) from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Activation time parameter '{self.activation_time_parameter}' must be numeric."
            ) from exc
        if not np.isfinite(group_time):
            raise ValueError("Activation time parameter must contain finite numeric times.")
        return any(
            tmin <= group_time < tmax
            for detuning, (tmin, tmax) in activation_times.items()
            if self._detunings_match(detuning, params.get(self.detuning_parameter))
        )

    def remove_bad_images(self) -> List[int]:
        if self.blanks_json is not None:
            return list(self.blanks)
        gui = BadImageSelectionGUI(
            image_processing=self.image_processing,
            groups=self.groups,
            output_dir=self.output_directory,
            initial_blanks=self.blanks,
            excluded_from_final_group_keys={
                group.key for group in self.groups if not self._group_is_active(group)
            },
        )
        self.blanks = gui.launch()
        return self.blanks

    def compute_averaged_momentum_distributions(self) -> List[AveragedProfile]:
        return _run_with_progress(
            "Preparing averaged profiles",
            self._compute_averaged_profiles,
            enabled=self._show_processing_progress,
        )

    def _compute_averaged_profiles(self, report: _Progress) -> List[AveragedProfile]:
        report("Averaging shot metadata", 0, 0)
        self.write_averaged_ds()
        averaged_dir = self.output_directory / "averaged_profiles"
        averaged_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        averaged_profiles: List[AveragedProfile] = []

        blank_set = set(self.blanks)
        for group in _progress_items(self.groups, report, "Averaging momentum profiles by group"):
            valid_runs = [inum for inum in group.run_numbers if inum not in blank_set]
            if not valid_runs:
                continue

            profiles = []
            for inum in valid_runs:
                shot = self.image_processing[inum]
                profiles.append((_ensure_numeric_array(shot["k"]), _ensure_numeric_array(shot["nk"])))

            k_vals, nk_vals, stderr_vals, n_counts = average_profiles(profiles)
            averaged_profile = AveragedProfile(
                group=group,
                run_numbers=valid_runs,
                k=k_vals,
                nk=nk_vals,
                stderr=stderr_vals,
                n_shots_per_point=n_counts,
                shot_profiles=[(k.copy(), nk.copy()) for k, nk in profiles],
                included_in_final=self._group_is_active(group),
            )
            averaged_profiles.append(averaged_profile)

            file_name = f"{group.key}.csv"
            file_path = averaged_dir / file_name
            _write_profile_csv(file_path, k_vals, nk_vals, stderr_vals, n_counts)
            manifest.append(
                {
                    "group": group.as_dict(),
                    "group_key": group.key,
                    "run_numbers": valid_runs,
                    "file": file_name,
                }
            )

            if hasattr(self.image_processing, "sources"):
                manifest[-1]["shot_sources"] = [
                    self.image_processing.sources[str(inum)] for inum in valid_runs
                ]

        (averaged_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        self.averaged_profiles = averaged_profiles
        return averaged_profiles

    def write_averaged_ds(self) -> Path:
        """Write ds metadata averaged over each non-blank parameter combination.

        The output replaces the per-shot ``ImageNumber`` index with the ordered
        parameter columns from ``RunParameters``.  Each remaining source ds
        column is represented by paired ``_mean`` and ``_stderr`` columns.
        Standard errors use the sample standard deviation (``ddof=1``) and are
        zero for a combination containing one valid shot.
        """
        calc_data = self.image_processing.calc_data
        field_names = list(calc_data.dtype.names or ())
        if "ImageNumber" not in field_names:
            raise ValueError("The ds file must contain an 'ImageNumber' column.")

        value_fields = [name for name in field_names if name != "ImageNumber"]
        parameter_fields = list(self.run_parameters.variable_names)
        output_path = self.output_directory / f"averaged_ds_{self.image_processing.suffix}.txt"
        blank_set = set(self.blanks)

        # Index ds rows by image number so the grouping established from the
        # parameter schedule can be applied even if ds rows are not ordered.
        row_by_image_number = {}
        for ds_row in np.atleast_1d(calc_data):
            try:
                image_number = float(ds_row["ImageNumber"])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(image_number):
                continue
            row_by_image_number[int(image_number)] = ds_row

        header = parameter_fields + [
            column_name
            for field_name in value_fields
            for column_name in (f"{field_name}_mean", f"{field_name}_stderr")
        ]
        with output_path.open("w", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(header)
            for group in self.groups:
                valid_rows = [
                    row_by_image_number[image_number]
                    for image_number in group.run_numbers
                    if image_number not in blank_set and image_number in row_by_image_number
                ]
                if not valid_rows:
                    continue

                row = [group.as_dict()[name] for name in parameter_fields]
                for field_name in value_fields:
                    mean, stderr = _mean_and_stderr(
                        [ds_row[field_name] for ds_row in valid_rows]
                    )
                    row.extend((mean, stderr))
                writer.writerow(row)

        return output_path

    def rescale_detuned_images(self) -> List[AveragedProfile]:
        if not self.averaged_profiles:
            raise ValueError("No averaged profiles. Run compute_averaged_momentum_distributions() first.")

        if self.detuning_scale_factors is None:
            rescale_gui = DetuningRescaleGUI(
                averaged_profiles=self.averaged_profiles,
                detuning_parameter=self.detuning_parameter,
                non_detuned_value=self.non_detuned_value,
                output_dir=self.output_directory,
                sort_parameter=self.sort_parameter,
                tof_parameter=self.tof_parameter,
            )
            detuning_scale_factors: Dict[Any, float] = rescale_gui.launch()
            self.detuning_selections = rescale_gui.selections
        else:
            detuning_scale_factors = self.detuning_scale_factors

        return _run_with_progress(
            "Preparing rescaled profiles",
            lambda report: self._rescale_profiles(detuning_scale_factors, report),
            enabled=self._show_processing_progress,
        )

    def _rescale_profiles(
        self, detuning_scale_factors: Dict[Any, float], report: _Progress,
    ) -> List[AveragedProfile]:
        self.detuning_scale_factors = dict(detuning_scale_factors)
        rescaled_profiles: List[AveragedProfile] = []
        for profile in _progress_items(self.averaged_profiles, report, "Applying detuning scale factors"):
            detuning_value = profile.group.as_dict().get(self.detuning_parameter)
            factor = float(
                detuning_scale_factors.get(
                    detuning_value,
                    detuning_scale_factors.get(str(detuning_value), 1.0),
                )
            )
            scaled_profile = AveragedProfile(
                group=profile.group,
                run_numbers=list(profile.run_numbers),
                k=np.copy(profile.k),
                nk=np.copy(profile.nk) * factor,
                stderr=np.copy(profile.stderr) * factor,
                n_shots_per_point=np.copy(profile.n_shots_per_point),
                scale_factor=factor,
                shot_profiles=(
                    [(k.copy(), nk * factor) for k, nk in profile.shot_profiles]
                    if profile.shot_profiles is not None else None
                ),
                included_in_final=profile.included_in_final,
            )
            rescaled_profiles.append(scaled_profile)

        selections = _default_detuning_selections(rescaled_profiles)
        selections.update({k: v for k, v in self.detuning_selections.items() if k in selections})
        self.detuning_selections = selections
        self.rescaled_profiles = _combine_largest_tof(
            rescaled_profiles, selections, self.tof_parameter,
            self.detuning_parameter, self.non_detuned_value, report=report)
        return self.rescaled_profiles

    def select_patch_validity_ranges(self) -> Dict[str, Tuple[float, float]]:
        if not self.rescaled_profiles:
            raise ValueError("No rescaled profiles. Run rescale_detuned_images() first.")
        if self.patch_validity_ranges_json is not None:
            return dict(self.patch_ranges)
        patch_sets = _group_for_patching(
            self.rescaled_profiles,
            tof_parameter=self.tof_parameter,
            detuning_parameter=self.detuning_parameter,
        )
        gui = PatchRangesGUI(
            patch_sets=patch_sets,
            tof_parameter=self.tof_parameter,
            detuning_parameter=self.detuning_parameter,
            output_dir=self.output_directory,
            range_parameters=self.patch_range_parameters,
        )
        self.patch_ranges = gui.launch()
        return self.patch_ranges

    def write_n0s(self) -> Path:
        """Export each non-blank shot's rescaled occupation at its lowest k.

        Keep full acquisition parameter groups, before detuning combination or
        final patching. Combined acquisitions use the IDs in shot_sources.json.
        """
        if self.detuning_scale_factors is None:
            raise ValueError("Rescale detuned images before writing n0s.")
        output_dir = self.output_directory / "n0s"
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for profile in self.averaged_profiles:
            detuning = profile.group.as_dict().get(self.detuning_parameter)
            factor = float(self.detuning_scale_factors.get(
                detuning, self.detuning_scale_factors.get(str(detuning), 1.0)
            ))
            relative_path = Path(f"n0_{profile.group.key or 'all_params'}.csv")
            path = output_dir / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["image_number", "n0"])
                for number in profile.run_numbers:
                    shot = self.image_processing[number]
                    k = _ensure_numeric_array(shot["k"]).reshape(-1)
                    nk = _ensure_numeric_array(shot["nk"]).reshape(-1)
                    if k.size != nk.size:
                        raise ValueError(f"Mismatched k/nk lengths for image {number}.")
                    indices = np.flatnonzero(np.isfinite(k))
                    # Do not substitute a higher-k value if the lowest-k nk
                    # is missing; retain NaN so the image can be investigated.
                    n0 = nk[indices[np.argmin(k[indices])]] * factor if indices.size else np.nan
                    writer.writerow([number, n0])
            manifest.append({
                "group": profile.group.as_dict(),
                "file": relative_path.as_posix(),
                "scale_factor": factor,
            })
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return output_dir

    def patch_tofs_and_detunings(self) -> Path:
        if not self.rescaled_profiles:
            raise ValueError("No rescaled profiles. Run rescale_detuned_images() first.")
        if not self.patch_ranges:
            raise ValueError("Patch validity ranges not set. Run select_patch_validity_ranges() first.")

        return _run_with_progress(
            "Writing final profiles",
            self._write_final_profiles,
            enabled=self._show_processing_progress,
        )

    def _write_final_profiles(self, report: _Progress) -> Path:
        final_dir = self.output_directory / "final_profiles"
        final_dir.mkdir(parents=True, exist_ok=True)
        patch_sets = _group_for_patching(
            self.rescaled_profiles,
            tof_parameter=self.tof_parameter,
            detuning_parameter=self.detuning_parameter,
        )
        manifest = []

        for other_params, profiles in _progress_items(patch_sets, report, "Patching momentum profiles by set"):
            final_profiles = [profile for profile in profiles if profile.included_in_final]
            if not final_profiles:
                continue
            k_vals, nk_vals, stderr_vals, n_counts = _patch_profiles(
                profiles=final_profiles,
                validity_ranges=self.patch_ranges,
                tof_parameter=self.tof_parameter,
                detuning_parameter=self.detuning_parameter,
                range_parameters=self.patch_range_parameters,
            )
            key_text = "__".join(f"{k}={str(v).replace('/', '_')}" for k, v in other_params)
            file_name = f"{key_text if key_text else 'all_params'}.csv"
            _write_profile_csv(final_dir / file_name, k_vals, nk_vals, stderr_vals, n_counts)
            manifest.append(
                {
                    "other_parameters": dict(other_params),
                    "file": file_name,
                    "components": [profile.group.as_dict() for profile in final_profiles],
                }
            )

        (final_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        report("Exporting lowest-momentum occupations", 0, 0)
        self.write_n0s()
        return final_dir


def run_full_pipeline(
    data_directory: Optional[str] = None,
    data_suffix: Optional[str] = None,
    run_parameters: Optional[RunParameters] = None,
    output_directory: Optional[str] = None,
    *,
    runs: Optional[Sequence[PipelineRun]] = None,
    sort_parameter: Optional[str] = None,
    detuning_parameter: str = "detuning",
    tof_parameter: str = "ToF",
    detuning_activation_times: Optional[Dict[Any, Tuple[float, float]]] = None,
    detuning_activation_conditions: Optional[Sequence[Dict[str, Any]]] = None,
    activation_time_parameter: Optional[str] = None,
    two_d: bool = False,
    blanks_json: Optional[str] = None,
    blanks: Optional[BlanksArgument] = None,
    detuning_rescale_factors_json: Optional[str] = None,
    patch_validity_ranges_json: Optional[str] = None,
    excluded_parameter_combinations: Optional[Sequence[Dict[str, Any]]] = None,
) -> MomentumDistributionPipeline:
    pipeline = MomentumDistributionPipeline(
        runs=runs,
        data_directory=data_directory,
        data_suffix=data_suffix,
        run_parameters=run_parameters,
        output_directory=output_directory,
        sort_parameter=sort_parameter,
        detuning_parameter=detuning_parameter,
        tof_parameter=tof_parameter,
        detuning_activation_times=detuning_activation_times,
        detuning_activation_conditions=detuning_activation_conditions,
        activation_time_parameter=activation_time_parameter,
        two_d=two_d,
        blanks_json=blanks_json,
        blanks=blanks,
        detuning_rescale_factors_json=detuning_rescale_factors_json,
        patch_validity_ranges_json=patch_validity_ranges_json,
        excluded_parameter_combinations=excluded_parameter_combinations,
    )
    pipeline.remove_bad_images()
    pipeline.compute_averaged_momentum_distributions()
    pipeline.rescale_detuned_images()
    pipeline.select_patch_validity_ranges()
    pipeline.patch_tofs_and_detunings()
    return pipeline
