from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import questionary
from questionary import Choice, Style
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from scene_io import (
    RESULT_FILENAME,
    camera_names,
    cloud_files,
    has_ground_truth,
    is_scene,
    write_result,
)

if TYPE_CHECKING:
    from metrics import Score

DEFAULT_SCENES_DIR = Path(__file__).resolve().parent / "scenes"
ALL_SCENES = "__all__"

# `console` is bound to the real stdout on purpose: quiet() swaps sys.stdout while the
# pipeline runs, and the progress bar must keep drawing.
console = Console(file=sys.stdout)
err_console = Console(stderr=True)

# Fall back to plain ASCII on terminals that can't render Unicode (legacy Windows consoles, etc.)
UNICODE_OK = "utf" in (console.encoding or "").lower() and not console.legacy_windows
OK_MARK = "✓" if UNICODE_OK else "OK"
ERR_MARK = "✗" if UNICODE_OK else "X"

STYLE = Style(
    [
        ("qmark", "fg:#5f87ff bold"),
        ("question", "bold"),
        ("pointer", "fg:#5f87ff bold"),
        ("highlighted", "fg:#5f87ff bold"),
        ("instruction", "fg:#808080 italic"),
    ]
)


@dataclass
class SceneResult:
    scene: Path
    n_boxes: int = 0
    n_gt: int | None = None
    score: Score | None = None
    cam_errors: list = field(
        default_factory=list
    )  # (image, rot deg, trans cm), cameras 1..n-1
    result_path: Path | None = None
    figures: list = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None

    @property
    def cam_rot_deg(self) -> float | None:
        return (
            sum(e[1] for e in self.cam_errors) / len(self.cam_errors)
            if self.cam_errors
            else None
        )

    @property
    def cam_trans_cm(self) -> float | None:
        return (
            sum(e[2] for e in self.cam_errors) / len(self.cam_errors)
            if self.cam_errors
            else None
        )


# --------------------------------------------------------------------------- #
# Scene discovery / prompts
# --------------------------------------------------------------------------- #
def discover_scenes(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if is_scene(p))


def describe(scene: Path) -> str:
    n = len(cloud_files(scene))
    gt = "GT" if has_ground_truth(scene) else "no GT"
    return f"{scene.name}  ({n} clouds, {gt})"


def can_prompt() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def choose_scenes(scenes: list[Path], base: Path, run_all: bool) -> list[Path] | None:
    if not scenes:
        err_console.print(f"[red]{ERR_MARK}[/] No scenes found in {base}")
        return None

    if run_all:
        return scenes

    if len(scenes) == 1:
        console.print(f"[dim]Only one scene found, using:[/] [bold]{scenes[0].name}[/]")
        return scenes

    if not can_prompt():
        err_console.print(
            f"[red]{ERR_MARK}[/] No interactive terminal available; pass [bold]--scene[/] or [bold]--all[/]."
        )
        return None

    choice = questionary.select(
        "Select a scene:",
        choices=[
            Choice(title=f"All scenes ({len(scenes)})", value=ALL_SCENES),
            *[Choice(title=describe(s), value=s) for s in scenes],
        ],
        use_search_filter=True,
        use_jk_keys=False,
        instruction="(type to filter, Enter to select)",
        style=STYLE,
    ).ask()  # None on Ctrl-C / Esc

    if choice is None:
        return None
    return scenes if choice == ALL_SCENES else [choice]


# --------------------------------------------------------------------------- #
# Work
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def quiet(enabled: bool):
    """Swallow print() output from the pipeline (the union and extraction are chatty)."""
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def set_o3d_verbosity(verbose: bool) -> None:
    try:
        import open3d as o3d
    except ImportError:
        return
    level = (
        o3d.utility.VerbosityLevel.Warning
        if verbose
        else o3d.utility.VerbosityLevel.Error
    )
    o3d.utility.set_verbosity_level(level)


def run_scene(
    scene: Path,
    *,
    output: Path,
    make_figures: bool,
    show_3d: bool,
    verbose: bool,
    use_gt: bool,
    on_stage: Callable[[str], None],
) -> SceneResult:
    # Imported lazily so --help and the prompts stay fast.
    from box_extraction import extract_boxes
    from cloud_union import unir_caixas
    from metrics import (
        as_boxes,
        camera_errors,
        load_ground_truth,
        load_ground_truth_cameras,
        score_boxes,
    )

    t0 = time.perf_counter()
    set_o3d_verbosity(verbose)

    with quiet(not verbose):
        on_stage("registering clouds")
        # cloud: the merged box points in the camera-0 frame
        # poses: (n, 4, 4) T_camera0_camera, poses[0] = identity
        cloud, poses = unir_caixas(scene, mostrar=show_3d)

        on_stage("extracting boxes")
        # Returns matplotlib figures instead of showing them, so the caller decides.
        cuboids, figures = extract_boxes(
            cloud, should_plot=make_figures, verbose=verbose, show_3d=show_3d
        )

    boxes = as_boxes(cuboids)  # camera-0 frame, same as the ground truth
    result = SceneResult(scene, n_boxes=len(boxes), figures=list(figures or []))

    on_stage("writing result")
    names = camera_names(scene)
    result.result_path = write_result(
        output / scene.name / RESULT_FILENAME, names, poses, boxes
    )
    if use_gt:
        gt = load_ground_truth(scene)
        if gt is not None:
            on_stage("scoring")
            result.n_gt = len(gt)
            result.score = score_boxes(boxes, gt)
            gt_cameras = load_ground_truth_cameras(scene) or {}
            # camera 0 is the reference (identity by definition), so it is left out
            result.cam_errors = camera_errors(names[1:], poses[1:], gt_cameras)

    result.seconds = time.perf_counter() - t0
    return result


def save_figures(result: SceneResult, output: Path) -> None:
    out_dir = output / result.scene.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, fig in enumerate(result.figures):
        fig.savefig(out_dir / f"fig_{i}.png", dpi=150)


def close_figures(result: SceneResult) -> None:
    if not result.figures:
        return
    import matplotlib.pyplot as plt

    for fig in result.figures:
        plt.close(fig)
    result.figures.clear()


def run_many(
    scenes: list[Path],
    *,
    output: Path,
    verbose: bool,
    show_plots: bool,
    save_plots: bool,
    show_3d: bool,
    use_gt: bool,
) -> list[SceneResult]:
    if not show_plots:
        import matplotlib

        matplotlib.use("Agg")

    results: list[SceneResult] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.fields[scene]}[/] [dim]{task.fields[stage]}[/]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=len(scenes), scene="", stage="")

        def on_stage(msg: str) -> None:
            progress.update(task, stage=msg)

        for scene in scenes:
            progress.update(task, scene=scene.name, stage="starting")
            try:
                result = run_scene(
                    scene,
                    output=output,
                    make_figures=show_plots or save_plots,
                    show_3d=show_3d,
                    verbose=verbose,
                    use_gt=use_gt,
                    on_stage=on_stage,
                )
                if save_plots:
                    save_figures(result, output)
                if not show_plots:
                    close_figures(result)  # keep memory flat in big batches
            except Exception as exc:
                progress.console.print(f"[red]{ERR_MARK}[/] {scene.name} failed: {exc}")
                if verbose:
                    progress.console.print_exception(show_locals=False)
                result = SceneResult(scene, error=f"{type(exc).__name__}: {exc}")
            results.append(result)
            progress.advance(task)
    return results


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def show_header() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Scene Runner[/]\n[dim]cloud union + box extraction[/]",
            border_style="cyan",
        )
    )


def show_summary(
    scenes: list[Path],
    output: Path,
    verbose: bool,
    show_plots: bool,
    save_plots: bool,
    show_3d: bool,
    use_gt: bool,
) -> None:
    plots = (
        ", ".join(x for x, on in (("show", show_plots), ("save", save_plots)) if on)
        or "no"
    )
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row(
        "[dim]scenes[/]",
        f"[bold]{scenes[0].name if len(scenes) == 1 else f'{len(scenes)} scenes'}[/]",
    )
    t.add_row("[dim]output[/]", str(output))
    t.add_row("[dim]verbose[/]", "yes" if verbose else "no")
    t.add_row("[dim]plots[/]", plots)
    t.add_row("[dim]3D windows[/]", "yes" if show_3d else "no")
    t.add_row("[dim]ground truth[/]", "yes" if use_gt else "no")
    console.print(Panel(t, title="Run settings", border_style="green", expand=False))


def iou_text(value: float) -> str:
    style = "green" if value >= 0.7 else "yellow" if value >= 0.4 else "red"
    return f"[{style}]{value:.4f}[/]"


def show_details(result: SceneResult) -> None:
    s = result.score
    if s is not None:
        t = Table(title=f"{result.scene.name}: per-box IoU", header_style="bold")
        t.add_column("pred", justify="right")
        t.add_column("gt", justify="right")
        t.add_column("IoU", justify="right")
        for p, g, iou in s.matches:
            t.add_row(str(p), str(g), iou_text(iou))
        for p in s.unmatched_pred:
            t.add_row(str(p), "-", iou_text(0.0))
        for g in s.unmatched_gt:
            t.add_row("-", str(g), iou_text(0.0))
        console.print(t)

    if result.cam_errors:
        t = Table(
            title=f"{result.scene.name}: camera pose error vs camera 0",
            header_style="bold",
        )
        t.add_column("camera")
        t.add_column("rot (deg)", justify="right")
        t.add_column("trans (cm)", justify="right")
        for name, rot, trans in result.cam_errors:
            t.add_row(name, f"{rot:.2f}", f"{trans:.2f}")
        console.print(t)


def report(results: list[SceneResult], verbose: bool) -> None:
    table = Table(title="Results", header_style="bold")
    table.add_column("Scene")
    table.add_column("Boxes", justify="right")
    table.add_column("GT", justify="right")
    table.add_column("Mean IoU", justify="right")
    table.add_column("Cam rot (deg)", justify="right")
    table.add_column("Cam trans (cm)", justify="right")
    table.add_column("Time", justify="right")

    for r in results:
        if r.error:
            table.add_row(r.scene.name, "-", "-", "[red]failed[/]", "-", "-", "-")
            continue
        table.add_row(
            r.scene.name,
            str(r.n_boxes),
            "-" if r.n_gt is None else str(r.n_gt),
            "[dim]no GT[/]" if r.score is None else iou_text(r.score.mean_iou),
            "-" if r.cam_rot_deg is None else f"{r.cam_rot_deg:.2f}",
            "-" if r.cam_trans_cm is None else f"{r.cam_trans_cm:.2f}",
            f"{r.seconds:.1f}s",
        )
    console.print(table)

    scored = [r.score.mean_iou for r in results if r.score is not None]
    if scored:
        avg = sum(scored) / len(scored)
        console.print(
            f"[green]{OK_MARK}[/] Average IoU over {len(scored)} scene(s): [bold]{avg:.4f}[/]"
        )

    written = [r.result_path for r in results if r.result_path is not None]
    if written:
        where = (
            written[0]
            if len(written) == 1
            else f"{written[0].parent.parent} ({len(written)} files)"
        )
        console.print(f"[green]{OK_MARK}[/] Result file(s): {where}")

    for r in results:
        if r.error:
            err_console.print(f"[red]{ERR_MARK}[/] {r.scene.name}: {r.error}")

    if verbose:
        for r in results:
            if r.score is not None or r.cam_errors:
                show_details(r)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Union the clouds of one or more scenes and extract their boxes."
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--scene",
        type=Path,
        help="Path to a scene folder. If omitted, you'll be prompted to pick one.",
    )
    group.add_argument(
        "--all", action="store_true", help="Run every scene in the scenes folder."
    )
    p.add_argument(
        "--scenes-dir",
        type=Path,
        default=DEFAULT_SCENES_DIR,
        help="Folder that holds the scenes (default: %(default)s).",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show the pipeline's own output and print per-box IoU / per-camera error.",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="Show matplotlib figures at the end (single scene only).",
    )
    p.add_argument(
        "--save-plots",
        action="store_true",
        help="Save matplotlib figures to <output>/<scene>/fig_N.png.",
    )
    p.add_argument(
        "--show-3d",
        action="store_true",
        help="Open the blocking Open3D windows (single scene only).",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("out"),
        help="Output directory: <output>/<scene>/result.json and figures.",
    )
    p.add_argument(
        "--gt",
        action="store_true",
        help="Compare predictions and camera poses against ground_truth.json.",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    show_header()

    if args.scene:
        scenes = [args.scene]
    else:
        scenes = choose_scenes(
            discover_scenes(args.scenes_dir), args.scenes_dir, args.all
        )
    if not scenes:
        return 1

    not_scenes = [s for s in scenes if not is_scene(s)]
    if not_scenes:
        for s in not_scenes:
            err_console.print(
                f"[red]{ERR_MARK}[/] Not a scene folder (needs point_clouds/*.ply): {s}"
            )
        return 1

    show_plots, show_3d = args.plot, args.show_3d
    if (show_plots or show_3d) and len(scenes) > 1:
        console.print(
            "[yellow]--plot and --show-3d are ignored for multiple scenes; use --save-plots.[/]"
        )
        show_plots = show_3d = False

    args.output.mkdir(parents=True, exist_ok=True)
    show_summary(
        scenes, args.output, args.verbose, show_plots, args.save_plots, show_3d, args.gt
    )

    results = run_many(
        scenes,
        output=args.output,
        verbose=args.verbose,
        show_plots=show_plots,
        save_plots=args.save_plots,
        show_3d=show_3d,
        use_gt=args.gt,
    )
    report(results, args.verbose)

    if show_plots and any(r.figures for r in results):
        import matplotlib.pyplot as plt

        plt.show()

    return 1 if any(r.error for r in results) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Interrupted.[/]")
        sys.exit(130)
