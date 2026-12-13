"""Single-volume Typer interface; preserves the existing safe output contract."""

import os
from pathlib import Path
from typing import Annotated

import typer

from ._nifti import Geometry, resolved_input

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.command()
def main(
    input: Annotated[Path, typer.Option("-i", "--input", help="Full-head 3D .nii or .nii.gz")],
    geometry: Geometry = "auto",
    output: Annotated[Path | None, typer.Option("-o", "--output")] = None,
    mask_output: Annotated[Path | None, typer.Option("-m", "--mask_output")] = None,
    tiv_output: Annotated[Path | None, typer.Option("-v", "--tiv_output")] = None,
    threshold: Annotated[float, typer.Option("-t", "--threshold")] = 0.5,
    n_dilate: Annotated[int, typer.Option("-d", "--n_dilate")] = 0,
    no_gpu: Annotated[bool, typer.Option("-g", "--no_gpu", help="Force CPU")] = False,
):
    """Brain extraction for one adult T1w NIfTI; never overwrite outputs."""
    source = input.expanduser().resolve()
    if not source.is_file() or not str(source).endswith((".nii", ".nii.gz")):
        raise typer.BadParameter("input must be an existing .nii or .nii.gz file")
    if not 0 < threshold < 1:
        raise typer.BadParameter("threshold must be between 0 and 1")
    outputs = [output, mask_output, tiv_output]
    if not any(outputs):
        raise typer.BadParameter("request at least one of --output, --mask_output, or --tiv_output")
    destinations = []
    for index, path in enumerate(outputs):
        if path is None:
            continue
        path = path.expanduser().absolute()
        if path.exists() or path.is_symlink():
            raise typer.BadParameter(f"output already exists: {path}")
        if index < 2 and not str(path).endswith((".nii", ".nii.gz")):
            raise typer.BadParameter("brain and mask outputs must be .nii or .nii.gz")
        destinations.append(path.resolve())
        outputs[index] = path
    if len(set(destinations)) != len(destinations):
        raise typer.BadParameter("output paths must be distinct")

    import nibabel as nib
    from deepbet import run_bet

    if len(nib.load(source).shape) != 3:
        raise typer.BadParameter("input must be 3D; multi-volume inputs are not supported")
    kwargs = {}
    if model_dir := os.environ.get("DEEPBET_MODEL_DIR"):
        for name, filename in (("model_path", "model.pt"), ("bbox_model_path", "bbox_model.pt")):
            path = Path(model_dir) / filename
            if not path.is_file():
                raise typer.BadParameter(f"missing weights: {path}; run scripts/prepare-models")
            kwargs[name] = str(path)
    for path in outputs:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with resolved_input(source, geometry) as selected:
            run_bet(
                [str(selected)],
                *([str(path)] if path is not None else None for path in outputs),
                threshold=threshold,
                n_dilate=n_dilate,
                no_gpu=no_gpu,
                skip_broken=False,
                **kwargs,
            )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    for path in outputs:
        if path is not None and (not path.is_file() or not path.stat().st_size):
            raise RuntimeError(f"DeepBET did not produce a nonempty output: {path}")
