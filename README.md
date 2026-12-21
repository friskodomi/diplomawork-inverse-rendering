# Inverse Rendering with Artificial Intelligence

Code and results accompanying my master's thesis on inverse rendering.

## Repository layout

| Folder or file | Contents |
| --- | --- |
| [`final_pipeline/`](final_pipeline/) | Main pipeline, saved notebooks, and reconstructed geometry. |
| [`experiments/intrinsic_image_decomposition/`](experiments/intrinsic_image_decomposition/) | Data preparation, augmented training, and ablation notebooks. |
| [`experiments/single_view/`](experiments/single_view/) | Single-view reconstruction notebooks. |
| [`experiments/multi_view/`](experiments/multi_view/) | Multi-view export, alignment, and filtering notebooks. |
| [`experiments/completion/`](experiments/completion/) | Separate point-cloud completion experiments. |
| [`scripts/`](scripts/) | Blender rendering utilities. |
| [`inputs/`](inputs/) | Images for the thesis objects and the chicken plush. |
| [`models/albedo/best.pt`](models/albedo/best.pt) | Albedo and shading checkpoint used by the pipeline. |

## Notebooks

The [main pipeline notebook](final_pipeline/inverse_rendering_pipeline.ipynb) contains the integrated reconstruction and rendering workflow.

### Appearance

- [Augmented training](experiments/intrinsic_image_decomposition/augmented_reconstruction_training.ipynb)
- Ablations: [baseline](experiments/intrinsic_image_decomposition/ablation/01_baseline_no_reconstruction_no_residual.ipynb), [residual-only](experiments/intrinsic_image_decomposition/ablation/02_residual_only_no_reconstruction.ipynb), [reconstruction-only](experiments/intrinsic_image_decomposition/ablation/03_reconstruction_only_no_residual.ipynb), and [reconstruction with residual](experiments/intrinsic_image_decomposition/ablation/04_reconstruction_plus_residual.ipynb)


### Geometry and completion

- Single view: [Sintel reconstruction](experiments/single_view/single_view_reconstruction.ipynb) and [chicken plush reconstruction with VGGT](experiments/single_view/single_view_reconstruction_with_vggt.ipynb)
- Multi-view: [view export](experiments/multi_view/01_sam3_vggt_view_export.ipynb), [ICP comparison](experiments/multi_view/02_chicken_plush_icp_comparison.ipynb), and [cloud filtering](experiments/multi_view/03_chicken_plush_cloud_filtering.ipynb)
- Completion: [Sintel with PoinTr](experiments/completion/sintel_single_view_pointr_completion.ipynb), [Sintel with AdaPoinTr](experiments/completion/sintel_single_view_adapointr_completion.ipynb), and [chicken plush with PoinTr](experiments/completion/chicken_plush_multi_view_completion.ipynb)

## Included results

To see the results of the complete pipeline [Saved notebooks](final_pipeline/results/notebooks/) and [reconstructed geometry](final_pipeline/results/geometry/) are included.

The geometry folders contain GLB meshes and PLY point samples from those meshes. Its [completion folder](final_pipeline/results/geometry/chicken_plush/completion/) contains older observed and completed clouds that predate the current filtering implementation.


## Dependencies

[`requirements.txt`](requirements.txt) lists the Python dependencies for Python 3.12. PyTorch, Blender, model weights, and the PoinTr CUDA extensions are separate. A clean end-to-end environment has not been verified.
