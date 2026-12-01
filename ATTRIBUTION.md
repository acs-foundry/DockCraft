# Third-Party Licenses & Attribution

DockCraft's Rust source code (`struct-core`, `prot-prep`, `pocket-detect`, `pharm-core`, `hyde-scorer`, `dock-engine`, `dock-pipeline`, `dock-viewport`, `dockcraft-cli`, `dockcraft`) is dual-licensed under **MIT OR Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)).

DockCraft is a clean-room implementation of published structure-based drug discovery algorithms. Optional external tools (OpenMM, GFN2-xTB, GNINA, Boltz-2, Chai-1, UCSF ChimeraX, PyMOL) are **not** bundled in this repository and remain subject to their respective upstream licenses when opted into by the user.

---

## Core Rust, GPU & Offline Reporting Dependencies

| Component | Purpose | License | Upstream |
|---|---|---|---|
| **`craftbio-libs`** (`craftbio-sandbox`, `craftbio-scene`, `craftbio-report`, `craftbio-compute`, `craftbio-ui`) | Shared CraftBio sandboxing, Craft Link v1 IPC, compute job specs, XSS-safe reporting, and desktop UI chrome | MIT OR Apache-2.0 | https://github.com/acs-foundry/craftbio-libs |
| **`storytold/craft-libs`** & **`storytold/egui`** (`egui`, `eframe`, `wgpu`) | Desktop UI framework and WebGPU 3D viewport | MIT OR Apache-2.0 | https://github.com/storytold/craft-libs |
| **`epaint_default_fonts`** | Default desktop UI typography | **OFL-1.1** AND **Ubuntu-font-1.0** | https://github.com/emilk/egui |
| **`icu_*` / `unicode-*`** | Unicode normalization and text segmentation | **Unicode-3.0** | https://github.com/unicode-org/icu4x |
| **Mol\*** (`molstar.css` / `molstar.js`, optional local cache) | Optional offline interactive 3D viewer embedded in exported HTML dossiers when present in `$CRAFT_DATA_DIR/assets/molstar/` | **MIT License** (Copyright © 2017–present Mol\* contributors) | https://molstar.org |

---

## Optional User-Installed External Backends (Not Bundled)

| Backend | Purpose | Upstream License | Upstream |
|---|---|---|---|
| **OpenMM** | Opt-in GPU MD / MM-GBSA / alchemical FEP | MIT / LGPL (check plugins) | https://openmm.org |
| **Boltz-2 / Chai-1** | Opt-in AI biomolecular co-folding | MIT / Apache-2.0 (verify model weights terms for commercial use) | https://github.com/jwohlwend/boltz |
| **GNINA** | Opt-in CNN pose rescoring | Apache-2.0 / GPL-2.0 (verify upstream build flags) | https://github.com/gnina/gnina |

## Public Scientific Algorithms & Literature References

- **Empirical Docking & Vina-style Scoring Terms:** Trott, O., & Olson, A. J. *J. Comput. Chem.* 2010, 31(2), 455–461; Eberhardt, J., et al. *J. Chem. Inf. Model.* 2021, 61(8), 3891–3898. *(DockCraft implements smooth C¹ cubic ramps in clean-room Rust rather than verbatim AutoDock Vina linear ramps.)*
- **Hydrogen-Bond & Desolvation Scoring (HYDE-inspired):** Schneider, N., et al. *J. Comput. Aided Mol. Des.* 2013, 27, 15–29.
- **Geometric Pose Sanity Checks:** Inspired by a 5-check geometric subset of Buttenschoen, M., et al. *Chem. Sci.* 2024 (PoseBusters).

*Trademarks (AutoDock Vina, Maestro, Glide, BioSolveIT SeeSAR/HYDE, OpenEye, UCSF ChimeraX, PyMOL) belong to their respective owners and are referenced solely for scientific context or interoperability.*
