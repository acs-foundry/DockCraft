#![forbid(unsafe_code)]

mod dialogs;
mod miniapps;
mod tutorials;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use craftbio_kb::kb_docking_selectivity_brief;
use craftbio_ui::craft_dialogs::{Answer, Dialogs, FileDialog};
use craftbio_ui::craft_settings::{Settings, SettingsStore};
use craftbio_ui::{
    AppAccent, CommonUiPrefs, CraftBioTheme, KbRuntimeCache, ThemeMode, WindowConfig,
    build_viewport, dialogs_for_egui, launch_suite_tool, open_settings, open_structure_file,
    render_kb_docking_brief, render_suite_ribbon_with_actions, save_file, status_bar,
    theme_toggle_button, titlebar_pref,
};
use dialogs::{DockCraftProject, launch_admetcraft_handoff, launch_chemcraft_with_path};
use dock_engine::{
    DockingConfig, DockingConstraint, DockingPose, PharmacophoreKind, ScoringFunction, dock_ligand,
    score_complex,
};
use dock_pipeline::{
    AdmetProfile, BiomolBundleExtras, CampaignReport, ChimeraXRest, DockPoseInput,
    LigandInputRecord, build_chimerax_export, build_dockcraft_scene_bundle, build_pymol_export,
    campaign_report_to_csv, default_chemcraft_results_dir, default_chimerax_export_dir,
    evaluate_admet, grid_box_from_biomolcraft_selection, grid_box_from_chimerax_selection,
    launch_chimerax_for_scene, load_ligand_library_bytes, run_screening_campaign,
    send_or_launch_biomolcraft, write_results_sidecar,
};
use dock_viewport::{
    Camera3D, DockPaintCallback, DockWgpuResources, SharedViewportPayload, ViewportOptions,
    build_dock_scene, pick_atom_ray,
};
use eframe::egui::{self, Color32, RichText};
use hyde_scorer::{
    HydeReport, SubstituentPreset, TorsionStatus, consensus_affinity_kcal,
    mutate_and_minimize_in_pocket, score_pose_hyde,
};
use miniapps::{ALL_MINI_APPS, MiniAppId, WorkspaceWindows, mini_app_meta, render_mini_app_header};
use pharm_core::{FeatureSource, SiteAnalysisConfig, SiteBlueprint, analyze_binding_site};
use pocket_detect::{BindingPocket, GridBox, PocketDetectConfig, detect_pockets};
use prot_prep::{AuditSeverity, PrepConfig, PreparedReceptor, prepare_protein_from_str};
use serde::{Deserialize, Serialize};
use struct_core::{
    Atom3D, BondOrder, BridgingWater, Molecule3D, assign_ad4_types_and_flags,
    detect_bridging_waters, parse_mmcif, parse_mol2, parse_pdb, parse_pdbqt,
    parse_sdf_3d_with_limit, parse_smiles_to_3d, perceive_all, prepare_receptor,
    prepare_receptor_keeping_waters, write_pdb, write_sdf_3d,
};
use tutorials::{TutorialAction, TutorialState, built_in_tutorials};

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspiratorCategory {
    HalogensSmall,
    AlkylFluoro,
    PolarHBond,
    RingsBioisosteres,
}

impl InspiratorCategory {
    fn label(self) -> &'static str {
        match self {
            Self::HalogensSmall => "Small/Hal",
            Self::AlkylFluoro => "Alkyl/F",
            Self::PolarHBond => "Polar/HB",
            Self::RingsBioisosteres => "Rings/Bio",
        }
    }

    fn presets(self) -> &'static [SubstituentPreset] {
        match self {
            Self::HalogensSmall => &[
                SubstituentPreset::H,
                SubstituentPreset::F,
                SubstituentPreset::Cl,
                SubstituentPreset::Br,
                SubstituentPreset::I,
                SubstituentPreset::CH3,
                SubstituentPreset::CN,
                SubstituentPreset::SH,
            ],
            Self::AlkylFluoro => &[
                SubstituentPreset::Et,
                SubstituentPreset::IPr,
                SubstituentPreset::TBu,
                SubstituentPreset::CPr,
                SubstituentPreset::CF3,
                SubstituentPreset::CHF2,
                SubstituentPreset::OCF3,
                SubstituentPreset::OEt,
            ],
            Self::PolarHBond => &[
                SubstituentPreset::OH,
                SubstituentPreset::OCH3,
                SubstituentPreset::NH2,
                SubstituentPreset::NHMe,
                SubstituentPreset::NMe2,
                SubstituentPreset::COOH,
                SubstituentPreset::CONH2,
                SubstituentPreset::CONHMe,
                SubstituentPreset::COOMe,
                SubstituentPreset::SO2Me,
                SubstituentPreset::SO2NH2,
            ],
            Self::RingsBioisosteres => &[
                SubstituentPreset::Phenyl,
                SubstituentPreset::Pyridyl,
                SubstituentPreset::Morpholino,
                SubstituentPreset::Piperazino,
                SubstituentPreset::Tetrazole,
            ],
        }
    }
}

fn build_demo_showcase() -> (Molecule3D, Molecule3D) {
    let mut rec = Molecule3D::new("1STP_Streptavidin_Pocket");
    let res = [
        ("N", "ASN", 23, [-3.20, 0.20, 0.00]),
        ("O", "SER", 27, [0.50, -3.50, 0.40]),
        ("O", "TYR", 43, [0.80, 4.10, 0.00]),
        ("O", "SER", 45, [-0.80, 2.75, -1.40]),
        ("N", "ASN", 49, [7.80, -3.20, -2.90]),
        ("C", "TRP", 79, [4.50, -0.20, 4.30]),
        ("C", "TRP", 92, [2.40, -4.40, -2.50]),
        ("C", "TRP", 108, [4.10, 1.40, -3.60]),
        ("C", "LEU", 110, [0.80, 0.20, 3.80]),
        ("O", "ASP", 128, [-3.00, -1.80, -1.60]),
        ("C", "VAL", 47, [2.80, 4.30, 1.60]),
        ("C", "PHE", 130, [7.50, -0.80, 1.90]),
    ];
    for (i, &(el, rn, seq, pos)) in res.iter().enumerate() {
        let mut a = Atom3D::new(i + 1, el, pos);
        a.chain_id = 'A';
        a.res_name = rn.to_string();
        a.res_seq = seq;
        a.name = if el == "C" { "CB" } else { el }.to_string();
        rec.add_atom(a);
    }
    prepare_receptor(&mut rec, false);

    let mut lig = Molecule3D::new("Biotin_Probe");
    lig.source_smiles = Some("O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@@H]21".to_string());
    let coords = [
        ("O", [-0.40, 0.20, 0.00]),
        ("C", [0.82, 0.20, 0.00]),
        ("N", [1.52, 1.38, 0.00]),
        ("N", [1.52, -0.98, 0.00]),
        ("C", [2.95, 0.92, 0.00]),
        ("C", [2.95, -0.58, 0.00]),
        ("S", [4.32, 0.17, 0.85]),
        ("C", [3.70, -1.65, -0.80]),
        ("C", [5.12, -1.75, -0.25]),
        ("O", [5.88, -2.65, -1.05]),
    ];
    let mut ids = Vec::new();
    for (i, &(el, pos)) in coords.iter().enumerate() {
        ids.push(lig.add_atom(Atom3D::new(i + 1, el, pos)));
    }
    let bonds = [
        (0, 1, BondOrder::Double),
        (1, 2, BondOrder::Single),
        (1, 3, BondOrder::Single),
        (2, 4, BondOrder::Single),
        (3, 5, BondOrder::Single),
        (4, 5, BondOrder::Single),
        (4, 6, BondOrder::Single),
        (5, 7, BondOrder::Single),
        (7, 8, BondOrder::Single),
        (8, 9, BondOrder::Single),
    ];
    for &(u, v, ord) in &bonds {
        let _ = lig.add_bond(ids[u], ids[v], ord);
    }
    assign_ad4_types_and_flags(&mut lig);
    perceive_all(&mut lig);
    (rec, lig)
}

fn format_ki_nm(ki: f64) -> String {
    if !ki.is_finite() {
        "n/a".to_string()
    } else if ki < 1.0 {
        format!("{:.2} pM", ki * 1000.0)
    } else if ki < 1000.0 {
        format!("{ki:.1} nM")
    } else if ki < 1_000_000.0 {
        format!("{:.2} uM", ki / 1000.0)
    } else {
        format!("{:.2} mM", ki / 1_000_000.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct DockPrefs {
    ui: CommonUiPrefs,
    exhaustiveness: usize,
    metal_coordination: bool,
    hyde_rerank: bool,
    last_dir: String,
}

impl Default for DockPrefs {
    fn default() -> Self {
        Self {
            ui: CommonUiPrefs {
                dark_mode: true,
                ..CommonUiPrefs::default()
            },
            exhaustiveness: 8,
            metal_coordination: true,
            hyde_rerank: true,
            last_dir: String::new(),
        }
    }
}

impl Settings for DockPrefs {
    const APP_ID: &'static str = "dockcraft";
    const SCHEMA_VERSION: u32 = 1;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DockDialogAction {
    OpenReceptor,
    OpenLigand,
    OpenProject,
    LoadBlueprint,
    SaveProjectAs,
    SaveBlueprint,
    SavePrepAudit,
    SavePosesSdf,
    SaveReceptorPdb,
    SaveCampaignCsv,
    SaveInterop { pymol: bool },
}

struct DockCraftApp {
    settings: SettingsStore<DockPrefs>,
    dialogs: Dialogs<DockDialogAction>,
    dark_mode: bool,
    use_system_titlebar: bool,
    applied_theme: Option<ThemeMode>,
    last_dir: String,
    current_project_path: Option<PathBuf>,
    receptor_path_input: String,
    ligand_path_input: String,
    raw_receptor_with_waters: Option<Molecule3D>,
    raw_receptor_source: Option<(String, String)>,
    receptor: Option<Molecule3D>,
    prep_ph: f64,
    prep_chains_input: String,
    prep_keep_metals: bool,
    prep_keep_cofactors: bool,
    prep_keep_bridging_waters: bool,
    prep_optimize_hbonds: bool,
    prep_result: Option<PreparedReceptor>,
    ligand: Option<Molecule3D>,
    pose_history: Vec<Molecule3D>,
    pockets: Vec<BindingPocket>,
    selected_pocket_idx: Option<usize>,
    bridging_waters: Vec<BridgingWater>,
    kept_water_resseqs: BTreeSet<i32>,
    grid_box: GridBox,
    scoring: ScoringFunction,
    exhaustiveness: usize,
    metal_coordination: bool,
    hyde_rerank: bool,
    constraints: Vec<DockingConstraint>,
    site_blueprint: Option<SiteBlueprint>,
    blueprint_use_holo: bool,
    new_pharm_kind: PharmacophoreKind,
    new_pharm_radius: f64,
    flex_residues_input: String,
    dock_poses: Vec<DockingPose>,
    selected_pose_idx: usize,
    campaign_report: Option<CampaignReport>,
    hyde_report: Option<HydeReport>,
    vina_score_kcal: Option<f64>,
    admet_preview: Option<AdmetProfile>,
    selected_atom_idx: Option<usize>,
    inspirator_cat: InspiratorCategory,
    last_mutation_delta: Option<(String, f64)>,
    status_line: String,
    palette_open: bool,
    palette_query: String,
    viewport_opts: ViewportOptions,
    camera: Camera3D,
    shared_payload: Arc<RwLock<SharedViewportPayload>>,
    scene_dirty: bool,
    workspace: WorkspaceWindows,
    tutorial_state: TutorialState,
    kb_cache: KbRuntimeCache,
    kb_target_query: String,
}

impl DockCraftApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        settings: SettingsStore<DockPrefs>,
        startup: StartupDockArgs,
    ) -> Self {
        let saved = settings.get().clone();
        let initial_mode = ThemeMode::from_dark(saved.ui.dark_mode);
        CraftBioTheme::new(initial_mode, AppAccent::DOCK_VIOLET).apply(&cc.egui_ctx);

        if let Some(rs) = cc.wgpu_render_state.as_ref() {
            DockWgpuResources::ensure_registered(rs);
        }
        let (rec, lig) = build_demo_showcase();
        let gbox = GridBox::from_ligand(&lig, 6.0).unwrap_or(GridBox {
            center: [1.5, 0.0, 0.0],
            size: [18.0, 18.0, 18.0],
            spacing: 0.375,
        });
        let hyde = score_pose_hyde(&rec, &lig).ok();
        let vina_e = Some(score_complex(&rec, &lig, ScoringFunction::Vina).total_affinity_kcal);
        let mut cam = Camera3D::default();
        cam.focus_on([1.5, 0.0, 0.0], 12.0);

        let mut app = Self {
            settings,
            dialogs: dialogs_for_egui(&cc.egui_ctx),
            dark_mode: saved.ui.dark_mode,
            use_system_titlebar: saved.ui.use_system_titlebar,
            applied_theme: Some(initial_mode),
            last_dir: saved.last_dir,
            current_project_path: None,
            receptor_path_input: String::new(),
            ligand_path_input: String::new(),
            raw_receptor_with_waters: Some(rec.clone()),
            raw_receptor_source: None,
            receptor: Some(rec),
            prep_ph: 7.4,
            prep_chains_input: String::new(),
            prep_keep_metals: true,
            prep_keep_cofactors: true,
            prep_keep_bridging_waters: false,
            prep_optimize_hbonds: true,
            prep_result: None,
            ligand: Some(lig),
            pose_history: Vec::new(),
            pockets: Vec::new(),
            selected_pocket_idx: None,
            bridging_waters: Vec::new(),
            kept_water_resseqs: BTreeSet::new(),
            grid_box: gbox,
            scoring: ScoringFunction::Vina,
            exhaustiveness: saved.exhaustiveness.clamp(1, 16),
            metal_coordination: saved.metal_coordination,
            hyde_rerank: saved.hyde_rerank,
            constraints: Vec::new(),
            site_blueprint: None,
            blueprint_use_holo: true,
            new_pharm_kind: PharmacophoreKind::HAcceptor,
            new_pharm_radius: 2.0,
            flex_residues_input: String::new(),
            dock_poses: Vec::new(),
            selected_pose_idx: 0,
            campaign_report: None,
            hyde_report: hyde,
            vina_score_kcal: vina_e,
            admet_preview: None,
            selected_atom_idx: Some(2),
            inspirator_cat: InspiratorCategory::HalogensSmall,
            last_mutation_delta: None,
            status_line: format!(
                "Ready — DockCraft v{APP_VERSION} (AutoDock4Zn Metal + SeeSAR HYDE v2 + PoseBusters + Craft Suite)"
            ),
            palette_open: false,
            palette_query: String::new(),
            viewport_opts: ViewportOptions::default(),
            camera: cam,
            shared_payload: Arc::new(RwLock::new(SharedViewportPayload::default())),
            scene_dirty: true,
            workspace: WorkspaceWindows::default(),
            tutorial_state: TutorialState::default(),
            kb_cache: KbRuntimeCache::load_local(),
            kb_target_query: "STAT3".to_string(),
        };
        if let Some(tgt) = app
            .kb_cache
            .shared_context
            .as_ref()
            .and_then(|s| s.active_target.clone())
        {
            app.kb_target_query = tgt;
        }
        app.detect_pockets_now();
        if let Some(path) = startup.file {
            app.open_startup_path(&path);
        }
        if let Some(center) = startup.box_center {
            app.grid_box.center = center;
            if let Some(size) = startup.box_size {
                app.grid_box.size = [
                    size[0].clamp(8.0, 80.0),
                    size[1].clamp(8.0, 80.0),
                    size[2].clamp(8.0, 80.0),
                ];
            }
            app.viewport_opts.show_grid_box = true;
            app.workspace.open(MiniAppId::DockingGridBox);
            app.scene_dirty = true;
            app.status_line = format!(
                "Sincronizado desde BiomolCraft — Caja 3D ({:.1}, {:.1}, {:.1} | {:.0}×{:.0}×{:.0} Å) lista para docking.",
                app.grid_box.center[0],
                app.grid_box.center[1],
                app.grid_box.center[2],
                app.grid_box.size[0],
                app.grid_box.size[1],
                app.grid_box.size[2]
            );
        }
        app
    }

    fn open_startup_path(&mut self, path: &Path) {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let s = path.display().to_string();
        match ext.as_str() {
            "dockcraft" => self.load_project_file(path),
            "pdb" | "cif" | "mmcif" | "pdbqt" => {
                self.receptor_path_input = s;
                self.load_receptor_from_path();
            }
            _ => {
                self.ligand_path_input = s;
                self.load_ligand_from_input();
            }
        }
    }

    fn rescore_active_complex(&mut self) {
        if let (Some(rec), Some(lig)) = (&self.receptor, &self.ligand) {
            self.hyde_report = score_pose_hyde(rec, lig).ok();
            self.vina_score_kcal = Some(score_complex(rec, lig, self.scoring).total_affinity_kcal);
        }
    }

    fn rebuild_receptor_with_kept_waters(&mut self) {
        let Some(raw) = &self.raw_receptor_with_waters else {
            return;
        };
        let mut rec = raw.clone();
        let ids: Vec<i32> = self.kept_water_resseqs.iter().copied().collect();
        prepare_receptor_keeping_waters(&mut rec, &ids);
        self.receptor = Some(rec);
        self.rescore_active_complex();
        self.scene_dirty = true;
    }

    fn detect_waters_now(&mut self) {
        let Some(raw) = &self.raw_receptor_with_waters else {
            self.status_line =
                "Load a PDB/mmCIF receptor first to scan bridging waters.".to_string();
            return;
        };
        let rad = 0.5
            * self.grid_box.size[0]
                .max(self.grid_box.size[1])
                .max(self.grid_box.size[2]);
        self.bridging_waters = detect_bridging_waters(raw, self.grid_box.center, rad.max(10.0), 2);
        self.status_line = format!(
            "Detected {} structural bridging water(s) (>= 2 receptor H-bonds) inside GridBox.",
            self.bridging_waters.len()
        );
    }

    fn detect_pockets_now(&mut self) {
        let Some(rec) = &self.receptor else {
            self.status_line = "Load a receptor first.".to_string();
            return;
        };
        match detect_pockets(rec, &PocketDetectConfig::default()) {
            Ok(p) => {
                let count = p.len();
                self.pockets = p;
                if let Some(top) = self.pockets.first() {
                    self.selected_pocket_idx = Some(0);
                    self.grid_box = top.grid_box.clone();
                }
                self.detect_waters_now();
                self.status_line = format!(
                    "Detected {count} druggable pocket(s) (LIGSITE-csc 26-ray + metal-aware)."
                );
                self.scene_dirty = true;
            }
            Err(e) => self.status_line = format!("Pocket detection error: {e}"),
        }
    }

    fn parsed_flex_residues(&self) -> Vec<String> {
        self.flex_residues_input
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect()
    }

    fn pharm_kind_rgba(kind: PharmacophoreKind) -> [f32; 4] {
        match kind {
            PharmacophoreKind::HDonor => [0.20, 0.65, 1.0, 0.28],
            PharmacophoreKind::HAcceptor => [1.0, 0.30, 0.30, 0.28],
            PharmacophoreKind::Aromatic => [0.95, 0.55, 0.18, 0.28],
            PharmacophoreKind::Hydrophobic => [0.95, 0.85, 0.25, 0.25],
            PharmacophoreKind::PositiveIonizable => [0.28, 0.45, 1.0, 0.30],
            PharmacophoreKind::NegativeIonizable => [1.0, 0.25, 0.65, 0.30],
            PharmacophoreKind::MetalChelate => [0.88, 0.35, 0.98, 0.32],
            PharmacophoreKind::AnyHeavy => [0.65, 0.90, 0.70, 0.22],
        }
    }

    fn sync_pharmacophore_visuals(&mut self) {
        let mut spheres: Vec<([f64; 3], f64, [f32; 4])> = self
            .constraints
            .iter()
            .filter_map(|c| match c {
                DockingConstraint::PharmacophoreSphere {
                    center,
                    radius,
                    kind,
                    ..
                } => Some((*center, *radius, Self::pharm_kind_rgba(*kind))),
                _ => None,
            })
            .collect();
        let mut vectors: Vec<([f64; 3], [f64; 3], [f32; 4])> = Vec::new();
        let mut excl: Vec<([f64; 3], f64)> = Vec::new();
        if let Some(bp) = &self.site_blueprint {
            if spheres.is_empty() {
                for f in bp.features.iter().filter(|f| f.enabled) {
                    spheres.push((f.center, f.radius_a, Self::pharm_kind_rgba(f.kind)));
                }
            }
            for f in bp.features.iter().filter(|f| f.enabled) {
                if let Some(dir) = f.direction {
                    let tip = [
                        f.center[0] + dir[0] * 1.85,
                        f.center[1] + dir[1] * 1.85,
                        f.center[2] + dir[2] * 1.85,
                    ];
                    let mut col = Self::pharm_kind_rgba(f.kind);
                    col[3] = 0.95;
                    vectors.push((f.center, tip, col));
                }
            }
            excl = bp
                .exclusion_spheres
                .iter()
                .map(|e| (e.center, e.radius_a))
                .collect();
        }
        self.viewport_opts.pharmacophore_spheres = spheres;
        self.viewport_opts.pharmacophore_vectors = vectors;
        self.viewport_opts.exclusion_spheres = excl;
        self.scene_dirty = true;
    }

    fn analyze_active_site_now(&mut self) {
        let Some(rec) = self
            .raw_receptor_with_waters
            .as_ref()
            .or(self.receptor.as_ref())
        else {
            self.status_line = "Load a receptor before analyzing the active site.".to_string();
            return;
        };
        let holo_vec: Vec<&Molecule3D> = if self.blueprint_use_holo {
            self.ligand.iter().collect()
        } else {
            Vec::new()
        };
        match analyze_binding_site(
            rec,
            &self.grid_box,
            &holo_vec,
            &SiteAnalysisConfig::default(),
        ) {
            Ok(bp) => {
                self.status_line = format!(
                    "Site Blueprint: {:.0} A3 ({:.1}x{:.1}x{:.1} A) | {} hotspots | {} optimal distances ({} ms)",
                    bp.geometry.accessible_volume_a3,
                    bp.geometry.principal_dims_a[0],
                    bp.geometry.principal_dims_a[1],
                    bp.geometry.principal_dims_a[2],
                    bp.features.len(),
                    bp.distance_matrix.len(),
                    bp.elapsed_ms
                );
                self.site_blueprint = Some(bp);
                self.sync_pharmacophore_visuals();
            }
            Err(e) => self.status_line = format!("Active-site MIF analysis error: {e}"),
        }
    }

    fn apply_blueprint_to_docking(&mut self) {
        let Some(bp) = &self.site_blueprint else {
            self.status_line = "Run 'Analyze Active Site (MIFs)' first.".to_string();
            return;
        };
        self.constraints = bp.to_docking_constraints(6, 0.9);
        self.sync_pharmacophore_visuals();
        self.status_line = format!(
            "Applied {} enabled blueprint features as soft pharmacophore docking restraints.",
            self.constraints.len()
        );
    }

    fn start_dir(&self) -> Option<&Path> {
        let trimmed = self.last_dir.trim();
        (!trimmed.is_empty()).then(|| Path::new(trimmed))
    }

    fn remember_parent(&mut self, path: &Path) {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            self.last_dir = parent.display().to_string();
        }
    }

    fn load_blueprint_dialog(&mut self) {
        let mut dlg = FileDialog::open()
            .title("Load Active-Site Blueprint (.pharm.json)")
            .filter("Site Blueprints", &["json"]);
        if let Some(dir) = self.start_dir().filter(|p| p.is_dir()) {
            dlg = dlg.directory(dir);
        }
        self.dialogs.ask(dlg, DockDialogAction::LoadBlueprint);
    }

    fn load_blueprint_from_path(&mut self, path: &Path) {
        let Ok(raw) = std::fs::read_to_string(path) else {
            self.status_line = format!("Cannot read blueprint '{}'", path.display());
            return;
        };
        match SiteBlueprint::from_json_str(&raw) {
            Ok(bp) => {
                self.grid_box = bp.grid_box.clone();
                self.status_line = format!(
                    "Loaded blueprint '{}' ({} features, {} distances).",
                    bp.target_name,
                    bp.features.len(),
                    bp.distance_matrix.len()
                );
                self.site_blueprint = Some(bp);
                self.sync_pharmacophore_visuals();
            }
            Err(e) => self.status_line = format!("Invalid blueprint JSON: {e}"),
        }
    }

    fn export_blueprint_dialog(&mut self) {
        if self.site_blueprint.is_none() {
            self.status_line = "Run 'Analyze Active Site (MIFs)' before exporting.".to_string();
            return;
        }
        self.dialogs.ask(
            save_file(
                "Export Active-Site Blueprint",
                "site_blueprint.pharm.json",
                "Site Blueprint (.pharm.json / .md)",
                &["json", "md"],
                self.start_dir(),
            ),
            DockDialogAction::SaveBlueprint,
        );
    }

    fn write_blueprint_to_path(&mut self, path: &Path) {
        let Some(bp) = &self.site_blueprint else {
            return;
        };
        let write_res = if path.extension().and_then(|s| s.to_str()) == Some("md") {
            std::fs::write(path, bp.render_markdown())
        } else {
            match bp.to_json_pretty() {
                Ok(js) => {
                    let md_path = path.with_extension("md");
                    let _ = std::fs::write(&md_path, bp.render_markdown());
                    std::fs::write(path, js)
                }
                Err(e) => {
                    self.status_line = format!("Blueprint serialize error: {e}");
                    return;
                }
            }
        };
        match write_res {
            Ok(()) => self.status_line = format!("Exported Site Blueprint -> {}", path.display()),
            Err(e) => self.status_line = format!("Blueprint export failed: {e}"),
        }
    }

    fn run_docking_now(&mut self) {
        let (Some(rec), Some(lig)) = (&self.receptor, &self.ligand) else {
            self.status_line = "Need both receptor and ligand loaded.".to_string();
            return;
        };
        let cfg = DockingConfig {
            scoring: self.scoring,
            exhaustiveness: self.exhaustiveness,
            metal_coordination: self.metal_coordination,
            constraints: self.constraints.clone(),
            flex_residues: self.parsed_flex_residues(),
            ..Default::default()
        };
        match dock_ligand(rec, lig, &self.grid_box, &cfg) {
            Ok(mut rep) => {
                let eval_rec = rep.flex_receptor.clone().unwrap_or_else(|| rec.clone());
                if self.hyde_rerank && rep.poses.len() > 1 {
                    let mut scored: Vec<(f64, DockingPose)> = rep
                        .poses
                        .into_iter()
                        .map(|p| {
                            let hyde_dg = score_pose_hyde(&eval_rec, &p.molecule)
                                .map_or(p.affinity_kcal_mol, |h| h.total_delta_g_kcal);
                            let cons = consensus_affinity_kcal(p.affinity_kcal_mol, hyde_dg);
                            (cons, p)
                        })
                        .collect();
                    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                    rep.poses = scored
                        .into_iter()
                        .enumerate()
                        .map(|(i, (_, mut p))| {
                            p.mode = i + 1;
                            p
                        })
                        .collect();
                }
                if let Some(flex_rec) = rep.flex_receptor {
                    self.receptor = Some(flex_rec);
                }
                if let Some(best) = rep.poses.first() {
                    self.ligand = Some(best.molecule.clone());
                    self.vina_score_kcal = Some(best.affinity_kcal_mol);
                    if let Some(active_rec) = &self.receptor {
                        self.hyde_report = score_pose_hyde(active_rec, &best.molecule).ok();
                    }
                    self.admet_preview = None;
                }
                let pb_tag = self
                    .hyde_report
                    .as_ref()
                    .and_then(|h| h.posebusters.as_ref())
                    .map_or("", |pb| if pb.valid { " | PB PASS" } else { " | PB WARN" });
                self.status_line = format!(
                    "Docked {} modes in {} ms (best: {:.2} kcal/mol{pb_tag}).",
                    rep.poses.len(),
                    rep.elapsed_ms,
                    rep.poses.first().map_or(0.0, |p| p.affinity_kcal_mol)
                );
                self.dock_poses = rep.poses;
                self.selected_pose_idx = 0;
                self.scene_dirty = true;
            }
            Err(e) => self.status_line = format!("Docking error: {e}"),
        }
    }

    fn run_campaign_now(&mut self) {
        let Some(rec) = &self.receptor else {
            return;
        };
        let path = self.ligand_path_input.trim();
        let records = if !path.is_empty() && Path::new(path).exists() {
            match std::fs::read(path) {
                Ok(bytes) => {
                    let ext = Path::new(path)
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("smi");
                    match load_ligand_library_bytes(ext, &bytes, 250) {
                        Ok(r) => r,
                        Err(e) => {
                            self.status_line = format!("Library error: {e}");
                            return;
                        }
                    }
                }
                Err(e) => {
                    self.status_line = format!("File read error: {e}");
                    return;
                }
            }
        } else if let Some(lig) = &self.ligand {
            vec![LigandInputRecord {
                name: lig.name.clone(),
                molecule: lig.clone(),
                is_active: Some(true),
            }]
        } else {
            return;
        };

        let cfg = DockingConfig {
            scoring: self.scoring,
            exhaustiveness: self.exhaustiveness.min(4),
            metal_coordination: self.metal_coordination,
            constraints: self.constraints.clone(),
            ..Default::default()
        };
        match run_screening_campaign(rec, &self.grid_box, &records, &cfg) {
            Ok(rep) => {
                self.status_line = format!(
                    "Campaign finished {} compounds in {} ms.",
                    rep.results.len(),
                    rep.elapsed_ms
                );
                if let Some(top) = rep.results.first() {
                    self.ligand = Some(top.best_pose.molecule.clone());
                    self.vina_score_kcal = Some(top.best_affinity_kcal);
                    self.hyde_report = Some(top.hyde_report.clone());
                }
                self.campaign_report = Some(rep);
                self.scene_dirty = true;
            }
            Err(e) => self.status_line = format!("Campaign failed: {e}"),
        }
    }

    fn open_receptor_dialog(&mut self) {
        self.dialogs.ask(
            open_structure_file(self.start_dir()).title("Open Protein Receptor"),
            DockDialogAction::OpenReceptor,
        );
    }

    fn open_ligand_dialog(&mut self) {
        let mut dlg = FileDialog::open().title("Open Ligand or Library").filter(
            "Ligands & Libraries",
            &[
                "sdf",
                "mol2",
                "pdbqt",
                "smi",
                "ism",
                "csv",
                "chemcraft",
                "pdb",
            ],
        );
        if let Some(dir) = self.start_dir().filter(|p| p.is_dir()) {
            dlg = dlg.directory(dir);
        }
        self.dialogs.ask(dlg, DockDialogAction::OpenLigand);
    }

    fn open_project_dialog(&mut self) {
        let mut dlg = FileDialog::open()
            .title("Open DockCraft Project")
            .filter("DockCraft Project", &["dockcraft"]);
        if let Some(dir) = self.start_dir().filter(|p| p.is_dir()) {
            dlg = dlg.directory(dir);
        }
        self.dialogs.ask(dlg, DockDialogAction::OpenProject);
    }

    fn load_receptor_from_path(&mut self) {
        let p = self.receptor_path_input.trim();
        let Ok(raw) = std::fs::read_to_string(p) else {
            self.status_line = format!("Cannot read receptor '{p}'");
            return;
        };
        let ext = Path::new(p)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("pdb")
            .to_ascii_lowercase();
        let parsed_raw = match ext.as_str() {
            "cif" | "mmcif" => parse_mmcif(&raw, false),
            "pdbqt" => parse_pdbqt(&raw),
            "mol2" => parse_mol2(&raw),
            _ => parse_pdb(&raw, false),
        };
        match parsed_raw {
            Ok(raw_rec) => {
                let mut rec = raw_rec.clone();
                prepare_receptor(&mut rec, true);
                if rec.heavy_atom_count() > 0 {
                    let c = rec.centroid_heavy();
                    self.camera
                        .focus_on([c[0] as f32, c[1] as f32, c[2] as f32], 18.0);
                }
                self.raw_receptor_with_waters = Some(raw_rec);
                self.raw_receptor_source = Some((raw, ext));
                self.prep_result = None;
                self.kept_water_resseqs.clear();
                self.receptor = Some(rec);
                self.detect_pockets_now();
                self.rescore_active_complex();
                self.scene_dirty = true;
            }
            Err(e) => self.status_line = format!("Receptor parse error: {e}"),
        }
    }

    fn run_prot_prep_now(&mut self) {
        let (raw_txt, fmt) = if let Some((txt, ext)) = &self.raw_receptor_source {
            (txt.clone(), ext.clone())
        } else if let Some(rec) = self
            .raw_receptor_with_waters
            .as_ref()
            .or(self.receptor.as_ref())
        {
            (write_pdb(rec), "pdb".to_string())
        } else {
            self.status_line = "Load a PDB/mmCIF receptor first to run ProtPrep.".to_string();
            return;
        };
        let chains: Vec<char> = self
            .prep_chains_input
            .split(',')
            .filter_map(|s| s.trim().chars().next())
            .collect();
        let cfg = PrepConfig {
            ph: self.prep_ph,
            chains,
            keep_cofactors: self.prep_keep_cofactors,
            keep_metals: self.prep_keep_metals,
            strip_ligands: true,
            keep_bridging_waters: self.prep_keep_bridging_waters,
            optimize_hbonds: self.prep_optimize_hbonds,
            pocket_center: Some(self.grid_box.center),
            pocket_radius: 10.0,
            ..Default::default()
        };
        match prepare_protein_from_str(&raw_txt, &fmt, &cfg) {
            Ok(prep) => {
                self.receptor = Some(prep.receptor.clone());
                self.bridging_waters = prep.bridging_waters.clone();
                if self.ligand.is_none()
                    && let Some(ext_lig) = prep.extracted_ligands.first()
                {
                    self.ligand = Some(ext_lig.clone());
                }
                self.status_line = format!(
                    "ProtPrep {}: Grade {} | pH {:.1} (q={:+}) | {} flips | {} polar-H rotors ({} ms)",
                    prep.audit.structure_id,
                    prep.audit.quality_grade,
                    prep.protonation.target_ph,
                    prep.protonation.total_protein_charge,
                    prep.hbond_opt.flips_applied.len(),
                    prep.hbond_opt.polar_h_rotors_optimized,
                    prep.elapsed_ms
                );
                self.prep_result = Some(prep);
                self.rescore_active_complex();
                self.scene_dirty = true;
            }
            Err(e) => self.status_line = format!("ProtPrep error: {e}"),
        }
    }

    fn export_prep_audit_dialog(&mut self) {
        if self.prep_result.is_none() {
            self.status_line = "Run ProtPrep before exporting the audit report.".to_string();
            return;
        }
        self.dialogs.ask(
            save_file(
                "Export Structural Audit Report (Markdown)",
                "receptor_audit.md",
                "Markdown Report",
                &["md"],
                self.start_dir(),
            ),
            DockDialogAction::SavePrepAudit,
        );
    }

    fn write_prep_audit_to_path(&mut self, path: &Path) {
        let Some(prep) = &self.prep_result else {
            return;
        };
        match std::fs::write(path, prep.render_markdown()) {
            Ok(()) => self.status_line = format!("Exported receptor audit -> {}", path.display()),
            Err(e) => self.status_line = format!("Audit export failed: {e}"),
        }
    }

    fn load_ligand_from_input(&mut self) {
        let inp = self.ligand_path_input.trim();
        if inp.is_empty() {
            return;
        }
        let res = if Path::new(inp).exists() {
            match std::fs::read_to_string(inp) {
                Ok(raw) => {
                    let ext = Path::new(inp)
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("sdf")
                        .to_ascii_lowercase();
                    match ext.as_str() {
                        "mol2" => parse_mol2(&raw),
                        "pdbqt" => parse_pdbqt(&raw),
                        "pdb" => parse_pdb(&raw, false),
                        "smi" | "ism" => {
                            let first = raw
                                .lines()
                                .find(|l| !l.trim().is_empty())
                                .and_then(|l| l.split_whitespace().next())
                                .unwrap_or("");
                            parse_smiles_to_3d(first, Some("smiles_ligand"))
                        }
                        "chemcraft" | "csv" => {
                            let bytes = std::fs::read(inp).unwrap_or_default();
                            match load_ligand_library_bytes(&ext, &bytes, 1) {
                                Ok(mut list) if !list.is_empty() => Ok(list.remove(0).molecule),
                                _ => Err(struct_core::StructError::EmptyInput),
                            }
                        }
                        _ => parse_sdf_3d_with_limit(&raw, 1)
                            .pop()
                            .unwrap_or(Err(struct_core::StructError::EmptyInput)),
                    }
                }
                Err(e) => {
                    self.status_line = format!("Read error: {e}");
                    return;
                }
            }
        } else {
            parse_smiles_to_3d(inp, Some("smiles_ligand"))
        };

        match res {
            Ok(mut lig) => {
                perceive_all(&mut lig);
                if self.pockets.is_empty()
                    && let Ok(gb) = GridBox::from_ligand(&lig, 6.0)
                {
                    self.grid_box = gb;
                }
                self.ligand = Some(lig);
                self.admet_preview = None;
                self.rescore_active_complex();
                self.scene_dirty = true;
                self.status_line = "Ligand loaded.".to_string();
            }
            Err(e) => self.status_line = format!("Ligand error: {e}"),
        }
    }

    fn save_project(&mut self, force_dialog: bool) {
        if force_dialog || self.current_project_path.is_none() {
            self.dialogs.ask(
                save_file(
                    "Save DockCraft Project",
                    "workspace.dockcraft",
                    "DockCraft Project",
                    &["dockcraft"],
                    self.start_dir(),
                ),
                DockDialogAction::SaveProjectAs,
            );
        } else if let Some(path) = self.current_project_path.clone() {
            self.write_project_to_path(&path);
        }
    }

    fn write_project_to_path(&mut self, path: &Path) {
        let proj = DockCraftProject {
            format: "dockcraft-project".to_string(),
            version: APP_VERSION.to_string(),
            receptor: self.receptor.clone(),
            ligand: self.ligand.clone(),
            grid_box: self.grid_box.clone(),
            scoring: self.scoring,
            exhaustiveness: self.exhaustiveness,
            metal_coordination: self.metal_coordination,
            hyde_rerank: self.hyde_rerank,
            constraints: self.constraints.clone(),
            flex_residues: self.parsed_flex_residues(),
            kept_water_resseqs: self.kept_water_resseqs.iter().copied().collect(),
        };
        match serde_json::to_string_pretty(&proj)
            .and_then(|s| std::fs::write(path, s).map_err(serde_json::Error::io))
        {
            Ok(()) => {
                self.current_project_path = Some(path.to_path_buf());
                self.status_line = format!("Saved project -> {}", path.display());
            }
            Err(e) => self.status_line = format!("Save failed: {e}"),
        }
    }

    fn load_project_file(&mut self, path: &Path) {
        let Ok(raw) = std::fs::read_to_string(path) else {
            self.status_line = format!("Cannot read project '{}'", path.display());
            return;
        };
        match serde_json::from_str::<DockCraftProject>(&raw) {
            Ok(proj) => {
                self.receptor = proj.receptor;
                self.raw_receptor_with_waters = self.receptor.clone();
                self.ligand = proj.ligand;
                self.grid_box = proj.grid_box;
                self.scoring = proj.scoring;
                self.exhaustiveness = proj.exhaustiveness;
                self.metal_coordination = proj.metal_coordination;
                self.hyde_rerank = proj.hyde_rerank;
                self.constraints = proj.constraints;
                self.flex_residues_input = proj.flex_residues.join(", ");
                self.kept_water_resseqs = proj.kept_water_resseqs.into_iter().collect();
                self.current_project_path = Some(path.to_path_buf());
                self.sync_pharmacophore_visuals();
                self.rescore_active_complex();
                self.status_line = format!("Loaded project {}", path.display());
            }
            Err(e) => self.status_line = format!("Invalid .dockcraft project: {e}"),
        }
    }

    fn export_poses_sdf(&mut self) {
        if self.dock_poses.is_empty() && self.ligand.is_none() {
            self.status_line = "No ligand or docked poses to export.".to_string();
            return;
        }
        self.dialogs.ask(
            save_file(
                "Export Docked Poses (SDF)",
                "docked_poses.sdf",
                "SDF 3D Structures",
                &["sdf"],
                self.start_dir(),
            ),
            DockDialogAction::SavePosesSdf,
        );
    }

    fn write_poses_sdf_to_path(&mut self, path: &Path) {
        let refs: Vec<&Molecule3D> = if !self.dock_poses.is_empty() {
            self.dock_poses.iter().map(|p| &p.molecule).collect()
        } else if let Some(lig) = &self.ligand {
            vec![lig]
        } else {
            return;
        };
        match std::fs::write(path, write_sdf_3d(&refs)) {
            Ok(()) => {
                self.status_line = format!("Exported {} pose(s) -> {}", refs.len(), path.display());
            }
            Err(e) => self.status_line = format!("SDF export failed: {e}"),
        }
    }

    fn export_receptor_pdb(&mut self) {
        if self.receptor.is_none() {
            self.status_line = "No receptor loaded.".to_string();
            return;
        }
        self.dialogs.ask(
            save_file(
                "Export Prepared Receptor (PDB)",
                "receptor_prepared.pdb",
                "PDB Structure",
                &["pdb"],
                self.start_dir(),
            ),
            DockDialogAction::SaveReceptorPdb,
        );
    }

    fn write_receptor_pdb_to_path(&mut self, path: &Path) {
        let Some(rec) = &self.receptor else {
            return;
        };
        match std::fs::write(path, write_pdb(rec)) {
            Ok(()) => self.status_line = format!("Exported receptor -> {}", path.display()),
            Err(e) => self.status_line = format!("PDB export failed: {e}"),
        }
    }

    fn export_campaign_csv(&mut self) {
        if self.campaign_report.is_none() {
            self.status_line = "Run a virtual screening campaign first.".to_string();
            return;
        }
        self.dialogs.ask(
            save_file(
                "Export Screening Results (CSV)",
                "screening_results.csv",
                "CSV Table",
                &["csv"],
                self.start_dir(),
            ),
            DockDialogAction::SaveCampaignCsv,
        );
    }

    fn write_campaign_csv_to_path(&mut self, path: &Path) {
        let Some(rep) = &self.campaign_report else {
            return;
        };
        match std::fs::write(path, campaign_report_to_csv(rep)) {
            Ok(()) => self.status_line = format!("Exported campaign CSV -> {}", path.display()),
            Err(e) => self.status_line = format!("CSV export failed: {e}"),
        }
    }

    fn open_in_admetcraft(&mut self) {
        let mut entries: Vec<(String, String)> = Vec::new();
        if let Some(rep) = &self.campaign_report {
            for cand in rep.results.iter().take(100) {
                if let Some(smi) = cand
                    .source_properties
                    .get("ChemCraft_canonical_smiles")
                    .or(cand.best_pose.molecule.source_smiles.as_ref())
                {
                    entries.push((smi.clone(), cand.name.clone()));
                }
            }
        }
        if entries.is_empty()
            && let Some(lig) = &self.ligand
            && let Some(smi) = &lig.source_smiles
        {
            entries.push((smi.clone(), lig.name.clone()));
        }
        match launch_admetcraft_handoff(&entries) {
            Ok(msg) => self.status_line = msg,
            Err(err) => self.status_line = err,
        }
    }

    fn open_in_chemcraft(&mut self) {
        let dir = default_chemcraft_results_dir();
        if std::fs::create_dir_all(&dir).is_err() {
            self.status_line = format!("Cannot create ChemCraft handoff dir {}", dir.display());
            return;
        }
        if let Some(rep) = &self.campaign_report {
            let rec_name = self
                .receptor
                .as_ref()
                .map_or("receptor", |r| r.name.as_str());
            match write_results_sidecar(
                rep,
                rec_name,
                &self.grid_box,
                &format!("{:?}", self.scoring),
                self.exhaustiveness,
                &dir,
                "dockcraft_gui",
            ) {
                Ok(path) => match launch_chemcraft_with_path(&path) {
                    Ok(msg) => self.status_line = msg,
                    Err(e) => self.status_line = e,
                },
                Err(e) => self.status_line = format!("ChemCraft sidecar error: {e}"),
            }
        } else if let Some(lig) = &self.ligand {
            let sdf_path = dir.join("dockcraft_pose.sdf");
            if std::fs::write(&sdf_path, write_sdf_3d(&[lig])).is_ok() {
                match launch_chemcraft_with_path(&sdf_path) {
                    Ok(msg) => self.status_line = msg,
                    Err(e) => self.status_line = e,
                }
            }
        } else {
            self.status_line = "No ligand or screening results to send to ChemCraft.".to_string();
        }
    }

    fn send_to_biomolcraft_now(&mut self) {
        let Some(rec) = &self.receptor else {
            self.status_line = "Load a receptor structure before opening BiomolCraft.".to_string();
            return;
        };
        let mut hyde_owned: Vec<Option<HydeReport>> = Vec::new();
        let mut pose_mols: Vec<(usize, String, Option<String>, Molecule3D, f64)> = Vec::new();
        if !self.dock_poses.is_empty() {
            for p in &self.dock_poses {
                let h = score_pose_hyde(rec, &p.molecule).ok();
                hyde_owned.push(h);
                let nm = if p.molecule.name.trim().is_empty() {
                    format!("Mode_{}", p.mode)
                } else {
                    format!("{}_Mode{}", p.molecule.name, p.mode)
                };
                pose_mols.push((
                    p.mode,
                    nm,
                    p.molecule.source_smiles.clone(),
                    p.molecule.clone(),
                    p.affinity_kcal_mol,
                ));
            }
        } else if let Some(lig) = &self.ligand {
            let h = self
                .hyde_report
                .clone()
                .or_else(|| score_pose_hyde(rec, lig).ok());
            hyde_owned.push(h);
            let vina = self
                .vina_score_kcal
                .unwrap_or_else(|| score_complex(rec, lig, self.scoring).total_affinity_kcal);
            let nm = if lig.name.trim().is_empty() {
                "ActiveLigand".to_string()
            } else {
                lig.name.clone()
            };
            pose_mols.push((1, nm, lig.source_smiles.clone(), lig.clone(), vina));
        }

        let pose_inputs: Vec<DockPoseInput<'_>> = pose_mols
            .iter()
            .zip(hyde_owned.iter())
            .map(|((id, name, smi, mol, vina), h)| DockPoseInput {
                pose_id: *id,
                name: name.clone(),
                canonical_smiles: smi.clone(),
                molecule: mol,
                vina_kcal: *vina,
                hyde: h.as_ref(),
                cnn_score: None,
                mpo_score: None,
            })
            .collect();

        let title = format!(
            "{} — ViewDockX ({} poses)",
            if rec.name.trim().is_empty() {
                "DockCraft"
            } else {
                rec.name.as_str()
            },
            pose_inputs.len()
        );
        let rec_path = if self.receptor_path_input.trim().is_empty() {
            None
        } else {
            Some(self.receptor_path_input.clone())
        };
        let bundle = build_dockcraft_scene_bundle(
            &title,
            rec,
            rec_path,
            &pose_inputs,
            &BiomolBundleExtras {
                grid_box: Some(&self.grid_box),
                constraints: &self.constraints,
                site_blueprint: self.site_blueprint.as_ref(),
                selectivity: None,
                bridging_waters: &self.bridging_waters,
                ..Default::default()
            },
        );
        let stem = if rec.name.trim().is_empty() {
            "dockcraft_complex"
        } else {
            rec.name.as_str()
        };
        match send_or_launch_biomolcraft(stem, &bundle, None) {
            Ok(rep) => {
                if rep.pushed_live {
                    self.status_line = format!(
                        "Craft Link v1 → BiomolCraft ViewDockX live ({} pose(s), HYDE + torsions + GridBox).",
                        rep.pose_count
                    );
                } else {
                    self.status_line = format!(
                        "Launched BiomolCraft ViewDockX ({} pose(s)) -> {}",
                        rep.pose_count,
                        rep.bundle_path.display()
                    );
                }
            }
            Err(e) => self.status_line = format!("BiomolCraft Craft Link error: {e}"),
        }
    }

    fn grab_box_from_biomolcraft(&mut self) {
        match grid_box_from_biomolcraft_selection(5.0) {
            Ok(sel) => {
                self.grid_box = sel.grid_box;
                self.camera.focus_on(
                    [
                        self.grid_box.center[0] as f32,
                        self.grid_box.center[1] as f32,
                        self.grid_box.center[2] as f32,
                    ],
                    16.0,
                );
                self.detect_waters_now();
                self.scene_dirty = true;
                self.status_line = format!(
                    "GridBox synced from BiomolCraft '{}' ({} residues, {} atoms) via Craft Link v1.",
                    sel.source_model,
                    sel.selected_residues.len(),
                    sel.heavy_atoms
                );
            }
            Err(e) => {
                self.status_line = format!("BiomolCraft Box sync: {e}");
            }
        }
    }

    fn launch_chimerax_now(&mut self) {
        let (Some(rec), Some(lig), Some(hyde)) = (&self.receptor, &self.ligand, &self.hyde_report)
        else {
            self.status_line = "Load and score a complex before launching ChimeraX.".to_string();
            return;
        };
        let cname = if lig.name.trim().is_empty() {
            "DockCraftComplex"
        } else {
            lig.name.as_str()
        };
        match launch_chimerax_for_scene(cname, rec, lig, hyde, None) {
            Ok(b) => {
                self.status_line = format!(
                    "ChimeraX opened with REST (127.0.0.1:60958) -> {} | Select residues & click 'Box <- ChimeraX'",
                    b.script_path.display()
                );
            }
            Err(e) => self.status_line = format!("ChimeraX error: {e}"),
        }
    }

    fn grab_box_from_chimerax(&mut self) {
        let root = default_chimerax_export_dir();
        let _ = std::fs::create_dir_all(&root);
        let client = ChimeraXRest::with_default_port(root.clone());
        match grid_box_from_chimerax_selection(&client, &root, 5.0) {
            Ok(sel) => {
                self.grid_box = sel.grid_box;
                self.camera.focus_on(
                    [
                        self.grid_box.center[0] as f32,
                        self.grid_box.center[1] as f32,
                        self.grid_box.center[2] as f32,
                    ],
                    16.0,
                );
                self.detect_waters_now();
                self.scene_dirty = true;
                self.status_line = format!(
                    "GridBox synced from ChimeraX ({} residues, {} atoms).",
                    sel.residues.len(),
                    sel.heavy_atoms
                );
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("not answering") {
                    self.status_line = "ChimeraX REST (127.0.0.1:60958) not answering — launch via 'ChimeraX' button or run in ChimeraX: remotecontrol rest start port 60958 json true".to_string();
                } else {
                    self.status_line = format!("ChimeraX REST box error: {msg}");
                }
            }
        }
    }

    fn apply_mutation(&mut self, preset: SubstituentPreset) {
        let (Some(rec), Some(lig), Some(anchor)) =
            (&self.receptor, &self.ligand, self.selected_atom_idx)
        else {
            self.status_line = "Click a ligand atom first to apply in-pocket mutation.".to_string();
            return;
        };
        match mutate_and_minimize_in_pocket(rec, lig, anchor, preset) {
            Ok(out) => {
                self.pose_history.push(lig.clone());
                self.vina_score_kcal =
                    Some(score_complex(rec, &out.mutated_ligand, self.scoring).total_affinity_kcal);
                self.ligand = Some(out.mutated_ligand);
                self.admet_preview = None;
                self.last_mutation_delta =
                    Some((preset.label().to_string(), out.delta_delta_g_kcal));
                self.hyde_report = Some(out.report);
                self.status_line = format!(
                    "Mutated atom #{anchor} -> {}: dG {:+.2} kcal/mol ({} ms)",
                    preset.label(),
                    out.delta_delta_g_kcal,
                    out.elapsed_ms
                );
                self.scene_dirty = true;
            }
            Err(e) => self.status_line = format!("Mutation failed: {e}"),
        }
    }

    fn export_interop_dialog(&mut self, target_pymol: bool) {
        if self.receptor.is_none() || self.ligand.is_none() || self.hyde_report.is_none() {
            self.status_line = "Score a complex before exporting.".to_string();
            return;
        }
        let (title, def, label, ext) = if target_pymol {
            (
                "Export PyMOL Scene",
                "dockcraft_scene.pml",
                "PyMOL Script",
                "pml",
            )
        } else {
            (
                "Export ChimeraX Scene",
                "dockcraft_scene.cxc",
                "ChimeraX Script",
                "cxc",
            )
        };
        self.dialogs.ask(
            save_file(title, def, label, &[ext], self.start_dir()),
            DockDialogAction::SaveInterop {
                pymol: target_pymol,
            },
        );
    }

    fn write_interop_to_path(&mut self, script_path: &Path, target_pymol: bool) {
        let (Some(rec), Some(lig), Some(hyde)) = (&self.receptor, &self.ligand, &self.hyde_report)
        else {
            return;
        };
        let dir = script_path.parent().unwrap_or_else(|| Path::new("."));
        let (script_txt, bundle, json_ext) = if target_pymol {
            let (s, b) = build_pymol_export(&lig.name, rec, lig, hyde);
            (s, b, "pymol.json")
        } else {
            let (s, b) = build_chimerax_export(&lig.name, rec, lig, hyde);
            (s, b, "chimerax.json")
        };
        let p_rec = dir.join("receptor.pdb");
        let p_lig = dir.join("ligand.sdf");
        let p_json = dir.join(format!("dockcraft_scene.{json_ext}"));
        let ok = std::fs::write(&p_rec, &bundle.receptor_pdb).is_ok()
            && std::fs::write(&p_lig, &bundle.ligand_sdf).is_ok()
            && std::fs::write(script_path, script_txt).is_ok()
            && serde_json::to_string_pretty(&bundle)
                .map(|js| std::fs::write(&p_json, js).is_ok())
                .unwrap_or(false);
        self.status_line = if ok {
            format!("Exported scene -> {}", script_path.display())
        } else {
            "Scene export failed.".to_string()
        };
    }

    fn process_dialog_answers(&mut self) {
        for (action, answer) in self.dialogs.take_answers() {
            match (action, answer) {
                (DockDialogAction::OpenReceptor, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.receptor_path_input = p.display().to_string();
                        self.load_receptor_from_path();
                    }
                }
                (DockDialogAction::OpenLigand, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.ligand_path_input = p.display().to_string();
                        self.load_ligand_from_input();
                    }
                }
                (DockDialogAction::OpenProject, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.load_project_file(&p);
                    }
                }
                (DockDialogAction::LoadBlueprint, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.load_blueprint_from_path(&p);
                    }
                }
                (DockDialogAction::SaveProjectAs, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_project_to_path(&path);
                }
                (DockDialogAction::SaveProjectAs, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_project_to_path(&p);
                    }
                }
                (DockDialogAction::SaveBlueprint, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_blueprint_to_path(&path);
                }
                (DockDialogAction::SaveBlueprint, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_blueprint_to_path(&p);
                    }
                }
                (DockDialogAction::SavePrepAudit, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_prep_audit_to_path(&path);
                }
                (DockDialogAction::SavePrepAudit, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_prep_audit_to_path(&p);
                    }
                }
                (DockDialogAction::SavePosesSdf, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_poses_sdf_to_path(&path);
                }
                (DockDialogAction::SavePosesSdf, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_poses_sdf_to_path(&p);
                    }
                }
                (DockDialogAction::SaveReceptorPdb, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_receptor_pdb_to_path(&path);
                }
                (DockDialogAction::SaveReceptorPdb, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_receptor_pdb_to_path(&p);
                    }
                }
                (DockDialogAction::SaveCampaignCsv, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_campaign_csv_to_path(&path);
                }
                (DockDialogAction::SaveCampaignCsv, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_campaign_csv_to_path(&p);
                    }
                }
                (DockDialogAction::SaveInterop { pymol }, Answer::Saved { path, .. }) => {
                    self.remember_parent(&path);
                    self.write_interop_to_path(&path, pymol);
                }
                (DockDialogAction::SaveInterop { pymol }, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        self.remember_parent(&p);
                        self.write_interop_to_path(&p, pymol);
                    }
                }
                (_, Answer::Cancelled) => {
                    self.status_line = "Dialog cancelled.".to_string();
                }
                (_, Answer::Unavailable(why)) => {
                    self.status_line = format!("Native dialog unavailable: {why}");
                }
                (_, Answer::Message(_) | Answer::Saved { .. }) => {}
            }
        }
    }

    fn sync_theme_and_prefs(&mut self, ctx: &egui::Context) {
        let mode = ThemeMode::from_dark(self.dark_mode);
        if self.applied_theme != Some(mode) {
            CraftBioTheme::new(mode, AppAccent::DOCK_VIOLET).apply(ctx);
            self.applied_theme = Some(mode);
        }
        self.settings.update(|prefs| {
            prefs.ui.dark_mode = self.dark_mode;
            prefs.ui.use_system_titlebar = self.use_system_titlebar;
            prefs.exhaustiveness = self.exhaustiveness;
            prefs.metal_coordination = self.metal_coordination;
            prefs.hyde_rerank = self.hyde_rerank;
            prefs.last_dir.clone_from(&self.last_dir);
        });
        let now = Instant::now();
        let tick = self.settings.tick(now);
        if let Some(due) = tick.next_deadline {
            ctx.request_repaint_after(due.saturating_duration_since(now));
        }
    }

    fn sync_viewport_payload(&mut self) {
        let sel_pocket = self.selected_pocket_idx.and_then(|i| self.pockets.get(i));
        let scene = if self.scene_dirty {
            self.scene_dirty = false;
            Some(build_dock_scene(
                self.receptor.as_ref(),
                self.ligand.as_ref(),
                sel_pocket,
                self.hyde_report.as_ref(),
                Some(&self.grid_box),
                self.selected_atom_idx,
                &self.viewport_opts,
            ))
        } else {
            None
        };
        if let Ok(mut guard) = self.shared_payload.write() {
            if let Some(s) = scene {
                guard.scene = s;
            }
            guard.camera = self.camera.clone();
            guard.background = self.viewport_opts.background_rgba;
        }
    }

    fn run_tutorial_action(&mut self, track_idx: usize, step_idx: usize, action: TutorialAction) {
        match action {
            TutorialAction::DetectPocketsAndShowBox => {
                self.workspace.open(MiniAppId::DockingGridBox);
                self.detect_pockets_now();
                self.viewport_opts.show_grid_box = true;
                self.viewport_opts.show_pocket_cloud = true;
                let c = self.grid_box.center;
                self.camera
                    .focus_on([c[0] as f32, c[1] as f32, c[2] as f32], 15.0);
                self.scene_dirty = true;
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    format!(
                        "Detectados {} bolsillos y activada la Caja GridBox 3D en la mini-app 'Bolsillos & Docking'.",
                        self.pockets.len()
                    ),
                );
            }
            TutorialAction::RunLiveDocking => {
                self.workspace.open(MiniAppId::DockingGridBox);
                self.run_docking_now();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    format!(
                        "Docking completado ({} poses). Selecciona distintos modos en 'Docked Modes' para compararlos en 3D.",
                        self.dock_poses.len()
                    ),
                );
            }
            TutorialAction::InspectHydeAndTorsions => {
                self.workspace.open(MiniAppId::HydeAudit);
                self.viewport_opts.show_hyde_coronas = true;
                self.viewport_opts.show_torsion_lights = true;
                self.viewport_opts.show_interactions = true;
                self.rescore_active_complex();
                self.scene_dirty = true;
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Activadas Coronas HYDE v2, semáforo de torsiones e interacciones 3D en la mini-app 'HYDE & PoseBusters'.".to_string(),
                );
            }
            TutorialAction::RunProtPrepAudit => {
                self.workspace.open(MiniAppId::ReceptorPrepWaters);
                self.run_prot_prep_now();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "ProtPrep ejecutado: revisa el grado de calidad, flips de puentes de H y protonación en 'ProtPrep & Aguas'.".to_string(),
                );
            }
            TutorialAction::ScanBridgingWaters => {
                self.workspace.open(MiniAppId::ReceptorPrepWaters);
                self.viewport_opts.show_waters_metals = true;
                self.metal_coordination = true;
                self.detect_waters_now();
                self.scene_dirty = true;
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    format!(
                        "Escaneo completado: {} agua(s) puente estructurales encontradas dentro de la GridBox.",
                        self.bridging_waters.len()
                    ),
                );
            }
            TutorialAction::AnalyzeMifBlueprint => {
                self.workspace.open(MiniAppId::PharmacophoreSite);
                self.analyze_active_site_now();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Plano del Sitio Activo (MIFs) calculado y proyectado en 3D con hotspots y matriz de distancias.".to_string(),
                );
            }
            TutorialAction::ApplyBlueprintRestraints => {
                self.workspace.open(MiniAppId::PharmacophoreSite);
                if self.site_blueprint.is_none() {
                    self.analyze_active_site_now();
                }
                self.apply_blueprint_to_docking();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    format!(
                        "Aplicadas {} restricciones farmacofóricas suaves listas para guiar el próximo docking.",
                        self.constraints.len()
                    ),
                );
            }
            TutorialAction::RunInPocketMutationDemo => {
                self.workspace.open(MiniAppId::InspiratorAdmet);
                if self.selected_atom_idx.is_none() {
                    self.selected_atom_idx = Some(2);
                }
                self.apply_mutation(SubstituentPreset::F);
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Aplicada mutación in-pocket (-F) con minimización HYDE instantánea. Pulsa Undo (Ctrl+Z) si deseas revertirla.".to_string(),
                );
            }
            TutorialAction::PreviewAdmetAndLinks => {
                self.workspace.open(MiniAppId::InspiratorAdmet);
                if let Some(lig) = &self.ligand {
                    self.admet_preview = Some(evaluate_admet(lig));
                }
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Calculado perfil ADMET rápido (MW, cLogP, TPSA, QED, Lipinski) y listos los accesos a AdmetCraft/ChemCraft.".to_string(),
                );
            }
            TutorialAction::RunScreeningCampaignDemo => {
                self.workspace.open(MiniAppId::CampaignSuite);
                self.run_campaign_now();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Campaña ejecutada: revisa la Tabla MPO en 'Cribado & Suite' (puedes ampliarla con '🗖 Ampliar ventana').".to_string(),
                );
            }
            TutorialAction::OpenMiniApp(app_id) => {
                self.workspace.open(app_id);
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    format!(
                        "Abierta la mini-app '{}' (puedes arrastrarla, estirarla o ampliarla libremente).",
                        mini_app_meta(app_id).short_label
                    ),
                );
            }
        }
    }

    fn ui_tutorials_miniapp(&mut self, ui: &mut egui::Ui) {
        let tracks = built_in_tutorials();
        if tracks.is_empty() {
            return;
        }
        if self.tutorial_state.active_track_idx >= tracks.len() {
            self.tutorial_state.active_track_idx = 0;
        }
        let t_idx = self.tutorial_state.active_track_idx;

        ui.strong("Elige un recorrido interactivo de DockCraft:");
        ui.horizontal_wrapped(|ui| {
            for (idx, tr) in tracks.iter().enumerate() {
                let done = self.tutorial_state.completed_in_track(idx, tr.steps.len());
                let lbl = format!("{} ({}/{})", tr.title, done, tr.steps.len());
                if ui
                    .selectable_label(idx == t_idx, lbl)
                    .on_hover_text(format!("Tutorial [{}]: {}", tr.id, tr.summary))
                    .clicked()
                {
                    self.tutorial_state.active_track_idx = idx;
                    self.tutorial_state.active_step_idx = 0;
                }
            }
        });

        let track = &tracks[self.tutorial_state.active_track_idx];
        let total_steps = track.steps.len();
        if self.tutorial_state.active_step_idx >= total_steps {
            self.tutorial_state.active_step_idx = 0;
        }
        let s_idx = self.tutorial_state.active_step_idx;
        let done_count = self
            .tutorial_state
            .completed_in_track(self.tutorial_state.active_track_idx, total_steps);
        let progress = (done_count as f32) / (total_steps.max(1) as f32);

        ui.separator();
        ui.horizontal(|ui| {
            ui.strong(track.title);
            ui.small(format!("(~{} min)", track.duration_min));
        });
        ui.small(track.summary);
        ui.add(
            egui::ProgressBar::new(progress)
                .text(format!("Progreso: {done_count} / {total_steps} pasos")),
        );

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            for (idx, st) in track.steps.iter().enumerate() {
                let is_done = self
                    .tutorial_state
                    .completed_steps
                    .contains(&(self.tutorial_state.active_track_idx, idx));
                let tag = if is_done { "✓" } else { "•" };
                if ui
                    .selectable_label(
                        idx == s_idx,
                        format!("{tag} Paso {}: {}", idx + 1, st.title),
                    )
                    .clicked()
                {
                    self.tutorial_state.active_step_idx = idx;
                }
            }
        });

        let step = track.steps[s_idx].clone();
        ui.add_space(6.0);
        egui::Frame::group(ui.style())
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.heading(format!(
                    "Paso {} de {}: {}",
                    s_idx + 1,
                    total_steps,
                    step.title
                ));
                ui.add_space(4.0);
                ui.label(RichText::new("Objetivo:").strong());
                ui.label(step.objective);
                ui.add_space(4.0);
                ui.label(RichText::new("Qué observar en pantalla:").strong());
                ui.label(step.what_to_look_at);
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    let run_btn = egui::Button::new(
                        RichText::new(step.action_label)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(4, 120, 87));
                    if ui.add(run_btn).clicked() {
                        self.run_tutorial_action(
                            self.tutorial_state.active_track_idx,
                            s_idx,
                            step.action,
                        );
                    }
                    if let Some(app_id) = step.related_app
                        && ui
                            .button(format!("Abrir {}", mini_app_meta(app_id).short_label))
                            .clicked()
                    {
                        self.workspace.open(app_id);
                    }
                });
            });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(s_idx > 0, egui::Button::new("← Paso anterior"))
                .clicked()
            {
                self.tutorial_state.active_step_idx = s_idx.saturating_sub(1);
            }
            if ui
                .add_enabled(
                    s_idx + 1 < total_steps,
                    egui::Button::new("Siguiente paso →"),
                )
                .clicked()
            {
                self.tutorial_state.active_step_idx = (s_idx + 1).min(total_steps - 1);
            }
        });
        ui.add_space(4.0);
        ui.colored_label(
            Color32::from_rgb(52, 211, 153),
            &self.tutorial_state.last_feedback,
        );
    }

    fn ui_docking_gridbox_miniapp(&mut self, ui: &mut egui::Ui) {
        ui.strong("Cargar ligando rápido (SMILES o ruta SDF/MOL2/PDBQT):");
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.ligand_path_input)
                    .desired_width(240.0)
                    .hint_text("SMILES o ruta del ligando..."),
            );
            if ui.button("Cargar").clicked() {
                self.load_ligand_from_input();
            }
            if ui.button("Explorar...").clicked() {
                self.open_ligand_dialog();
            }
        });
        ui.separator();

        ui.horizontal(|ui| {
            ui.heading("Bolsillos detectados");
            if ui.small_button("Detectar bolsillos").clicked() {
                self.detect_pockets_now();
            }
            if ui.small_button("Caja ← BiomolCraft").clicked() {
                self.grab_box_from_biomolcraft();
            }
        });
        let mut clicked_pocket: Option<usize> = None;
        for (idx, p) in self.pockets.iter().take(6).enumerate() {
            let sel = self.selected_pocket_idx == Some(idx);
            if ui
                .selectable_label(
                    sel,
                    format!(
                        "#{} Druggability {:.2} | {:.0} Å³ | SASA {:.0} Å²",
                        p.rank, p.druggability_score, p.volume_a3, p.sasa_a2
                    ),
                )
                .clicked()
            {
                clicked_pocket = Some(idx);
            }
        }
        if let Some(idx) = clicked_pocket
            && let Some(p) = self.pockets.get(idx).cloned()
        {
            self.selected_pocket_idx = Some(idx);
            self.grid_box = p.grid_box;
            self.viewport_opts.show_grid_box = true;
            self.camera.focus_on(
                [p.center[0] as f32, p.center[1] as f32, p.center[2] as f32],
                14.0,
            );
            self.detect_waters_now();
            self.scene_dirty = true;
        }

        ui.separator();
        ui.horizontal(|ui| {
            ui.heading("Caja de Docking 3D (GridBox Å)");
            if ui
                .checkbox(&mut self.viewport_opts.show_grid_box, "Visible en 3D")
                .changed()
            {
                self.scene_dirty = true;
            }
        });
        let mut box_changed = false;
        for (axis, lbl) in ["X", "Y", "Z"].iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("Centro {lbl}:"));
                box_changed |= ui
                    .add(egui::DragValue::new(&mut self.grid_box.center[axis]).speed(0.2))
                    .changed();
                ui.label(format!("Tamaño {lbl}:"));
                box_changed |= ui
                    .add(
                        egui::DragValue::new(&mut self.grid_box.size[axis])
                            .speed(0.2)
                            .range(8.0..=80.0),
                    )
                    .changed();
            });
        }
        if box_changed {
            self.scene_dirty = true;
        }
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Centrar en ligando").clicked()
                && let Some(lig) = &self.ligand
                && let Ok(gb) = GridBox::from_ligand(lig, 6.0)
            {
                self.grid_box = gb;
                self.viewport_opts.show_grid_box = true;
                self.scene_dirty = true;
            }
            if ui.small_button("Enfocar cámara en Caja").clicked() {
                let c = self.grid_box.center;
                self.camera
                    .focus_on([c[0] as f32, c[1] as f32, c[2] as f32], 15.0);
            }
        });

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            let dock_btn = egui::Button::new(
                RichText::new("🚀 Ejecutar Docking (Ctrl+D)")
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(Color32::from_rgb(14, 116, 144));
            if ui.add(dock_btn).clicked() {
                self.run_docking_now();
            }
            if ui.button("Cribado Virtual").clicked() {
                self.run_campaign_now();
                self.workspace.open(MiniAppId::CampaignSuite);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Motor:");
            ui.selectable_value(&mut self.scoring, ScoringFunction::Vina, "Vina");
            ui.selectable_value(&mut self.scoring, ScoringFunction::Vinardo, "Vinardo");
            ui.selectable_value(
                &mut self.scoring,
                ScoringFunction::DockCraftHybrid,
                "Hybrid",
            );
            ui.checkbox(&mut self.hyde_rerank, "Consenso HYDE");
        });
        ui.add(egui::Slider::new(&mut self.exhaustiveness, 1..=16).text("Exhaustiveness"));

        ui.separator();
        ui.heading("Poses acopladas (Docked Modes)");
        if self.dock_poses.is_empty() {
            ui.small("Pulsa 'Ejecutar Docking' para generar y rankear poses 3D.");
        }
        for (i, pose) in self.dock_poses.iter().enumerate() {
            let sel = self.selected_pose_idx == i;
            if ui
                .selectable_label(
                    sel,
                    format!(
                        "Mode {} | {:.2} kcal/mol | RMSD {:.2} Å",
                        pose.mode, pose.affinity_kcal_mol, pose.terms.rmsd_to_best
                    ),
                )
                .clicked()
            {
                self.selected_pose_idx = i;
                self.ligand = Some(pose.molecule.clone());
                self.vina_score_kcal = Some(pose.affinity_kcal_mol);
                if let Some(rec) = &self.receptor {
                    self.hyde_report = score_pose_hyde(rec, &pose.molecule).ok();
                }
                self.scene_dirty = true;
            }
        }
    }

    fn ui_receptor_prep_waters_miniapp(&mut self, ui: &mut egui::Ui) {
        ui.heading("ProtPrep: Auditoría, pKa y Flips Asn/Gln/His");
        ui.horizontal(|ui| {
            ui.label("pH fisiológico:");
            ui.add(
                egui::DragValue::new(&mut self.prep_ph)
                    .speed(0.1)
                    .range(4.0..=10.0),
            );
            ui.label("Cadenas:");
            ui.add(
                egui::TextEdit::singleline(&mut self.prep_chains_input)
                    .desired_width(80.0)
                    .hint_text("Todas"),
            );
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.prep_keep_metals, "Conservar metales");
            ui.checkbox(&mut self.prep_keep_cofactors, "Conservar cofactores");
            ui.checkbox(&mut self.prep_optimize_hbonds, "Optimizar flips H-Bond");
            ui.checkbox(&mut self.prep_keep_bridging_waters, "Retener aguas puente");
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("▶ Preparar y Auditar Receptor").clicked() {
                self.run_prot_prep_now();
            }
            if self.prep_result.is_some() && ui.button("Exportar Auditoría (.md)").clicked() {
                self.export_prep_audit_dialog();
            }
            if ui.small_button("Exportar Receptor (.pdb)").clicked() {
                self.export_receptor_pdb();
            }
        });
        if let Some(prep) = &self.prep_result {
            ui.separator();
            let a = &prep.audit;
            let g_col = if a.quality_grade.starts_with('A') {
                Color32::from_rgb(46, 204, 113)
            } else if a.quality_grade.starts_with('B') {
                Color32::from_rgb(241, 196, 15)
            } else {
                Color32::from_rgb(235, 77, 75)
            };
            ui.colored_label(g_col, RichText::new(&a.quality_grade).strong());
            if let Some(res) = a.resolution_a {
                ui.small(format!(
                    "Resolución: {res:.2} Å | R-free: {} | Carga neta: {:+}",
                    a.r_free
                        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}")),
                    prep.protonation.total_protein_charge
                ));
            } else if a.is_alphafold {
                ui.small(format!(
                    "AlphaFold pLDDT medio: {:.1} | Carga neta: {:+}",
                    a.mean_b_factor_or_plddt, prep.protonation.total_protein_charge
                ));
            }
            ui.small(format!(
                "Altlocs resueltos: {} | Átomos faltantes: {} | Flips: {} | Rotores OH: {}",
                a.altlocs_resolved.len(),
                a.missing_heavy_atoms.len(),
                prep.hbond_opt.flips_applied.len(),
                prep.hbond_opt.polar_h_rotors_optimized
            ));
            for iss in a.issues.iter().take(6) {
                let c = match iss.severity {
                    AuditSeverity::Critical => Color32::from_rgb(235, 77, 75),
                    AuditSeverity::Warning => Color32::from_rgb(241, 196, 15),
                    AuditSeverity::Info => Color32::from_rgb(130, 180, 240),
                };
                ui.colored_label(
                    c,
                    RichText::new(format!("• {}: {}", iss.category, iss.message)).small(),
                );
            }
        }

        ui.separator();
        ui.heading("Aguas Puente Estructurales y Metales");
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(
                &mut self.metal_coordination,
                "Coordinación metálica AutoDock4Zn",
            );
            if ui.button("Escanear aguas puente").clicked() {
                self.detect_waters_now();
            }
        });
        let mut changed = false;
        if self.bridging_waters.is_empty() {
            ui.small("No hay aguas puente detectadas dentro de la GridBox actual.");
        }
        for bw in &self.bridging_waters {
            let mut kept = self.kept_water_resseqs.contains(&bw.res_seq);
            let lbl = format!(
                "HOH {} ({} H-bonds: {})",
                bw.res_seq,
                bw.receptor_hbonds,
                bw.lining_residues
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if ui.checkbox(&mut kept, lbl).changed() {
                if kept {
                    self.kept_water_resseqs.insert(bw.res_seq);
                } else {
                    self.kept_water_resseqs.remove(&bw.res_seq);
                }
                changed = true;
            }
        }
        if changed {
            self.rebuild_receptor_with_kept_waters();
        }
    }

    fn ui_pharmacophore_site_miniapp(&mut self, ui: &mut egui::Ui) {
        ui.heading("Site Blueprint (MIFs 7 Sondas y Distancias)");
        ui.checkbox(
            &mut self.blueprint_use_holo,
            "Incluir ligando cargado (consenso Holo + Apo)",
        );
        ui.horizontal_wrapped(|ui| {
            if ui.button("▶ Analizar Sitio Activo (MIFs)").clicked() {
                self.analyze_active_site_now();
            }
            if ui.button("Aplicar → Restricciones").clicked() {
                self.apply_blueprint_to_docking();
            }
            if ui.small_button("Cargar .pharm.json").clicked() {
                self.load_blueprint_dialog();
            }
            if ui.small_button("Exportar .pharm.json / .md").clicked() {
                self.export_blueprint_dialog();
            }
        });
        let mut bp_changed = false;
        if let Some(bp) = &mut self.site_blueprint {
            let g = &bp.geometry;
            ui.small(format!(
                "Volumen: {:.0} Å³ | Dimensiones: {:.1}×{:.1}×{:.1} Å",
                g.accessible_volume_a3,
                g.principal_dims_a[0],
                g.principal_dims_a[1],
                g.principal_dims_a[2]
            ));
            ui.small(format!(
                "Hidrofóbico {:.0}% / Polar {:.0}% | MW recomendado {:.0}–{:.0} Da",
                g.hydrophobic_fraction * 100.0,
                g.polar_fraction * 100.0,
                g.recommended_mw_range[0],
                g.recommended_mw_range[1]
            ));
            ui.separator();
            ui.strong("Hotspots (activa/desactiva para recalcular matriz):");
            for f in &mut bp.features {
                let src_tag = match f.source {
                    FeatureSource::ApoMif => "Apo",
                    FeatureSource::HybridApoHolo => "Hyb",
                    FeatureSource::HoloValidated => "Holo",
                    FeatureSource::UserDefined => "User",
                };
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(
                            &mut f.enabled,
                            format!("{} {:?} [{}]", f.id, f.kind, src_tag),
                        )
                        .changed()
                    {
                        bp_changed = true;
                    }
                    ui.small(format!("{} ({:.1} kcal)", f.key_residue, f.energy_kcal));
                });
            }
            if bp_changed {
                bp.rebuild_distance_matrix();
            }
            if !bp.distance_matrix.is_empty() {
                ui.separator();
                ui.strong(format!(
                    "Distancias óptimas ({} pares):",
                    bp.distance_matrix.len()
                ));
                for d in bp.distance_matrix.iter().take(12) {
                    ui.small(format!(
                        "{} ↔ {}: {:.2} Å (rango {:.1}–{:.1})",
                        d.from_id, d.to_id, d.ideal_distance_a, d.min_distance_a, d.max_distance_a
                    ));
                }
            }
        }
        if bp_changed {
            self.sync_pharmacophore_visuals();
        }

        ui.separator();
        ui.heading("Restricciones manuales y Cadenas Flexibles");
        ui.label("Residuos flexibles (p. ej. A:ASP189,A:TRP79):");
        ui.text_edit_singleline(&mut self.flex_residues_input);
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("pharm_kind_miniapp")
                .selected_text(format!("{:?}", self.new_pharm_kind))
                .width(120.0)
                .show_ui(ui, |ui| {
                    for k in [
                        PharmacophoreKind::HDonor,
                        PharmacophoreKind::HAcceptor,
                        PharmacophoreKind::Aromatic,
                        PharmacophoreKind::Hydrophobic,
                        PharmacophoreKind::PositiveIonizable,
                        PharmacophoreKind::NegativeIonizable,
                        PharmacophoreKind::MetalChelate,
                    ] {
                        ui.selectable_value(&mut self.new_pharm_kind, k, format!("{k:?}"));
                    }
                });
            ui.add(
                egui::DragValue::new(&mut self.new_pharm_radius)
                    .speed(0.1)
                    .range(0.5..=5.0)
                    .prefix("R="),
            );
            if ui.button("+ Esfera en Átomo/Centro").clicked() {
                let ctr = self
                    .selected_atom_idx
                    .and_then(|i| self.ligand.as_ref().and_then(|l| l.atoms.get(i)))
                    .map_or(self.grid_box.center, |a| a.coords);
                self.constraints
                    .push(DockingConstraint::PharmacophoreSphere {
                        center: ctr,
                        radius: self.new_pharm_radius,
                        kind: self.new_pharm_kind,
                        weight: 4.0,
                    });
                self.sync_pharmacophore_visuals();
            }
            if !self.constraints.is_empty() && ui.button("Limpiar").clicked() {
                self.constraints.clear();
                self.sync_pharmacophore_visuals();
            }
        });
        ui.small(format!("Restricciones activas: {}", self.constraints.len()));
    }

    fn ui_hyde_audit_miniapp(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let mut chg = false;
            chg |= ui
                .checkbox(&mut self.viewport_opts.show_hyde_coronas, "Coronas HYDE")
                .changed();
            chg |= ui
                .checkbox(&mut self.viewport_opts.show_torsion_lights, "Torsiones")
                .changed();
            chg |= ui
                .checkbox(
                    &mut self.viewport_opts.show_interactions,
                    "Interacciones 3D",
                )
                .changed();
            if chg {
                self.scene_dirty = true;
            }
        });
        ui.separator();

        if let Some(rep) = &self.hyde_report {
            if let Some(pb) = &rep.posebusters {
                let (col, badge) = if pb.valid {
                    (
                        Color32::from_rgb(46, 204, 113),
                        "PASS PoseBusters geom. subset (5/5)",
                    )
                } else {
                    (
                        Color32::from_rgb(235, 77, 75),
                        "WARN PoseBusters geom. subset",
                    )
                };
                ui.colored_label(col, RichText::new(badge).strong())
                    .on_hover_text(&pb.summary);
            }
            let vina_v = self.vina_score_kcal.unwrap_or(rep.total_delta_g_kcal);
            let cons = consensus_affinity_kcal(vina_v, rep.total_delta_g_kcal);
            ui.label(format!(
                "Vina: {:.2} | HYDE: {:.2} | Consenso: {:.2} kcal/mol",
                vina_v, rep.total_delta_g_kcal, cons
            ));
            ui.label(format!(
                "Ki estimada: {} [{} – {}] | LE: {:.3}",
                format_ki_nm(rep.estimated_ki_nm),
                format_ki_nm(rep.ki_range_nm.0),
                format_ki_nm(rep.ki_range_nm.1),
                rep.ligand_efficiency
            ));

            if let Some(tr) = &rep.torsion_report {
                ui.horizontal(|ui| {
                    ui.strong("Semáforo Torsiones:");
                    ui.colored_label(
                        Color32::from_rgb(46, 204, 113),
                        format!("{} Verdes", tr.green_count),
                    );
                    ui.colored_label(
                        Color32::from_rgb(241, 196, 15),
                        format!("{} Amarillas", tr.yellow_count),
                    );
                    ui.colored_label(
                        Color32::from_rgb(235, 77, 75),
                        format!("{} Rojas", tr.red_count),
                    );
                    ui.small(format!("(+{:.2} kcal tensión)", tr.total_strain_kcal));
                });
                if !tr.torsions.is_empty() {
                    egui::CollapsingHeader::new("Diedros rotables")
                        .default_open(false)
                        .show(ui, |ui| {
                            for t in &tr.torsions {
                                let c = match t.status {
                                    TorsionStatus::Green => Color32::from_rgb(46, 204, 113),
                                    TorsionStatus::Yellow => Color32::from_rgb(241, 196, 15),
                                    TorsionStatus::Red => Color32::from_rgb(235, 77, 75),
                                };
                                ui.horizontal(|ui| {
                                    ui.colored_label(c, "●");
                                    ui.small(format!(
                                        "{}-{} | {} | {:.0}° (+{:.2})",
                                        t.atom_u,
                                        t.atom_v,
                                        t.pattern,
                                        t.dihedral_deg,
                                        t.strain_kcal
                                    ));
                                });
                            }
                        });
                }
            }
        } else {
            ui.small("Carga o acopla un ligando para ver el análisis HYDE v2 y PoseBusters.");
        }

        ui.separator();
        ui.heading("Desglose HYDE por átomo (clic para seleccionar en 3D)");
        egui::ScrollArea::vertical()
            .id_salt("atom_hyde_mini_scroll")
            .max_height(200.0)
            .show(ui, |ui| {
                if let Some(rep) = &self.hyde_report {
                    for sc in &rep.atom_scores {
                        let col = Color32::from_rgb(
                            (sc.corona_color[0] * 255.0) as u8,
                            (sc.corona_color[1] * 255.0) as u8,
                            (sc.corona_color[2] * 255.0) as u8,
                        );
                        ui.horizontal(|ui| {
                            ui.colored_label(col, "●");
                            let sel = self.selected_atom_idx == Some(sc.atom_index);
                            if ui
                                .selectable_label(
                                    sel,
                                    format!(
                                        "#{} {} ({:+.2})",
                                        sc.atom_index, sc.element, sc.delta_g_kcal
                                    ),
                                )
                                .clicked()
                            {
                                self.selected_atom_idx = Some(sc.atom_index);
                                self.scene_dirty = true;
                            }
                            ui.small(&sc.diagnostic);
                        });
                    }
                }
            });

        ui.separator();
        ui.heading("Interacciones 3D direccionales");
        egui::ScrollArea::vertical()
            .id_salt("inter_mini_scroll")
            .max_height(150.0)
            .show(ui, |ui| {
                if let Some(rep) = &self.hyde_report {
                    for inter in &rep.interactions {
                        let ang_str = inter
                            .angle_deg
                            .map_or_else(String::new, |a| format!(" | {a:.0}°"));
                        ui.small(format!(
                            "{:?} | {} | {:.2} Å{ang_str} ({:+.2} kcal)",
                            inter.kind, inter.rec_residue, inter.distance_a, inter.energy_kcal
                        ));
                    }
                }
            });
    }

    fn ui_inspirator_admet_miniapp(&mut self, ui: &mut egui::Ui) {
        ui.heading("Inspirator In-Pocket (32 Sustituyentes)");
        ui.small("Haz clic en un átomo del ligando en el visor 3D (o en HYDE) y elige un grupo funcional para mutar y minimizar al instante.");
        ui.horizontal(|ui| {
            ui.label(format!(
                "Átomo ancla seleccionado: {}",
                self.selected_atom_idx
                    .map_or_else(|| "Ninguno".to_string(), |i| format!("#{i}"))
            ));
            if !self.pose_history.is_empty()
                && ui.button("↩ Deshacer (Ctrl+Z)").clicked()
                && let Some(prev) = self.pose_history.pop()
            {
                self.ligand = Some(prev);
                self.rescore_active_complex();
                self.scene_dirty = true;
            }
        });
        ui.horizontal_wrapped(|ui| {
            for cat in [
                InspiratorCategory::HalogensSmall,
                InspiratorCategory::AlkylFluoro,
                InspiratorCategory::PolarHBond,
                InspiratorCategory::RingsBioisosteres,
            ] {
                ui.selectable_value(&mut self.inspirator_cat, cat, cat.label());
            }
        });
        ui.horizontal_wrapped(|ui| {
            for &preset in self.inspirator_cat.presets() {
                if ui.button(preset.label()).clicked() {
                    self.apply_mutation(preset);
                }
            }
        });
        if let Some((lbl, ddg)) = &self.last_mutation_delta {
            let col = if *ddg <= 0.0 {
                Color32::LIGHT_GREEN
            } else {
                Color32::LIGHT_RED
            };
            ui.colored_label(
                col,
                format!("Última mutación {lbl}: ΔΔG = {ddg:+.2} kcal/mol"),
            );
        }

        ui.separator();
        ui.heading("Vista previa ADMET y envío a Suite");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Calcular ADMET rápido").clicked()
                && let Some(lig) = &self.ligand
            {
                self.admet_preview = Some(evaluate_admet(lig));
            }
            if ui.button("Abrir en AdmetCraft (ADMET/PBPK)").clicked() {
                self.open_in_admetcraft();
            }
            if ui.button("Enviar a ChemCraft (SAR 2D/3D)").clicked() {
                self.open_in_chemcraft();
            }
        });
        if let Some(adm) = &self.admet_preview {
            ui.label(format!(
                "MW {:.1} Da | cLogP {:.2} | TPSA {:.1} Å² | QED {:.2} | Violaciones Lipinski: {}",
                adm.mw, adm.clogp, adm.tpsa, adm.qed_score, adm.lipinski_violations
            ));
        }
    }

    fn ui_campaign_suite_miniapp(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("▶ Ejecutar Cribado Virtual").clicked() {
                self.run_campaign_now();
            }
            if ui.button("Exportar CSV").clicked() {
                self.export_campaign_csv();
            }
            if ui.button("Exportar Poses (.sdf)").clicked() {
                self.export_poses_sdf();
            }
            if ui.button("Abrir en BiomolCraft (ViewDockX)").clicked() {
                self.send_to_biomolcraft_now();
            }
            if ui.button("Enviar a ChemCraft").clicked() {
                self.open_in_chemcraft();
            }
            if ui.button("Abrir en AdmetCraft").clicked() {
                self.open_in_admetcraft();
            }
        });
        if let Some(rep) = &self.campaign_report
            && let Some(enr) = &rep.enrichment
        {
            ui.colored_label(
                Color32::from_rgb(56, 189, 248),
                format!(
                    "Enriquecimiento — ROC AUC: {:.3} | BEDROC20: {:.3} | EF1%: {:.2} | EF5%: {:.2}",
                    enr.roc_auc, enr.bedroc_20, enr.ef_1_percent, enr.ef_5_percent
                ),
            );
        }
        ui.separator();
        ui.strong("Ranking Multiparamétrico (haz clic en #Rank para cargar esa pose en el 3D):");
        egui::ScrollArea::vertical()
            .id_salt("campaign_table_mini_scroll")
            .max_height(260.0)
            .show(ui, |ui| {
                egui::Grid::new("mpo_table_mini")
                    .striped(true)
                    .show(ui, |ui| {
                        for h in [
                            "Rank",
                            "Compuesto",
                            "Vina ΔG",
                            "HYDE ΔG",
                            "Ki (nM)",
                            "LE",
                            "MPO",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        if let Some(rep) = &self.campaign_report {
                            for cand in &rep.results {
                                if ui
                                    .selectable_label(false, format!("#{}", cand.rank))
                                    .clicked()
                                {
                                    self.ligand = Some(cand.best_pose.molecule.clone());
                                    self.vina_score_kcal = Some(cand.best_affinity_kcal);
                                    self.hyde_report = Some(cand.hyde_report.clone());
                                    self.scene_dirty = true;
                                }
                                ui.label(&cand.name);
                                ui.label(format!("{:.2}", cand.best_affinity_kcal));
                                ui.label(format!("{:.2}", cand.hyde_delta_g_kcal));
                                ui.label(format_ki_nm(cand.estimated_ki_nm));
                                ui.label(format!("{:.3}", cand.ligand_efficiency));
                                ui.label(format!("{:.3}", cand.mpo_score));
                                ui.end_row();
                            }
                        }
                    });
            });
    }

    fn render_floating_mini_apps(&mut self, ctx: &egui::Context) {
        let open_list: Vec<MiniAppId> = self.workspace.open_apps.iter().copied().collect();
        let screen = ctx.content_rect();

        for id in open_list {
            let meta = mini_app_meta(id);
            let mut is_open = true;
            let is_expanded = self.workspace.expanded_apps.contains(&id);
            let mut toggle_expand = false;

            let default_x = (screen.left() + meta.default_offset[0]).clamp(
                screen.left() + 24.0,
                (screen.right() - 420.0).max(screen.left() + 24.0),
            );
            let default_y = (screen.top() + meta.default_offset[1]).clamp(
                screen.top() + 86.0,
                (screen.bottom() - 340.0).max(screen.top() + 86.0),
            );
            let mut win = egui::Window::new(meta.window_title)
                .id(egui::Id::unique(("dockcraft_miniapp", id)))
                .open(&mut is_open)
                .movable(true)
                .resizable(true)
                .collapsible(true)
                .min_size(egui::vec2(380.0, 300.0))
                .default_pos(egui::pos2(default_x, default_y))
                .default_size(egui::vec2(meta.default_size[0], meta.default_size[1]));

            if is_expanded {
                win = win.fixed_size(egui::vec2(
                    (screen.width() * 0.84).max(640.0),
                    (screen.height() * 0.78).max(500.0),
                ));
            }

            win.show(ctx, |ui| {
                if render_mini_app_header(ui, meta, is_expanded) {
                    toggle_expand = true;
                }
                egui::ScrollArea::vertical()
                    .id_salt(("dockcraft_miniapp_scroll", id))
                    .show(ui, |ui| match id {
                        MiniAppId::Tutorials => self.ui_tutorials_miniapp(ui),
                        MiniAppId::DockingGridBox => self.ui_docking_gridbox_miniapp(ui),
                        MiniAppId::ReceptorPrepWaters => self.ui_receptor_prep_waters_miniapp(ui),
                        MiniAppId::PharmacophoreSite => self.ui_pharmacophore_site_miniapp(ui),
                        MiniAppId::HydeAudit => self.ui_hyde_audit_miniapp(ui),
                        MiniAppId::InspiratorAdmet => self.ui_inspirator_admet_miniapp(ui),
                        MiniAppId::CampaignSuite => self.ui_campaign_suite_miniapp(ui),
                    });
            });

            if toggle_expand {
                self.workspace.toggle_expand(id);
            }
            if !is_open {
                self.workspace.close(id);
            }
        }
    }
}

impl eframe::App for DockCraftApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.process_dialog_answers();
        self.sync_theme_and_prefs(&ctx);

        // Craft keyboard shortcuts
        let typing = ctx.egui_wants_keyboard_input();
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::K)) {
            self.palette_open = !self.palette_open;
        }
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::O)) {
            self.open_receptor_dialog();
        }
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::S)) {
            let shift = ctx.input(|i| i.modifiers.shift);
            self.save_project(shift);
        }
        if !typing && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::D)) {
            self.run_docking_now();
        }
        if !typing
            && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Z))
            && let Some(prev) = self.pose_history.pop()
        {
            self.ligand = Some(prev);
            self.rescore_active_complex();
            self.scene_dirty = true;
        }

        self.sync_viewport_payload();

        // 1. Unified Craft Menu Bar
        // 0. Dynamic CraftBio Suite Ribbon
        egui::Panel::top("craftbio_suite_ribbon").show(ui, |ui| {
            let act = render_suite_ribbon_with_actions(ui, "dockcraft", &self.kb_cache.ribbon);
            if act.refresh_requested {
                self.kb_cache.reload();
                self.status_line = "Reloaded CraftBio Suite registry & KB overlays.".to_string();
            }
            if let Some(tool_id) = act.clicked_tool {
                match launch_suite_tool(&tool_id) {
                    Ok(msg) => self.status_line = msg,
                    Err(err) => self.status_line = format!("Suite launcher: {err}"),
                }
            }
        });

        egui::Panel::top("craft_menu_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.label(
                    RichText::new("DockCraft")
                        .strong()
                        .color(AppAccent::DOCK_VIOLET.color32()),
                );
                ui.label(RichText::new(format!("v{APP_VERSION}")).small().weak());
                ui.separator();

                ui.menu_button("File", |ui| {
                    if ui.button("Open Receptor (.pdb/.cif)... (Ctrl+O)").clicked() {
                        self.open_receptor_dialog();
                        ui.close();
                    }
                    if ui
                        .button("Open Ligand / Library (.sdf/.smi/.chemcraft)...")
                        .clicked()
                    {
                        self.open_ligand_dialog();
                        ui.close();
                    }
                    if ui.button("Open Project (.dockcraft)...").clicked() {
                        self.open_project_dialog();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Save Project (Ctrl+S)").clicked() {
                        self.save_project(false);
                        ui.close();
                    }
                    if ui.button("Save Project As... (Ctrl+Shift+S)").clicked() {
                        self.save_project(true);
                        ui.close();
                    }
                    ui.separator();
                    ui.menu_button("Export Structures / Data", |ui| {
                        if ui.button("Docked Poses (.sdf)...").clicked() {
                            self.export_poses_sdf();
                            ui.close();
                        }
                        if ui.button("Prepared Receptor (.pdb)...").clicked() {
                            self.export_receptor_pdb();
                            ui.close();
                        }
                        if ui.button("Screening Results (.csv)...").clicked() {
                            self.export_campaign_csv();
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("PyMOL Scene (.pml)...").clicked() {
                            self.export_interop_dialog(true);
                            ui.close();
                        }
                        if ui.button("ChimeraX Scene (.cxc)...").clicked() {
                            self.export_interop_dialog(false);
                            ui.close();
                        }
                    });
                    ui.separator();
                    if ui.button("Load Demo Showcase (1STP)").clicked() {
                        let (rec, lig) = build_demo_showcase();
                        self.raw_receptor_with_waters = Some(rec.clone());
                        self.receptor = Some(rec);
                        self.ligand = Some(lig);
                        self.kept_water_resseqs.clear();
                        self.constraints.clear();
                        self.detect_pockets_now();
                        self.rescore_active_complex();
                        self.scene_dirty = true;
                        ui.close();
                    }
                });

                ui.menu_button("Edit", |ui| {
                    if ui
                        .add_enabled(
                            !self.pose_history.is_empty(),
                            egui::Button::new("Undo Mutation (Ctrl+Z)"),
                        )
                        .clicked()
                    {
                        if let Some(prev) = self.pose_history.pop() {
                            self.ligand = Some(prev);
                            self.rescore_active_complex();
                            self.scene_dirty = true;
                        }
                        ui.close();
                    }
                    if ui.button("Center GridBox on Ligand").clicked() {
                        if let Some(lig) = &self.ligand
                            && let Ok(gb) = GridBox::from_ligand(lig, 6.0)
                        {
                            self.grid_box = gb;
                            self.scene_dirty = true;
                        }
                        ui.close();
                    }
                    if ui.button("Clear Pharmacophore Constraints").clicked() {
                        self.constraints.clear();
                        self.sync_pharmacophore_visuals();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Command Palette (Ctrl+K)").clicked() {
                        self.palette_open = true;
                        ui.close();
                    }
                });

                ui.menu_button("View", |ui| {
                    let mut changed = false;
                    changed |= ui
                        .checkbox(
                            &mut self.viewport_opts.show_receptor_backbone,
                            "Receptor Backbone",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.viewport_opts.show_pocket_residues,
                            "Pocket Residues",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.viewport_opts.show_pocket_cloud, "Pocket Cloud")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.viewport_opts.show_hyde_coronas, "HYDE Coronas")
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.viewport_opts.show_torsion_lights,
                            "Torsion Traffic-Lights",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.viewport_opts.show_waters_metals,
                            "Waters & Metals",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.viewport_opts.show_interactions, "3D Interactions")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.viewport_opts.show_grid_box, "Docking GridBox")
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.viewport_opts.show_exclusion_spheres,
                            "Site Exclusion Spheres",
                        )
                        .changed();
                    if changed {
                        self.scene_dirty = true;
                    }
                    ui.separator();
                    ui.checkbox(&mut self.dark_mode, "Dark Theme");
                    if ui
                        .checkbox(
                            &mut self.use_system_titlebar,
                            "Use System Titlebar (restart)",
                        )
                        .changed()
                    {
                        self.status_line =
                            "Window frame preference saved (restart to apply).".to_string();
                    }
                    ui.separator();
                    if ui.button("Reset 3D Camera").clicked() {
                        self.camera = Camera3D::default();
                        let c = self.grid_box.center;
                        self.camera
                            .focus_on([c[0] as f32, c[1] as f32, c[2] as f32], 16.0);
                        ui.close();
                    }
                });

                ui.menu_button("Docking", |ui| {
                    if ui
                        .button("Prepare & Audit Receptor (pKa / H-Bond Flips)")
                        .clicked()
                    {
                        self.run_prot_prep_now();
                        ui.close();
                    }
                    if ui.button("Detect Binding Pockets").clicked() {
                        self.detect_pockets_now();
                        ui.close();
                    }
                    if ui
                        .button("Analyze Active Site (MIFs & Distances)")
                        .clicked()
                    {
                        self.analyze_active_site_now();
                        ui.close();
                    }
                    if ui.button("Load Site Blueprint (.pharm.json)...").clicked() {
                        self.load_blueprint_dialog();
                        ui.close();
                    }
                    if ui
                        .button("Export Site Blueprint (.pharm.json / .md)...")
                        .clicked()
                    {
                        self.export_blueprint_dialog();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Detect Bridging Waters").clicked() {
                        self.detect_waters_now();
                        ui.close();
                    }
                    if ui.button("Run Docking (Ctrl+D)").clicked() {
                        self.run_docking_now();
                        ui.close();
                    }
                    if ui.button("Run Virtual Screening").clicked() {
                        self.run_campaign_now();
                        ui.close();
                    }
                    ui.separator();
                    ui.checkbox(
                        &mut self.metal_coordination,
                        "AutoDock4Zn Metal Coordination",
                    );
                    ui.checkbox(&mut self.hyde_rerank, "HYDE v2 + Torsion Consensus Re-rank");
                });

                ui.menu_button("Apps", |ui| {
                    if ui
                        .button(
                            RichText::new("Visualizar en BiomolCraft (ViewDockX · Craft Link)")
                                .strong(),
                        )
                        .clicked()
                    {
                        self.send_to_biomolcraft_now();
                        ui.close();
                    }
                    if ui
                        .button("Tomar GridBox desde BiomolCraft (Craft Link)")
                        .clicked()
                    {
                        self.grab_box_from_biomolcraft();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Abrir en AdmetCraft (ADMET & PK)").clicked() {
                        self.open_in_admetcraft();
                        ui.close();
                    }
                    if ui.button("Enviar a ChemCraft (2D/3D SAR)").clicked() {
                        self.open_in_chemcraft();
                        ui.close();
                    }
                    ui.separator();
                    ui.menu_button("ChimeraX (fallback)", |ui| {
                        if ui.button("Visualizar en ChimeraX").clicked() {
                            self.launch_chimerax_now();
                            ui.close();
                        }
                        if ui.button("Tomar caja desde ChimeraX").clicked() {
                            self.grab_box_from_chimerax();
                            ui.close();
                        }
                    });
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Ctrl+K").clicked() {
                        self.palette_open = !self.palette_open;
                    }
                    let mut mode = ThemeMode::from_dark(self.dark_mode);
                    if theme_toggle_button(ui, &mut mode) {
                        self.dark_mode = mode.is_dark();
                    }
                });
            });
        });

        // 2. Single-Row Quick Toolbar
        egui::Panel::top("quick_toolbar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Open Rec").clicked() {
                    self.open_receptor_dialog();
                }
                if ui.button("Open Lig").clicked() {
                    self.open_ligand_dialog();
                }
                if ui.button("Save").clicked() {
                    self.save_project(false);
                }
                ui.separator();
                if ui.button("Pockets").clicked() {
                    self.detect_pockets_now();
                    if !self.workspace.show_classic_side_panels {
                        self.workspace.open(MiniAppId::DockingGridBox);
                    }
                }
                if ui.button(RichText::new("Dock").strong()).clicked() {
                    self.run_docking_now();
                    if !self.workspace.show_classic_side_panels {
                        self.workspace.open(MiniAppId::HydeAudit);
                    }
                }
                if ui.button("Screen").clicked() {
                    self.run_campaign_now();
                    if !self.workspace.show_classic_side_panels {
                        self.workspace.open(MiniAppId::CampaignSuite);
                    }
                }
                egui::ComboBox::from_id_salt("sf_combo")
                    .selected_text(match self.scoring {
                        ScoringFunction::Vina => "Vina",
                        ScoringFunction::Vinardo => "Vinardo",
                        ScoringFunction::DockCraftHybrid => "Hybrid",
                    })
                    .width(74.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.scoring, ScoringFunction::Vina, "Vina");
                        ui.selectable_value(&mut self.scoring, ScoringFunction::Vinardo, "Vinardo");
                        ui.selectable_value(
                            &mut self.scoring,
                            ScoringFunction::DockCraftHybrid,
                            "Hybrid",
                        );
                    });
                ui.add(egui::Slider::new(&mut self.exhaustiveness, 1..=16).text("Exh"));
                ui.checkbox(&mut self.hyde_rerank, "HYDE");
                ui.separator();
                if ui.button(RichText::new("ChemCraft").strong()).clicked() {
                    self.open_in_chemcraft();
                }
                if ui.button(RichText::new("AdmetCraft").strong()).clicked() {
                    self.open_in_admetcraft();
                }
                if ui.button(RichText::new("BiomolCraft").strong()).clicked() {
                    self.send_to_biomolcraft_now();
                }
                if ui.button("Box ← BiomolCraft").clicked() {
                    self.grab_box_from_biomolcraft();
                }
            });
        });

        // 2b. Floating Mini-Apps Launcher Bar (movable, resizable & 1-click expandable windows)
        egui::Panel::top("dockcraft_miniapp_bar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Mini-Apps:");
                for meta in ALL_MINI_APPS {
                    let is_open = self.workspace.open_apps.contains(&meta.id);
                    let resp = ui
                        .selectable_label(is_open, meta.short_label)
                        .on_hover_text(format!(
                            "{}\n\nCuándo usarla: {}",
                            meta.what_it_does, meta.when_to_use
                        ));
                    if resp.clicked() {
                        self.workspace.toggle(meta.id);
                    }
                }
                ui.separator();
                ui.checkbox(
                    &mut self.workspace.show_classic_side_panels,
                    "Paneles clásicos",
                )
                .on_hover_text(
                    "Muestra/oculta los paneles laterales clásicos fijos junto al visor 3D",
                );
                if !self.workspace.open_apps.is_empty()
                    && ui.small_button("Cerrar ventanas").clicked()
                {
                    self.workspace.open_apps.clear();
                    self.workspace.expanded_apps.clear();
                }
            });
        });

        // 3. Compact Status Bar (or full classic screening bottom panel when classic mode is enabled)
        if self.workspace.show_classic_side_panels {
            egui::Panel::bottom("bottom_campaign")
                .resizable(true)
                .default_size(155.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(format!("DockCraft v{APP_VERSION}"));
                        ui.separator();
                        ui.label(&self.status_line);
                    });
                    ui.separator();
                    self.ui_campaign_suite_miniapp(ui);
                });
        } else {
            status_bar(
                ui,
                "bottom_status_bar",
                |ui| {
                    ui.strong(format!("DockCraft v{APP_VERSION}"));
                    ui.separator();
                    ui.label(&self.status_line);
                },
                |ui| {
                    if ui.small_button("📊 Tabla Cribado & Suite").clicked() {
                        self.workspace.open(MiniAppId::CampaignSuite);
                    }
                    if ui.small_button("📚 Tutoriales").clicked() {
                        self.workspace.open(MiniAppId::Tutorials);
                    }
                },
            );
        }

        // 4 & 5. Optional Classic Docked Side Panels (off by default so the 3D viewport is huge)
        if self.workspace.show_classic_side_panels {
            egui::Panel::left("left_pyrx")
                .resizable(true)
                .default_size(280.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.ui_docking_gridbox_miniapp(ui);
                        ui.separator();
                        egui::CollapsingHeader::new("Receptor Prep & Audit (pKa / Flips)")
                            .default_open(false)
                            .show(ui, |ui| self.ui_receptor_prep_waters_miniapp(ui));
                        egui::CollapsingHeader::new("Site Blueprint (MIFs) & Farmacóforo")
                            .default_open(false)
                            .show(ui, |ui| self.ui_pharmacophore_site_miniapp(ui));
                    });
                });

            egui::Panel::right("right_hyde")
                .resizable(true)
                .default_size(335.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.ui_hyde_audit_miniapp(ui);
                        ui.separator();
                        self.ui_inspirator_admet_miniapp(ui);
                        ui.separator();
                        egui::CollapsingHeader::new("KB Selectivity, Decoys & Anti-Targets")
                            .default_open(true)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Target:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.kb_target_query)
                                            .desired_width(120.0)
                                            .hint_text("e.g. STAT3"),
                                    );
                                });
                                let brief = kb_docking_selectivity_brief(
                                    &self.kb_cache.kb,
                                    &self.kb_target_query,
                                    self.kb_cache.active_context(),
                                );
                                render_kb_docking_brief(
                                    ui,
                                    &brief,
                                    AppAccent::DOCK_VIOLET.color32(),
                                );
                            });
                    });
                });
        }

        // 6. Central 3D wgpu Viewport
        egui::CentralPanel::default().show(ui, |ui| {
            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());

            if resp.dragged_by(egui::PointerButton::Primary) {
                let d = resp.drag_delta();
                self.camera.orbit(d.x, d.y);
            }
            if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
            {
                let d = resp.drag_delta();
                self.camera.pan(d.x, d.y);
            }
            if resp.hovered() {
                let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.01 {
                    self.camera.zoom(scroll);
                }
            }
            if resp.clicked()
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let nx = ((pos.x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
                let ny = 1.0 - ((pos.y - rect.top()) / rect.height().max(1.0)) * 2.0;
                let aspect = rect.width() / rect.height().max(1.0);
                let (ro, rd) = self.camera.screen_ray(nx, ny, aspect);
                if let Ok(guard) = self.shared_payload.read()
                    && let Some(hit) = pick_atom_ray(ro, rd, &guard.scene.pickable_ligand_atoms)
                {
                    self.selected_atom_idx = Some(hit);
                    self.scene_dirty = true;
                    self.status_line = format!("Picked ligand atom #{hit} in 3D.");
                }
            }

            let ppp = ctx.pixels_per_point();
            let px_w = ((rect.width() * ppp).round() as u32).max(64);
            let px_h = ((rect.height() * ppp).round() as u32).max(64);
            let cb = DockPaintCallback::into_paint_callback(
                rect,
                [px_w, px_h],
                Arc::clone(&self.shared_payload),
            );
            ui.painter().add(cb);
        });

        // 6b. Floating, movable, resizable & expandable Mini-Applications
        self.render_floating_mini_apps(&ctx);

        // 7. Command Palette (Ctrl+K) — clean PyMOL / ChimeraX / Craft Suite actions
        if self.palette_open {
            egui::Window::new("Command Palette (Ctrl+K)")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_TOP, [0.0, 48.0])
                .show(&ctx, |ui| {
                    ui.text_edit_singleline(&mut self.palette_query);
                    let q = self.palette_query.to_ascii_lowercase();
                    let cmds = [
                        ("Detect Binding Pockets", 0usize),
                        ("Detect Structural Bridging Waters", 1),
                        ("Run Docking (Vina + Metal + HYDE Consensus)", 2),
                        ("Toggle HYDE Coronas", 3),
                        ("Toggle Torsion Traffic-Lights", 4),
                        ("Open in AdmetCraft (ADMET & PK)", 5),
                        ("Send to ChemCraft (SAR)", 6),
                        ("Open in BiomolCraft ViewDockX (Craft Link)", 12),
                        ("Grab GridBox from BiomolCraft (Craft Link)", 13),
                        ("Launch ChimeraX Scene (fallback)", 7),
                        ("Grab GridBox from ChimeraX (fallback)", 8),
                        ("Export PyMOL (.pml)", 9),
                        ("Export ChimeraX (.cxc)", 10),
                        ("Reset 3D Camera", 11),
                    ];
                    for (label, code) in cmds {
                        if !q.is_empty() && !label.to_ascii_lowercase().contains(&q) {
                            continue;
                        }
                        if ui.button(label).clicked() {
                            match code {
                                0 => self.detect_pockets_now(),
                                1 => self.detect_waters_now(),
                                2 => self.run_docking_now(),
                                3 => {
                                    self.viewport_opts.show_hyde_coronas =
                                        !self.viewport_opts.show_hyde_coronas;
                                    self.scene_dirty = true;
                                }
                                4 => {
                                    self.viewport_opts.show_torsion_lights =
                                        !self.viewport_opts.show_torsion_lights;
                                    self.scene_dirty = true;
                                }
                                5 => self.open_in_admetcraft(),
                                6 => self.open_in_chemcraft(),
                                7 => self.launch_chimerax_now(),
                                8 => self.grab_box_from_chimerax(),
                                9 => self.export_interop_dialog(true),
                                10 => self.export_interop_dialog(false),
                                12 => self.send_to_biomolcraft_now(),
                                13 => self.grab_box_from_biomolcraft(),
                                _ => {
                                    self.camera = Camera3D::default();
                                }
                            }
                            self.palette_open = false;
                        }
                    }
                });
        }

        self.dialogs.show_pending(Some(frame));
    }

    fn on_exit(&mut self) {
        let _ = self.settings.flush();
    }
}

#[derive(Debug, Clone, Default)]
struct StartupDockArgs {
    file: Option<PathBuf>,
    box_center: Option<[f64; 3]>,
    box_size: Option<[f64; 3]>,
}

fn parse_vec3_csv(s: &str) -> Option<[f64; 3]> {
    let parts: Vec<f64> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    if parts.len() == 3 && parts.iter().all(|v| v.is_finite()) {
        Some([parts[0], parts[1], parts[2]])
    } else {
        None
    }
}

fn parse_startup_dock_args_from<I>(args: I) -> StartupDockArgs
where
    I: IntoIterator<Item = String>,
{
    let mut out = StartupDockArgs::default();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--box-center" {
            if let Some(val) = iter.next() {
                out.box_center = parse_vec3_csv(&val);
            }
        } else if arg == "--box-size" {
            if let Some(val) = iter.next() {
                out.box_size = parse_vec3_csv(&val);
            }
        } else if !arg.starts_with('-') && out.file.is_none() {
            out.file = Some(PathBuf::from(arg));
        }
    }
    out
}

fn parse_startup_dock_args() -> StartupDockArgs {
    parse_startup_dock_args_from(std::env::args().skip(1))
}

fn main() -> eframe::Result<()> {
    let startup = parse_startup_dock_args();
    let (settings, _load_report) = open_settings::<DockPrefs>();
    let use_system_titlebar = settings.get().ui.use_system_titlebar;
    let title = format!("DockCraft v{APP_VERSION} — Virtual Screening & SeeSAR HYDE SBDD");
    let win_cfg = WindowConfig::new(&title, "DockCraft", "DOCKCRAFT")
        .with_size([1400.0, 880.0], [1000.0, 660.0])
        .with_titlebar_pref(titlebar_pref(use_system_titlebar));
    let (viewport, _decision) = build_viewport(&win_cfg);
    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: 0,
        ..Default::default()
    };
    eframe::run_native(
        "DockCraft",
        options,
        Box::new(move |cc| Ok(Box::new(DockCraftApp::new(cc, settings, startup)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn showcase_complex_scores_hyde_and_mutates() -> Result<(), Box<dyn std::error::Error>> {
        let (rec, lig) = build_demo_showcase();
        let _pockets = detect_pockets(&rec, &PocketDetectConfig::default())?;
        let rep = score_pose_hyde(&rec, &lig)?;
        assert_eq!(rep.atom_scores.len(), lig.heavy_atom_count());
        assert!(
            !rep.interactions.is_empty(),
            "expected 3D interactions in showcase"
        );
        let pb = rep.posebusters.as_ref().ok_or("posebusters")?;
        assert!(pb.valid, "showcase PoseBusters failed: {}", pb.summary);
        assert!(rep.torsion_report.is_some());
        assert!(evaluate_admet(&lig).mw > 100.0);
        let mut_out = mutate_and_minimize_in_pocket(&rec, &lig, 2, SubstituentPreset::Tetrazole)?;
        assert!(mut_out.mutated_ligand.atoms.len() > lig.atoms.len());
        Ok(())
    }

    #[test]
    fn parses_receptor_and_gridbox_cli_flags() {
        let parsed = parse_startup_dock_args_from(
            [
                "/tmp/receptor.pdb",
                "--box-center",
                "12.5,-4.25,8.0",
                "--box-size",
                "24,20.5,18",
            ]
            .into_iter()
            .map(String::from),
        );
        assert_eq!(parsed.file, Some(PathBuf::from("/tmp/receptor.pdb")));
        assert_eq!(parsed.box_center, Some([12.5, -4.25, 8.0]));
        assert_eq!(parsed.box_size, Some([24.0, 20.5, 18.0]));
        assert_eq!(parse_vec3_csv("not,a,vec"), None);
        assert_eq!(parse_vec3_csv("1.0,2.0"), None);
    }
}
