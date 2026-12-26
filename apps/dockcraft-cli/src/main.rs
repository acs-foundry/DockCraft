#![forbid(unsafe_code)]

mod mcp;

use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use dock_engine::{
    DockingConfig, DockingConstraint, PharmacophoreKind, ScoringFunction, dock_ligand,
    score_complex,
};
use dock_pipeline::{
    BiomolBundleExtras, CampaignSpec, ChimeraXRest, CoFoldBackend, CoFoldConfig, CoFoldEntity,
    DEFAULT_MAX_FILE_BYTES, DockPoseInput, FepBackend, FepConfig, GninaRescoreConfig,
    HtmlDossierConfig, LeadOptConfig, LeadOptMode, MdPlatform, MdValidateConfig, PathSandbox,
    SafetyPanelConfig, SafetyPanelManifest, build_dockcraft_scene_bundle, campaign_report_to_csv,
    check_cofold_env, check_fep_env, check_gnina_env, check_openmm_env,
    default_bowes_tier1_catalog, default_cdk2_campaign_template, default_chemcraft_results_dir,
    default_chimerax_export_dir, default_safety_panel_dir, default_safety_panel_manifest_path,
    emit_cofold_job_bundle, export_dockcraft_artcraft_report, extract_protein_sequences_from_mol,
    grid_box_from_biomolcraft_selection, grid_box_from_chimerax_selection,
    ingest_cofold_job_bundle, is_chimerax_available, launch_chimerax_for_scene,
    load_ligand_library_bytes, run_campaign, run_cofold_prediction, run_fep_network,
    run_gnina_rescore, run_lead_optimization, run_md_validation, run_safety_panel,
    run_screening_campaign, send_or_launch_biomolcraft, write_biomol_session_zip,
    write_chimerax_session_bundle, write_interactive_html_dossier, write_results_sidecar,
};
use flate2::read::GzDecoder;
use hyde_scorer::{
    HydeReport, analyze_torsions, consensus_affinity_kcal, score_pose_hyde, validate_pose_geometry,
};
use pharm_core::{
    OffTargetPocketInput, PharmScreenConfig, PocketSelectivityConfig, SelectivityReport,
    SiteAnalysisConfig, SiteBlueprint, analyze_binding_site, analyze_pocket_selectivity,
    craft_data_dir, screen_molecules_parallel, screen_smiles_stream,
};
use pocket_detect::{GridBox, PocketDetectConfig, detect_pockets};
use prot_prep::{
    EnsembleAggregation, EnsembleReceptor, PrepConfig, prepare_protein_file, run_ensemble_docking,
};
use struct_core::{
    detect_bridging_waters, parse_mmcif, parse_mol2, parse_pdb, parse_pdbqt,
    parse_sdf_3d_with_limit, prepare_receptor, prepare_receptor_keeping_waters, write_pdb,
    write_pdbqt_receptor, write_sdf_3d,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliScoring {
    Vina,
    Vinardo,
    Hybrid,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliAggregation {
    Boltzmann,
    Best,
    Mean,
    Rrf,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMdPlatform {
    Auto,
    Cuda,
    Opencl,
    Cpu,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLeadOptMode {
    Combined,
    PocketGrowth,
    SomBlocking,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFepBackend {
    Openmm,
    Openfe,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCoFoldBackend {
    Boltz,
    Chai,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum McpTransport {
    Stdio,
    Tcp,
}

#[derive(Parser)]
#[command(
    name = "dockcraft-cli",
    version,
    about = "DockCraft headless virtual screening, receptor preparation, HYDE scoring, and hardened MCP server"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Prepare a protein receptor (strip waters, infer bonds, assign Gasteiger charges & AD4 types)
    PrepareReceptor {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = true)]
        strip_waters: bool,
    },
    /// Rigorous receptor preparation & structural audit: PDB/mmCIF/AlphaFold audit, altloc occupancy
    /// selection, PROPKA-inspired local pKa protonation (HID/HIE/HIP/ASH/GLH/LYN/CYM/CYX),
    /// 180° ASN/GLN/HIS H-bond flips, polar-H orientation, and ligand/cofactor separation
    ProtPrep {
        #[arg(long)]
        input: PathBuf,
        /// Write clean prepared receptor PDB
        #[arg(long)]
        out_pdb: Option<PathBuf>,
        /// Optional prepared receptor AutoDock PDBQT
        #[arg(long)]
        out_pdbqt: Option<PathBuf>,
        /// Optional JSON structural audit + pKa + H-bond optimization report
        #[arg(long)]
        out_report: Option<PathBuf>,
        /// Optional human-readable Markdown Structural Audit Report
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional output path (`.sdf` or `.pdb`) for extracted primary cocrystallized organic ligand
        #[arg(long)]
        extract_ligand: Option<PathBuf>,
        /// Comma-separated chain IDs to retain (e.g. `A,B`; omit to keep all chains)
        #[arg(long, value_delimiter = ',')]
        chains: Vec<char>,
        /// Target physiological pH for local pKa assignment (default 7.4)
        #[arg(long, default_value_t = 7.4)]
        ph: f64,
        /// Strip recognized biological cofactors (ATP/NAD/FAD/HEM/...) instead of keeping them
        #[arg(long)]
        no_cofactors: bool,
        /// Strip catalytic divalent metal ions (Zn/Mg/Fe/Mn/Ca) instead of keeping them
        #[arg(long)]
        no_metals: bool,
        /// Keep cocrystallized organic ligands inside the receptor (default strips & extracts them)
        #[arg(long)]
        keep_ligands: bool,
        /// Automatically retain buried structural bridging waters (>= 2 receptor H-bonds inside pocket)
        #[arg(long)]
        keep_bridging_waters: bool,
        /// Skip 180° ASN/GLN/HIS flip & polar-H torsion optimization
        #[arg(long)]
        no_flips: bool,
        /// Optional active-site center `x,y,z` for pocket-focused audit & bridging-water retention
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        center: Vec<f64>,
        /// Pocket neighborhood radius in Å (default 10.0)
        #[arg(long, default_value_t = 10.0)]
        radius: f64,
    },
    /// Multi-conformation Ensemble Docking across 2..N receptor states with Boltzmann / Best / Mean / RRF consensus
    EnsembleDock {
        /// Comma-separated or repeated receptor PDB/PDBQT files representing distinct target conformations
        #[arg(long, value_delimiter = ',', required = true)]
        receptors: Vec<PathBuf>,
        /// Single ligand file (`.sdf`/`.mol2`/`.pdb`/`.pdbqt`)
        #[arg(long)]
        ligand: Option<PathBuf>,
        /// Or screening library (`.sdf`/`.smi`/`.csv`/`.chemcraft`)
        #[arg(long)]
        library: Option<PathBuf>,
        /// Single shared center `x,y,z` OR per-receptor centers `x1,y1,z1;x2,y2,z2` (omit to auto-detect top pocket per receptor)
        #[arg(long, allow_hyphen_values = true)]
        center: Option<String>,
        #[arg(
            long,
            value_delimiter = ',',
            allow_hyphen_values = true,
            default_values_t = vec![20.0, 20.0, 20.0]
        )]
        size: Vec<f64>,
        #[arg(long, value_enum, default_value_t = CliScoring::Vina)]
        scoring: CliScoring,
        #[arg(long, value_enum, default_value_t = CliAggregation::Boltzmann)]
        aggregation: CliAggregation,
        #[arg(long, default_value_t = 6)]
        exhaustiveness: usize,
        /// Use raw docking score without HYDE consensus blending
        #[arg(long)]
        no_hyde_consensus: bool,
        #[arg(long, default_value_t = 250)]
        max_ligands: usize,
        /// Optional ranked ensemble CSV output
        #[arg(long)]
        out_csv: Option<PathBuf>,
        /// Optional best-conformation 3D poses SDF output
        #[arg(long)]
        out_sdf: Option<PathBuf>,
        /// Optional Markdown ensemble report output
        #[arg(long)]
        out_md: Option<PathBuf>,
    },
    /// Run a PyRx-style parallel virtual screening campaign
    Screen {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long)]
        library: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        center: Vec<f64>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        size: Vec<f64>,
        /// Take the box synchronously from a running BiomolCraft instance over Craft Link v1
        #[arg(long)]
        box_from_biomolcraft: bool,
        /// Take the box from what is selected right now in a running ChimeraX (fallback)
        #[arg(long)]
        box_from_chimerax: bool,
        /// Padding in angstroms around the selected atoms when --box-from-biomolcraft/chimerax is used
        #[arg(long, default_value_t = 5.0)]
        box_padding: f64,
        #[arg(long, value_enum, default_value_t = CliScoring::Vina)]
        scoring: CliScoring,
        #[arg(long, default_value_t = 6)]
        exhaustiveness: usize,
        #[arg(long, default_value_t = 1000)]
        max_ligands: usize,
        /// Optional `.pharm.json` blueprint from `analyze-site` used as soft pharmacophore guidance
        #[arg(long)]
        pharmacophore_file: Option<PathBuf>,
        /// Soft restraint weight multiplier when `--pharmacophore-file` is supplied
        #[arg(long, default_value_t = 0.45)]
        pharm_weight: f64,
        /// Also write a `*.dockcraft.json` results sidecar plus the docked poses, for ChemCraft
        /// to fold back into its SAR table. Default directory:
        /// $XDG_DATA_HOME/ChemCraft/dockcraft_results
        #[arg(long)]
        sidecar: bool,
        /// Directory for the sidecar, overriding the default
        #[arg(long)]
        sidecar_dir: Option<PathBuf>,
        /// Optional BiomolCraft ViewDockX JSON bundle (top 25 hits + HYDE + GridBox + pharmacophores)
        #[arg(long)]
        out_dock_bundle: Option<PathBuf>,
    },
    /// Profile an active site with 7-probe 3D MIFs, PCA dimensions, optimal inter-feature distance
    /// matrix, wall exclusion spheres, and water assessment (emits `.pharm.json` + Markdown blueprint)
    AnalyzeSite {
        #[arg(long)]
        receptor: PathBuf,
        /// Optional cocrystallized reference ligand(s) for hybrid Apo+Holo hotspot consensus
        #[arg(long)]
        ligand: Vec<PathBuf>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        center: Vec<f64>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        size: Vec<f64>,
        /// Automatically select the top druggable pocket when `--center`/`--size` are omitted
        #[arg(long)]
        auto_pocket: bool,
        /// Retain crystallographic waters in receptor for ConservedBridge vs Displaceable audit
        #[arg(long)]
        keep_waters: bool,
        /// MIF grid spacing in Å
        #[arg(long, default_value_t = 0.65)]
        spacing: f64,
        /// Maximum number of pharmacophore features in the blueprint
        #[arg(long, default_value_t = 10)]
        max_features: usize,
        /// Write versioned `.pharm.json` blueprint file
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Write human-readable Markdown Target Binding Blueprint
        #[arg(long)]
        out_md: Option<PathBuf>,
    },
    /// Ultra-fast streaming 3D pharmacophore + exclusion-volume funnel (`10^6 -> 10^4`) against a
    /// `.pharm.json` blueprint, emitting ranked CSV and pre-aligned 3D SDF hits for docking
    PharmScreen {
        #[arg(long)]
        blueprint: PathBuf,
        /// Chemical library (`.smi`, `.ism`, `.smi.gz`, `.sdf`, `.sdf.gz`, `.chemcraft`)
        #[arg(long)]
        library: PathBuf,
        #[arg(long)]
        out_csv: Option<PathBuf>,
        /// Optional output SDF containing 3D Kabsch-aligned hit poses inside the active site
        #[arg(long)]
        out_sdf: Option<PathBuf>,
        /// Minimum enabled blueprint features that must match simultaneously
        #[arg(long, default_value_t = 3)]
        min_match: usize,
        /// Maximum feature alignment RMSD (Å)
        #[arg(long, default_value_t = 1.65)]
        max_rmsd: f64,
        /// Maximum heavy-atom clashes against receptor exclusion spheres
        #[arg(long, default_value_t = 3)]
        max_clashes: usize,
        /// Conformers sampled per flexible ligand (`1` = fastest, `3–5` = higher recall)
        #[arg(long, default_value_t = 3)]
        conformers: usize,
        /// Keep top N hits sorted by pharmacophore score (`0` = keep all)
        #[arg(long, default_value_t = 5000)]
        top: usize,
        /// Optional hard cap on input molecules read (`0` = stream entire file)
        #[arg(long, default_value_t = 0)]
        max_ligands: usize,
    },
    /// Compare binding pocket vs 1..N off-target/paralog structures via 7-probe ΔMIF & steric-exclusivity analysis
    ComparePockets {
        #[arg(long)]
        target: PathBuf,
        /// Comma-separated off-target/paralog PDB/mmCIF/PDBQT files
        #[arg(long, value_delimiter = ',', required = true)]
        off_targets: Vec<PathBuf>,
        /// Optional cocrystallized ligand in target pocket
        #[arg(long)]
        ligand: Option<PathBuf>,
        /// Target pocket center `x,y,z` (auto-detected if omitted)
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        target_center: Vec<f64>,
        /// Optional semicolon-separated off-target pocket centers `x1,y1,z1;x2,y2,z2` (auto-detected if omitted)
        #[arg(long, allow_hyphen_values = true)]
        off_target_centers: Option<String>,
        #[arg(
            long,
            value_delimiter = ',',
            allow_hyphen_values = true,
            default_values_t = vec![22.0, 22.0, 22.0]
        )]
        size: Vec<f64>,
        /// MIF grid spacing in Å (default 0.75)
        #[arg(long, default_value_t = 0.75)]
        spacing: f64,
        /// Skip rigid pocket superposition when structures are already aligned
        #[arg(long)]
        pre_aligned: bool,
        /// Optional existing `.pharm.json` blueprint to augment with selectivity weights
        #[arg(long)]
        in_blueprint: Option<PathBuf>,
        /// Optional output path for selectivity-augmented `.pharm.json`
        #[arg(long)]
        out_blueprint: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional ChimeraX `.cxc` overlay script visualizing target, aligned off-targets, and ΔMIF hotspots
        #[arg(long)]
        out_cxc: Option<PathBuf>,
        /// Optional directory where superposed off-target PDB files are written
        #[arg(long)]
        out_aligned_dir: Option<PathBuf>,
    },
    /// Run Inverse Docking Safety Pharmacology Panel (Bowes Tier-1 15 human anti-targets) or prepare panel PDBs
    SafetyPanel {
        /// Prepare all raw PDBs found in this directory via `prot-prep` and write `panel.json`
        #[arg(long)]
        prepare_raw_dir: Option<PathBuf>,
        /// Panel manifest JSON path (defaults to CRAFT_DATA_DIR/safety_panel/panel.json)
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Lead ligand library (`.smi`, `.sdf`, `.chemcraft`) to screen across the safety panel
        #[arg(long)]
        ligands: Option<PathBuf>,
        /// Reference primary target affinity (kcal/mol) used to compute selectivity margin ΔΔG
        #[arg(long, allow_hyphen_values = true)]
        target_dg: Option<f64>,
        /// Minimum selectivity margin ΔΔG (kcal/mol) required for Clear verdict (default 1.8)
        #[arg(long, default_value_t = 1.8)]
        min_margin: f64,
        #[arg(long, default_value_t = 4)]
        exhaustiveness: usize,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional directory to export 3D SDF poses of flagged off-target hits for ChimeraX inspection
        #[arg(long)]
        out_poses_dir: Option<PathBuf>,
    },
    /// Detect druggable binding pockets blindly from a receptor structure
    DetectPockets {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long, default_value_t = 8)]
        max_pockets: usize,
    },
    /// Detect buried structural bridging waters inside a binding pocket
    DetectWaters {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        center: Vec<f64>,
        #[arg(long, default_value_t = 10.0)]
        radius: f64,
        #[arg(long, default_value_t = 2)]
        min_hbonds: usize,
    },
    /// Audit a docked pose with PoseBusters geometric checks and SeeSAR-style torsion traffic-lights
    ValidatePose {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long)]
        ligand: PathBuf,
        #[arg(long)]
        keep_waters: bool,
    },
    /// Dock a single ligand and emit multi-mode 3D poses SDF + JSON summary
    Dock {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long)]
        ligand: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        center: Vec<f64>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        size: Vec<f64>,
        #[arg(long, value_enum, default_value_t = CliScoring::Vina)]
        scoring: CliScoring,
        #[arg(long, default_value_t = 8)]
        exhaustiveness: usize,
        #[arg(long, default_value_t = 9)]
        num_modes: usize,
        #[arg(long, default_value_t = 20260401)]
        seed: u64,
        /// Retain all crystallographic waters present in the receptor file
        #[arg(long)]
        keep_waters: bool,
        /// Automatically retain buried structural bridging waters (>= 2 receptor H-bonds inside box)
        #[arg(long)]
        auto_waters: bool,
        /// Disable AutoDock4Zn catalytic metal coordination potential (use raw literature Vina/Vinardo)
        #[arg(long)]
        no_metal_coord: bool,
        /// Re-rank docked modes using SeeSAR-style Vina + directional HYDE + torsion consensus
        #[arg(long)]
        rerank_hyde: bool,
        /// Pharmacophore sphere constraint `x,y,z,radius,kind` (kind: hdonor|hacceptor|aromatic|hydrophobic|pos|neg|metal|any)
        #[arg(long, allow_hyphen_values = true)]
        pharmacophore: Vec<String>,
        /// Optional `.pharm.json` blueprint from `analyze-site` used as soft pharmacophore guidance
        #[arg(long)]
        pharmacophore_file: Option<PathBuf>,
        /// Soft restraint weight multiplier when `--pharmacophore-file` is supplied
        #[arg(long, default_value_t = 0.45)]
        pharm_weight: f64,
        /// Flexible receptor sidechain residue specs (e.g. `A:ASP189,A:TRP79`)
        #[arg(long, value_delimiter = ',')]
        flex_residues: Vec<String>,
        /// Take the GridBox synchronously from a running BiomolCraft instance over Craft Link v1
        #[arg(long)]
        box_from_biomolcraft: bool,
        /// Padding in Å when --box-from-biomolcraft is used
        #[arg(long, default_value_t = 5.0)]
        box_padding: f64,
        /// Optional `selectivity_report.json` from `compare-pockets` to include ΔMIF hotspots in `--out-dock-bundle`
        #[arg(long)]
        selectivity_json: Option<PathBuf>,
        /// Covalent attachment constraint `rec_atom_idx,lig_atom_idx,bond_len_a`
        #[arg(long)]
        covalent: Option<String>,
        #[arg(long)]
        out_sdf: Option<PathBuf>,
        /// Optional rich BiomolCraft ViewDockX JSON bundle (receptor + all poses + HYDE coronas + torsion lights + interactions + pharmacophores + ΔMIF + GridBox)
        #[arg(long)]
        out_dock_bundle: Option<PathBuf>,
        /// Optional CRC-32 verified portable `.biomol.zip` session directly openable in BiomolCraft v1.0+
        #[arg(long)]
        out_biomol_zip: Option<PathBuf>,
    },
    /// Score a docked complex with Vina + HYDE per-atom desolvation/H-bond/steric breakdown
    ScorePose {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long)]
        ligand: PathBuf,
        /// Include Vina, Vinardo, and DockCraftHybrid energy breakdowns alongside HYDE
        #[arg(long)]
        full: bool,
        /// Retain crystallographic waters present in the receptor file
        #[arg(long)]
        keep_waters: bool,
    },
    /// Write a self-contained UCSF ChimeraX scene (.cxc + receptor.pdb + ligand.sdf) into the
    /// export directory ChimeraX's sandbox can read, and optionally launch ChimeraX on it
    Chimerax {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long)]
        ligand: PathBuf,
        /// Name of the scene subdirectory; defaults to the ligand's own name
        #[arg(long)]
        name: Option<String>,
        /// Export root override. Default: $XDG_DATA_HOME/ChimeraX/dockcraft_export
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Spawn `chimerax` on the scene once it is written
        #[arg(long)]
        launch: bool,
    },
    /// Opt-in OpenMM GPU Molecular Dynamics validation (Amber14 + OpenFF Sage + TIP3P-FB + 150 mM NaCl)
    /// using the isolated venv in CRAFT_DATA_DIR/envs/openmm (tuned for 12 GB RTX 4080 GPUs)
    MdValidate {
        /// Probe the isolated OpenMM GPU environment and exit
        #[arg(long)]
        check_env: bool,
        #[arg(long)]
        receptor: Option<PathBuf>,
        #[arg(long)]
        ligand: Option<PathBuf>,
        #[arg(long, default_value = "./md_validation")]
        out_dir: PathBuf,
        /// Production MD length in nanoseconds (default 20.0 ns; use 0.05-0.5 ns for fast checks)
        #[arg(long, default_value_t = 20.0)]
        ns: f64,
        /// NVT equilibration duration in picoseconds
        #[arg(long, default_value_t = 50.0)]
        nvt_ps: f64,
        /// NPT equilibration duration in picoseconds
        #[arg(long, default_value_t = 100.0)]
        npt_ps: f64,
        #[arg(long, default_value_t = 300.0)]
        temp_k: f64,
        /// Explicit water box padding in nm (default 1.0 nm for 12 GB VRAM)
        #[arg(long, default_value_t = 1.0)]
        padding_nm: f64,
        /// Ligand partial charges (`nagl` | `mmff94` | `gasteiger` | `am1bcc`)
        #[arg(long, default_value = "nagl")]
        charges: String,
        #[arg(long, value_enum, default_value_t = CliMdPlatform::Auto)]
        platform: CliMdPlatform,
        /// Number of independent MD replicates (`1..=5`, distinct Langevin & velocity seeds)
        #[arg(long, default_value_t = 1)]
        replicates: usize,
        /// Base random seed for Langevin thermostat & initial velocity generation
        #[arg(long, default_value_t = 2026_1121)]
        seed: u64,
        /// Implicit-solvent Generalized Born model for GPU MM/GBSA (`obc2` | `gbn2`)
        #[arg(long, default_value = "obc2")]
        mmgbsa_model: String,
        /// Interior solute dielectric constant for MM/GBSA (1.0 standard, 2.0 polar pockets)
        #[arg(long, default_value_t = 1.0)]
        solute_dielectric: f64,
        /// Explicit Python interpreter inside an OpenMM venv (overrides CRAFT_DATA_DIR/envs/openmm)
        #[arg(long)]
        python: Option<PathBuf>,
        /// Stage runnable OpenMM script + config + ChimeraX .cxc without launching GPU MD
        #[arg(long)]
        dry_run: bool,
    },
    /// Closed-loop multi-parameter lead optimization: 3D in-pocket substituent growth + ΔMIF selectivity +
    /// metabolic SoM blocking + AdmetCraft v1.1 QSAR/Tox21/SEA/Metabolite Guard + ChemCraft Retro* Pareto ranking
    LeadOpt {
        #[arg(long)]
        receptor: PathBuf,
        #[arg(long)]
        ligand: PathBuf,
        /// Optional Ola 1 `selectivity_report.json` from `compare-pockets` to bias growth toward `SEL_*` hotspots
        #[arg(long)]
        selectivity_json: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliLeadOptMode::Combined)]
        mode: CliLeadOptMode,
        /// AdmetCraft Target Product Profile (`oral` | `cns` | `peripheral` | `oncology`)
        #[arg(long, default_value = "oncology")]
        tpp: String,
        #[arg(long, default_value_t = 5)]
        max_vectors: usize,
        #[arg(long, default_value_t = 30)]
        max_analogs: usize,
        /// Number of top Pareto leads audited with `chemcraft-cli retro`
        #[arg(long, default_value_t = 6)]
        top_retro: usize,
        /// Skip calling external `admetcraft-cli` / `chemcraft-cli` (pure offline DockCraft scoring only)
        #[arg(long)]
        no_external_clis: bool,
        #[arg(long, default_value = "./lead_opt")]
        out_dir: PathBuf,
    },
    /// Opt-in Alchemical Relative Binding Free Energy (RBFE / FEP) perturbation network on GPU CUDA
    /// (native OpenMM dual-softcore Beutler LJ + MBAR/TI, or external OpenFE bundle export)
    Fep {
        /// Probe the isolated OpenMM/pymbar/OpenFE environment and exit
        #[arg(long)]
        check_env: bool,
        #[arg(long)]
        receptor: Option<PathBuf>,
        /// Optional off-target/paralog receptor PDB for 3-leg Selectivity FEP (`ΔΔG_sel`)
        #[arg(long)]
        offtarget_receptor: Option<PathBuf>,
        /// Aligned 3D congeneric ligand series SDF (2..12 ligands, e.g. `lead_opt_series.sdf` or `fep_pair.sdf`)
        #[arg(long)]
        ligands_sdf: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliFepBackend::Openmm)]
        backend: CliFepBackend,
        /// Number of λ-windows per alchemical leg (5..21, default 11)
        #[arg(long, default_value_t = 11)]
        windows: usize,
        /// Production sampling length per λ-window in nanoseconds (default 0.5 ns; use 0.05 for fast checks)
        #[arg(long, default_value_t = 0.5)]
        ns_per_window: f64,
        /// Equilibration length per λ-window in picoseconds
        #[arg(long, default_value_t = 20.0)]
        equil_ps: f64,
        #[arg(long, default_value_t = 300.0)]
        temp_k: f64,
        #[arg(long, default_value_t = 0.95)]
        padding_nm: f64,
        #[arg(long, default_value = "nagl")]
        charges: String,
        #[arg(long, value_enum, default_value_t = CliMdPlatform::Auto)]
        platform: CliMdPlatform,
        #[arg(long, default_value_t = 12)]
        max_edges: usize,
        #[arg(long)]
        python: Option<PathBuf>,
        /// Plan perturbation graph and write runnable scripts/configs without launching GPU sampling
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value = "./fep_run")]
        out_dir: PathBuf,
    },
    /// Opt-in GNINA `--score_only` 3D CNN pose rescoring with calibrated 3-way consensus (Vina + HYDE + CNN)
    RescoreCnn {
        /// Probe whether an external `gnina` binary is available and exit
        #[arg(long)]
        check_env: bool,
        #[arg(long)]
        receptor: Option<PathBuf>,
        #[arg(long)]
        poses: Option<PathBuf>,
        #[arg(long)]
        out_sdf: Option<PathBuf>,
        #[arg(long)]
        out_csv: Option<PathBuf>,
        /// Force CPU execution (`--no_gpu`)
        #[arg(long)]
        cpu: bool,
        /// Explicit path to the `gnina` binary
        #[arg(long)]
        gnina_bin: Option<PathBuf>,
    },
    /// Opt-in AI Co-Folding (Boltz-2 / Boltz-1 / Chai-1) for protein + ligand / peptide / multimer
    /// complexes with automatic DockCraft PoseBusters + HYDE v2 + Torsion anti-hallucination gate
    #[command(alias = "cofold")]
    CoFold {
        /// Probe whether the opt-in Boltz or Chai co-folding engine is installed and exit
        #[arg(long)]
        check_env: bool,
        #[arg(long, value_enum, default_value_t = CliCoFoldBackend::Boltz)]
        backend: CliCoFoldBackend,
        /// Optional job name used for output manifests
        #[arg(long, default_value = "cofold_complex")]
        name: String,
        /// Receptor PDB/mmCIF whose chain sequences are extracted automatically
        #[arg(long)]
        receptor_pdb: Option<PathBuf>,
        /// Or explicit 1-letter protein amino-acid sequence (chain A)
        #[arg(long)]
        sequence: Option<String>,
        /// Optional partner protein or peptide 1-letter sequence (chain B; supports peptide/biologic complexes)
        #[arg(long)]
        partner_sequence: Option<String>,
        /// Optional RNA sequence (chain R; supports protein–RNA / Cas / Ago2 / aptamer co-folding)
        #[arg(long)]
        rna_seq: Option<String>,
        /// Optional DNA sequence (chain D; supports protein–DNA / R-loop co-folding)
        #[arg(long)]
        dna_seq: Option<String>,
        /// Optional small-molecule ligand SMILES (chain L)
        #[arg(long)]
        ligand_smiles: Option<String>,
        /// Optional ion / cofactor CCD codes (e.g. `--ion ZN --ion MG`)
        #[arg(long)]
        ion: Vec<String>,
        /// Optional reference crystal/docked ligand SDF for symmetry-aware RMSD comparison
        #[arg(long)]
        reference_ligand: Option<PathBuf>,
        /// Disable Boltz-2 binding affinity head
        #[arg(long)]
        no_affinity: bool,
        /// Allow online ColabFold MSA server (`--use_msa_server`)
        #[arg(long)]
        use_msa_server: bool,
        /// Number of diffusion samples to generate
        #[arg(long, default_value_t = 1)]
        samples: usize,
        /// Explicit path to `boltz` or `chai-lab` executable
        #[arg(long)]
        bin: Option<PathBuf>,
        /// Mandatory bounded wall-clock timeout in seconds (`10..=86400`; closes F3-23)
        #[arg(long, default_value_t = 3600)]
        timeout_s: u64,
        /// Optional ResearchFW project reference (e.g. `research/socs1`) for emitted job bundles
        #[arg(long)]
        project_ref: Option<String>,
        /// Intellectual property tier for emitted job bundles (`public` | `confidential`)
        #[arg(long, default_value = "public")]
        ip_tier: String,
        /// Emit an offline `craftbio-compute` job bundle directory for `fw compute submit`
        #[arg(long)]
        emit_job_bundle: Option<PathBuf>,
        /// Ingest a fetched `fw compute fetch` output directory, verify SHA-256 provenance, and run PoseBusters + HYDE v2 + torsions locally
        #[arg(long)]
        ingest_job_bundle: Option<PathBuf>,
        /// Emit Boltz YAML / Chai FASTA manifest without launching GPU co-folding
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value = "./cofold_run")]
        out_dir: PathBuf,
    },
    /// Export a self-contained interactive 3D HTML scientific dossier (Mol* WebGL + offline Canvas 3D fallback)
    /// uniting receptor, multi-analog ligand series, HYDE/PoseBusters, ΔMIF selectivity, MD/MM-GBSA, FEP & PK/PBPK
    ExportHtml {
        #[arg(long)]
        receptor: PathBuf,
        /// Docked pose SDF/MOL2/PDB or multi-analog congeneric series SDF (e.g. `lead_opt_series.sdf`)
        #[arg(long)]
        ligand: PathBuf,
        #[arg(long, default_value = "DockCraft Interactive 3D Dossier")]
        title: String,
        /// Optional Ola 1 `selectivity_report.json`
        #[arg(long)]
        selectivity_json: Option<PathBuf>,
        /// Optional Ola 2 `md_metrics.json`
        #[arg(long)]
        md_metrics: Option<PathBuf>,
        /// Optional Ola 2 `fep_metrics.json`
        #[arg(long)]
        fep_metrics: Option<PathBuf>,
        /// Optional Ola 3 AdmetCraft `pk_dose.json`
        #[arg(long)]
        pk_json: Option<PathBuf>,
        /// Optional Ola 3 AdmetCraft `pk_profile.svg`
        #[arg(long)]
        pk_svg: Option<PathBuf>,
        /// Skip embedding locally cached offline Mol* bundle (use CDN + Canvas3D fallback)
        #[arg(long)]
        no_offline_molstar: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run a fully reproducible 7-stage SBDD -> ADMET -> MD -> Retrosynthesis campaign with SHA-256 provenance
    Campaign {
        /// Path to a declarative JSON `CampaignSpec` file
        #[arg(long)]
        spec: Option<PathBuf>,
        /// Write a ready-to-edit CDK2 template `CampaignSpec` JSON file and exit
        #[arg(long)]
        init_template: Option<PathBuf>,
    },
    /// Push a docked complex PDB, trajectory DCD, or rich ViewDockX bundle (poses SDF + HYDE + pharmacophores + ΔMIF) to BiomolCraft over Craft Link v1.
    LinkBiomol {
        #[arg(long)]
        pdb: PathBuf,
        #[arg(long)]
        dcd: Option<PathBuf>,
        #[arg(long)]
        poses_sdf: Option<PathBuf>,
        #[arg(long)]
        blueprint: Option<PathBuf>,
        #[arg(long)]
        selectivity_json: Option<PathBuf>,
        #[arg(long)]
        out_bundle: Option<PathBuf>,
        /// Optional CRC-32 verified portable `.biomol.zip` session for BiomolCraft v1.0+
        #[arg(long)]
        out_biomol_zip: Option<PathBuf>,
        /// Optional ArtCraft Suite report directory (renders 3D ViewDockX PNG + WordCraft .docx + DeckCraft .pptx + GridCraft .xlsx)
        #[arg(long)]
        out_artcraft_dir: Option<PathBuf>,
        #[arg(long)]
        launch: bool,
        #[arg(long)]
        module: Option<String>,
    },
    /// Build a phenotype-anchored docking selectivity & anti-target panel brief from CraftBio KB Layer 1/2 overlays
    KbBrief {
        /// Target HGNC/UniProt symbol (e.g. `STAT3`, `JAK2`, `SLC22A6`)
        #[arg(long)]
        target: String,
        /// Optional `BiologicalContext v2` JSON file (falls back to active suite session if omitted)
        #[arg(long)]
        context_json: Option<PathBuf>,
        /// Optional `.kbpack.zip` overlay path(s); defaults to `$CRAFT_DATA_DIR/knowledge/overlays/`
        #[arg(long)]
        kb_overlay: Vec<PathBuf>,
    },
    /// Start the hardened JSON-RPC 2.0 MCP server
    Mcp {
        #[arg(long)]
        read_root: Option<PathBuf>,
        #[arg(long)]
        write_root: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = McpTransport::Stdio)]
        transport: McpTransport,
        #[arg(long, default_value = "127.0.0.1:7879")]
        bind: String,
        #[arg(long)]
        auth_token: Option<String>,
    },
}

fn heavy_centroid(m: &struct_core::Molecule3D) -> [f64; 3] {
    let mut sum = [0.0; 3];
    let mut cnt = 0usize;
    for a in &m.atoms {
        if a.is_heavy() {
            sum[0] += a.coords[0];
            sum[1] += a.coords[1];
            sum[2] += a.coords[2];
            cnt += 1;
        }
    }
    if cnt == 0 {
        [0.0, 0.0, 0.0]
    } else {
        let k = cnt as f64;
        [sum[0] / k, sum[1] / k, sum[2] / k]
    }
}

fn read_receptor_file(
    path: &std::path::Path,
    strip_waters: bool,
) -> Result<struct_core::Molecule3D, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(path)?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("pdb")
        .to_ascii_lowercase();
    let mut rec = match ext.as_str() {
        "cif" | "mmcif" => parse_mmcif(&raw, strip_waters)?,
        "pdbqt" => parse_pdbqt(&raw)?,
        "mol2" => parse_mol2(&raw)?,
        _ => parse_pdb(&raw, strip_waters)?,
    };
    prepare_receptor(&mut rec, strip_waters);
    Ok(rec)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::PrepareReceptor {
            input,
            output,
            strip_waters,
        } => {
            let rec = read_receptor_file(&input, strip_waters)?;
            std::fs::write(&output, write_pdbqt_receptor(&rec))?;
            println!(
                "Prepared receptor '{}': {} atoms ({} heavy) -> {}",
                rec.name,
                rec.atoms.len(),
                rec.heavy_atom_count(),
                output.display()
            );
        }
        Commands::ProtPrep {
            input,
            out_pdb,
            out_pdbqt,
            out_report,
            out_md,
            extract_ligand,
            chains,
            ph,
            no_cofactors,
            no_metals,
            keep_ligands,
            keep_bridging_waters,
            no_flips,
            center,
            radius,
        } => {
            let pocket_center = if center.len() == 3 {
                Some([center[0], center[1], center[2]])
            } else {
                None
            };
            let cfg = PrepConfig {
                ph,
                chains,
                keep_cofactors: !no_cofactors,
                keep_metals: !no_metals,
                strip_ligands: !keep_ligands,
                keep_bridging_waters,
                optimize_hbonds: !no_flips,
                pocket_center,
                pocket_radius: radius,
                ..Default::default()
            };
            let prep = prepare_protein_file(&input, &cfg)?;
            if let Some(p) = &out_pdb {
                std::fs::write(p, write_pdb(&prep.receptor))?;
            }
            if let Some(p) = &out_pdbqt {
                std::fs::write(p, write_pdbqt_receptor(&prep.receptor))?;
            }
            if let Some(p) = &out_report {
                let summary_json = serde_json::json!({
                    "audit": prep.audit,
                    "protonation": prep.protonation,
                    "hbond_opt": prep.hbond_opt,
                    "bridging_waters": prep.bridging_waters,
                    "extracted_ligand_count": prep.extracted_ligands.len(),
                    "final_atom_count": prep.receptor.atoms.len(),
                    "elapsed_ms": prep.elapsed_ms,
                });
                std::fs::write(p, serde_json::to_string_pretty(&summary_json)?)?;
            }
            let md = prep.render_markdown();
            if let Some(p) = &out_md {
                std::fs::write(p, &md)?;
            }
            if let Some(p) = &extract_ligand
                && let Some(primary_lig) = prep
                    .extracted_ligands
                    .iter()
                    .max_by_key(|l| l.heavy_atom_count())
            {
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sdf")
                    .to_ascii_lowercase();
                if ext == "pdb" {
                    std::fs::write(p, write_pdb(primary_lig))?;
                } else {
                    std::fs::write(p, write_sdf_3d(&[primary_lig]))?;
                }
            }
            println!("{md}");
        }
        Commands::EnsembleDock {
            receptors,
            ligand,
            library,
            center,
            size,
            scoring,
            aggregation,
            exhaustiveness,
            no_hyde_consensus,
            max_ligands,
            out_csv,
            out_sdf,
            out_md,
        } => {
            if size.len() != 3 {
                return Err("--size must provide 3 comma-separated floats".into());
            }
            let sz = [size[0], size[1], size[2]];
            let parsed_centers: Vec<[f64; 3]> = if let Some(c_str) = &center {
                let mut out = Vec::new();
                for group in c_str.split(';') {
                    let vals: Vec<f64> = group
                        .split(',')
                        .map(|s| s.trim().parse::<f64>())
                        .collect::<Result<_, _>>()?;
                    if vals.len() != 3 {
                        return Err(
                            format!("invalid --center entry '{group}' (expected x,y,z)").into()
                        );
                    }
                    out.push([vals[0], vals[1], vals[2]]);
                }
                out
            } else {
                Vec::new()
            };
            let mut ens_recs = Vec::with_capacity(receptors.len());
            for (ri, rp) in receptors.iter().enumerate() {
                let rec = read_receptor_file(rp, true)?;
                let label = rp
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("receptor")
                    .to_string();
                let ctr =
                    if let Some(&c) = parsed_centers.get(ri).or_else(|| parsed_centers.first()) {
                        c
                    } else {
                        let pockets = detect_pockets(&rec, &PocketDetectConfig::default())?;
                        pockets
                            .first()
                            .map(|p| p.center)
                            .ok_or_else(|| format!("no pockets detected in '{}'", rp.display()))?
                    };
                let gbox = GridBox::from_center_size(ctr, sz, 0.375)?;
                ens_recs.push(EnsembleReceptor {
                    label,
                    receptor: rec,
                    grid_box: gbox,
                });
            }
            let lig_records = if let Some(lib_path) = &library {
                let bytes = std::fs::read(lib_path)?;
                let ext = lib_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sdf");
                load_ligand_library_bytes(ext, &bytes, max_ligands)?
            } else if let Some(lig_path) = &ligand {
                let raw = std::fs::read_to_string(lig_path)?;
                let ext = lig_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sdf")
                    .to_ascii_lowercase();
                let mut mol = match ext.as_str() {
                    "pdbqt" => parse_pdbqt(&raw)?,
                    "mol2" => parse_mol2(&raw)?,
                    "pdb" => parse_pdb(&raw, true)?,
                    _ => {
                        let mut v = parse_sdf_3d_with_limit(&raw, 1);
                        v.pop().ok_or("empty ligand SDF")??
                    }
                };
                struct_core::perceive_all(&mut mol);
                let nm = if mol.name.trim().is_empty() {
                    lig_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("ligand")
                        .to_string()
                } else {
                    mol.name.clone()
                };
                vec![dock_pipeline::LigandInputRecord {
                    name: nm,
                    molecule: mol,
                    is_active: None,
                }]
            } else {
                return Err("provide either --ligand or --library for ensemble-dock".into());
            };
            let sf = match scoring {
                CliScoring::Vina => ScoringFunction::Vina,
                CliScoring::Vinardo => ScoringFunction::Vinardo,
                CliScoring::Hybrid => ScoringFunction::DockCraftHybrid,
            };
            let agg = match aggregation {
                CliAggregation::Boltzmann => EnsembleAggregation::Boltzmann,
                CliAggregation::Best => EnsembleAggregation::BestConformation,
                CliAggregation::Mean => EnsembleAggregation::Mean,
                CliAggregation::Rrf => EnsembleAggregation::ReciprocalRank,
            };
            let cfg = DockingConfig {
                scoring: sf,
                exhaustiveness,
                ..Default::default()
            };
            let rep = run_ensemble_docking(&ens_recs, &lig_records, &cfg, agg, !no_hyde_consensus)?;
            if let Some(p) = &out_csv {
                std::fs::write(p, rep.to_csv())?;
            }
            if let Some(p) = &out_sdf {
                let refs: Vec<&struct_core::Molecule3D> = rep
                    .candidates
                    .iter()
                    .map(|c| &c.best_pose.molecule)
                    .collect();
                std::fs::write(p, write_sdf_3d(&refs))?;
            }
            let md = rep.to_markdown();
            if let Some(p) = &out_md {
                std::fs::write(p, &md)?;
            }
            println!("{md}");
        }
        Commands::Screen {
            receptor,
            library,
            out,
            center,
            size,
            box_from_biomolcraft,
            box_from_chimerax,
            box_padding,
            scoring,
            exhaustiveness,
            max_ligands,
            pharmacophore_file,
            pharm_weight,
            sidecar,
            sidecar_dir,
            out_dock_bundle,
        } => {
            let rec = read_receptor_file(&receptor, true)?;
            let blueprint_opt = if let Some(pf) = &pharmacophore_file {
                let raw_bp = std::fs::read_to_string(pf)?;
                Some(SiteBlueprint::from_json_str(&raw_bp)?)
            } else {
                None
            };
            let gbox = if box_from_biomolcraft {
                let selection = grid_box_from_biomolcraft_selection(box_padding)?;
                eprintln!(
                    "Box from BiomolCraft '{}' (Craft Link v1): {} residues, {} atoms, centre [{:.2}, {:.2}, {:.2}], size [{:.1}, {:.1}, {:.1}]",
                    selection.source_model,
                    selection.selected_residues.len(),
                    selection.heavy_atoms,
                    selection.grid_box.center[0],
                    selection.grid_box.center[1],
                    selection.grid_box.center[2],
                    selection.grid_box.size[0],
                    selection.grid_box.size[1],
                    selection.grid_box.size[2],
                );
                selection.grid_box
            } else if box_from_chimerax {
                let root = default_chimerax_export_dir();
                std::fs::create_dir_all(&root)?;
                let client = ChimeraXRest::with_default_port(root.clone());
                let selection = grid_box_from_chimerax_selection(&client, &root, box_padding)?;
                eprintln!(
                    "Box from the ChimeraX selection: {} residues ({}), {} heavy atoms, centre [{:.2}, {:.2}, {:.2}], size [{:.1}, {:.1}, {:.1}]",
                    selection.residues.len(),
                    selection.residues.join(", "),
                    selection.heavy_atoms,
                    selection.grid_box.center[0],
                    selection.grid_box.center[1],
                    selection.grid_box.center[2],
                    selection.grid_box.size[0],
                    selection.grid_box.size[1],
                    selection.grid_box.size[2],
                );
                selection.grid_box
            } else if center.len() == 3 && size.len() == 3 {
                GridBox::from_center_size(
                    [center[0], center[1], center[2]],
                    [size[0], size[1], size[2]],
                    0.375,
                )?
            } else if let Some(bp) = &blueprint_opt {
                bp.grid_box.clone()
            } else {
                return Err(
                    "--center and --size must be comma-separated 3-vectors x,y,z, or pass --box-from-chimerax / --pharmacophore-file"
                        .into(),
                );
            };
            let bytes = std::fs::read(&library)?;
            let ext = library
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("smi");
            let lib = load_ligand_library_bytes(ext, &bytes, max_ligands)?;
            let constraints = blueprint_opt
                .as_ref()
                .map_or_else(Vec::new, |bp| bp.to_docking_constraints(3, pharm_weight));
            let cfg = DockingConfig {
                scoring: match scoring {
                    CliScoring::Vina => ScoringFunction::Vina,
                    CliScoring::Vinardo => ScoringFunction::Vinardo,
                    CliScoring::Hybrid => ScoringFunction::DockCraftHybrid,
                },
                exhaustiveness,
                constraints,
                ..Default::default()
            };
            let report = run_screening_campaign(&rec, &gbox, &lib, &cfg)?;
            std::fs::write(&out, campaign_report_to_csv(&report))?;

            if sidecar {
                let dir = sidecar_dir.unwrap_or_else(default_chemcraft_results_dir);
                std::fs::create_dir_all(&dir)?;
                let stem = library
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("screening");
                let receptor_name = receptor
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("receptor");
                let scoring_name = match scoring {
                    CliScoring::Vina => "vina",
                    CliScoring::Vinardo => "vinardo",
                    CliScoring::Hybrid => "dockcraft-hybrid",
                };
                let path = write_results_sidecar(
                    &report,
                    receptor_name,
                    &gbox,
                    scoring_name,
                    exhaustiveness,
                    &dir,
                    stem,
                )?;
                eprintln!("Results sidecar for ChemCraft: {}", path.display());
            }
            if let Some(bundle_path) = &out_dock_bundle {
                let top_n = report.results.len().min(25);
                let hydes: Vec<Option<HydeReport>> = report.results[..top_n]
                    .iter()
                    .map(|c| score_pose_hyde(&rec, &c.best_pose.molecule).ok())
                    .collect();
                let pose_inputs: Vec<DockPoseInput<'_>> = report.results[..top_n]
                    .iter()
                    .zip(hydes.iter())
                    .map(|(c, h)| DockPoseInput {
                        pose_id: c.rank,
                        name: c.name.clone(),
                        canonical_smiles: c
                            .source_properties
                            .get("ChemCraft_canonical_smiles")
                            .cloned(),
                        molecule: &c.best_pose.molecule,
                        vina_kcal: c.best_affinity_kcal,
                        hyde: h.as_ref(),
                        cnn_score: None,
                        mpo_score: Some(c.mpo_score),
                    })
                    .collect();
                let bundle = build_dockcraft_scene_bundle(
                    &format!("{} Virtual Screen (Top {top_n})", rec.name),
                    &rec,
                    Some(receptor.display().to_string()),
                    &pose_inputs,
                    &BiomolBundleExtras {
                        grid_box: Some(&gbox),
                        site_blueprint: blueprint_opt.as_ref(),
                        ..Default::default()
                    },
                );
                if let Some(par) = bundle_path.parent()
                    && !par.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(par)?;
                }
                std::fs::write(bundle_path, serde_json::to_string_pretty(&bundle)?)?;
                eprintln!(
                    "ViewDockX bundle for BiomolCraft: {}",
                    bundle_path.display()
                );
            }
            println!(
                "Screened {} compounds in {} ms -> {}",
                report.results.len(),
                report.elapsed_ms,
                out.display()
            );
        }
        Commands::AnalyzeSite {
            receptor,
            ligand,
            center,
            size,
            auto_pocket,
            keep_waters,
            spacing,
            max_features,
            out_json,
            out_md,
        } => {
            let mut rec = read_receptor_file(&receptor, !keep_waters)?;
            if let Some(stem) = receptor.file_stem().and_then(|s| s.to_str()) {
                rec.name = stem.to_string();
            }
            let mut holo_owned = Vec::new();
            for lp in &ligand {
                let raw = std::fs::read_to_string(lp)?;
                let ext = lp
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sdf")
                    .to_ascii_lowercase();
                let mut mol = match ext.as_str() {
                    "mol2" => parse_mol2(&raw)?,
                    "pdbqt" => parse_pdbqt(&raw)?,
                    "pdb" => parse_pdb(&raw, true)?,
                    _ => parse_sdf_3d_with_limit(&raw, 1)
                        .pop()
                        .ok_or("empty holo ligand SDF")??,
                };
                struct_core::perceive_all(&mut mol);
                holo_owned.push(mol);
            }
            let holo_refs: Vec<&struct_core::Molecule3D> = holo_owned.iter().collect();

            let gbox = if center.len() == 3 && size.len() == 3 {
                GridBox::from_center_size(
                    [center[0], center[1], center[2]],
                    [size[0], size[1], size[2]],
                    0.375,
                )?
            } else if let Some(first_holo) = holo_owned.first()
                && !auto_pocket
            {
                GridBox::from_ligand(first_holo, 5.5)?
            } else {
                let pockets = detect_pockets(&rec, &PocketDetectConfig::default())?;
                let top = pockets
                    .first()
                    .ok_or("no druggable pocket detected; pass --center and --size")?;
                top.grid_box.clone()
            };

            let cfg = SiteAnalysisConfig {
                spacing_a: spacing,
                max_features,
                ..Default::default()
            };
            let blueprint = analyze_binding_site(&rec, &gbox, &holo_refs, &cfg)?;
            let js = blueprint.to_json_pretty()?;
            if let Some(jp) = &out_json {
                std::fs::write(jp, &js)?;
            }
            if let Some(mp) = &out_md {
                std::fs::write(mp, blueprint.render_markdown())?;
            }
            if out_json.is_some() || out_md.is_some() {
                eprintln!(
                    "Site blueprint '{}': {:.0} A3, LxWxD = {:.1}x{:.1}x{:.1} A, {} features, {} distance pairs, {} excl spheres ({} ms) [CRAFT_DATA_DIR={}]",
                    blueprint.target_name,
                    blueprint.geometry.accessible_volume_a3,
                    blueprint.geometry.principal_dims_a[0],
                    blueprint.geometry.principal_dims_a[1],
                    blueprint.geometry.principal_dims_a[2],
                    blueprint.features.len(),
                    blueprint.distance_matrix.len(),
                    blueprint.exclusion_spheres.len(),
                    blueprint.elapsed_ms,
                    craft_data_dir().display()
                );
            }
            println!("{js}");
        }
        Commands::PharmScreen {
            blueprint,
            library,
            out_csv,
            out_sdf,
            min_match,
            max_rmsd,
            max_clashes,
            conformers,
            top,
            max_ligands,
        } => {
            let bp_raw = std::fs::read_to_string(&blueprint)?;
            let bp = SiteBlueprint::from_json_str(&bp_raw)?;
            let cfg = PharmScreenConfig {
                min_matched_features: min_match,
                max_rmsd_a: max_rmsd,
                max_exclusion_clashes: max_clashes,
                max_conformers: conformers.max(1),
                max_hits: top,
                ..Default::default()
            };

            let fname_lower = library
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let is_smi_stream = fname_lower.ends_with(".smi")
                || fname_lower.ends_with(".ism")
                || fname_lower.ends_with(".smi.gz")
                || fname_lower.ends_with(".ism.gz");

            let report = if is_smi_stream {
                let file = std::fs::File::open(&library)?;
                let reader: Box<dyn BufRead> = if fname_lower.ends_with(".gz") {
                    Box::new(BufReader::new(GzDecoder::new(file)))
                } else {
                    Box::new(BufReader::new(file))
                };
                let mut idx = 0usize;
                let iter = reader
                    .lines()
                    .map_while(Result::ok)
                    .filter_map(move |line| {
                        let trimmed = line.trim();
                        if trimmed.is_empty() || trimmed.starts_with('#') {
                            return None;
                        }
                        let mut parts = trimmed.split_whitespace();
                        let smi = parts.next()?.to_string();
                        if smi.eq_ignore_ascii_case("smiles") {
                            return None;
                        }
                        idx += 1;
                        if max_ligands > 0 && idx > max_ligands {
                            return None;
                        }
                        let name = parts
                            .next()
                            .map_or_else(|| format!("mol_{idx}"), ToString::to_string);
                        Some((smi, name))
                    });
                screen_smiles_stream(iter, &bp, &cfg, 2048)
            } else {
                let raw_bytes = if fname_lower.ends_with(".gz") {
                    let file = std::fs::File::open(&library)?;
                    let mut dec = GzDecoder::new(file);
                    let mut buf = Vec::new();
                    std::io::Read::read_to_end(&mut dec, &mut buf)?;
                    buf
                } else {
                    std::fs::read(&library)?
                };
                let ext = if fname_lower.ends_with(".sdf.gz") || fname_lower.ends_with(".sdf") {
                    "sdf"
                } else {
                    library
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("sdf")
                };
                let lim = if max_ligands == 0 {
                    100_000
                } else {
                    max_ligands
                };
                let recs = load_ligand_library_bytes(ext, &raw_bytes, lim)?;
                let mols: Vec<struct_core::Molecule3D> =
                    recs.into_iter().map(|r| r.molecule).collect();
                screen_molecules_parallel(&mols, &bp, &cfg)
            };

            if let Some(csv_path) = &out_csv {
                let mut csv_out = String::from(
                    "rank,name,smiles,matched_count,total_features,matched_ids,pharm_rmsd_a,exclusion_clashes,pharm_score\n",
                );
                for (i, h) in report.hits.iter().enumerate() {
                    csv_out.push_str(&format!(
                        "{},{},{},{},{},{},{:.3},{},{:.3}\n",
                        i + 1,
                        h.name.replace(',', "_"),
                        h.smiles.as_deref().unwrap_or("").replace(',', "_"),
                        h.matched_count,
                        h.total_active_features,
                        h.matched_feature_ids.join(";"),
                        h.pharm_rmsd_a,
                        h.exclusion_clashes,
                        h.pharm_score
                    ));
                }
                std::fs::write(csv_path, csv_out)?;
            }
            if let Some(sdf_path) = &out_sdf {
                let refs: Vec<&struct_core::Molecule3D> =
                    report.hits.iter().map(|h| &h.aligned_molecule).collect();
                std::fs::write(sdf_path, write_sdf_3d(&refs))?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "target_name": report.target_name,
                    "total_evaluated": report.total_evaluated,
                    "passed_count": report.passed_count,
                    "returned_hits": report.hits.len(),
                    "elapsed_ms": report.elapsed_ms,
                    "ms_per_ligand": (report.elapsed_ms as f64) / (report.total_evaluated.max(1) as f64),
                }))?
            );
        }
        Commands::ComparePockets {
            target,
            off_targets,
            ligand,
            target_center,
            off_target_centers,
            size,
            spacing,
            pre_aligned,
            in_blueprint,
            out_blueprint,
            out_json,
            out_md,
            out_cxc,
            out_aligned_dir,
        } => {
            let tgt_rec = read_receptor_file(&target, true)?;
            let tgt_name = target
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Target")
                .to_string();
            let holo_lig = if let Some(lp) = &ligand {
                let raw = std::fs::read_to_string(lp)?;
                let ext = lp
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let mut m = if ext == "pdb" {
                    parse_pdb(&raw, true)?
                } else if ext == "mol2" {
                    parse_mol2(&raw)?
                } else {
                    let mut list = parse_sdf_3d_with_limit(&raw, 1);
                    list.pop().ok_or("empty holo ligand file")??
                };
                struct_core::perceive_all(&mut m);
                Some(m)
            } else {
                None
            };
            let t_center = if target_center.len() == 3 {
                [target_center[0], target_center[1], target_center[2]]
            } else if let Some(hl) = &holo_lig {
                heavy_centroid(hl)
            } else {
                let pk = detect_pockets(&tgt_rec, &PocketDetectConfig::default())?;
                pk.first()
                    .ok_or("no pocket detected in target; pass --target-center")?
                    .center
            };
            let box_size = if size.len() == 3 {
                [size[0], size[1], size[2]]
            } else {
                [22.0, 22.0, 22.0]
            };
            let gbox = GridBox::from_center_size(t_center, box_size, 0.375)?;

            let explicit_ot_centers: Vec<[f64; 3]> = if let Some(raw_c) = &off_target_centers {
                raw_c
                    .split(';')
                    .filter(|s| !s.trim().is_empty())
                    .map(|part| -> Result<[f64; 3], Box<dyn std::error::Error>> {
                        let vals: Vec<f64> = part
                            .split(',')
                            .map(|x| x.trim().parse::<f64>())
                            .collect::<Result<_, _>>()?;
                        if vals.len() != 3 {
                            return Err(
                                "each center in --off-target-centers must have 3 floats".into()
                            );
                        }
                        Ok([vals[0], vals[1], vals[2]])
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            };

            let mut loaded_ots: Vec<(String, struct_core::Molecule3D, [f64; 3])> =
                Vec::with_capacity(off_targets.len());
            for (idx, otp) in off_targets.iter().enumerate() {
                let orec = read_receptor_file(otp, true)?;
                let oname = otp
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("OffTarget")
                    .to_string();
                let oc = if let Some(&c) = explicit_ot_centers.get(idx) {
                    c
                } else if pre_aligned {
                    t_center
                } else {
                    let pk = detect_pockets(&orec, &PocketDetectConfig::default())?;
                    pk.first().map_or(t_center, |p| p.center)
                };
                loaded_ots.push((oname, orec, oc));
            }
            let ot_inputs: Vec<OffTargetPocketInput<'_>> = loaded_ots
                .iter()
                .map(|(n, r, c)| OffTargetPocketInput {
                    name: n.clone(),
                    receptor: r,
                    pocket_center: *c,
                })
                .collect();
            let holo_refs: Vec<&struct_core::Molecule3D> = holo_lig.iter().collect();
            let cfg = PocketSelectivityConfig {
                spacing_a: spacing,
                pre_aligned,
                ..Default::default()
            };
            let out = analyze_pocket_selectivity(
                &tgt_name, &tgt_rec, &gbox, &holo_refs, &ot_inputs, &cfg,
            )?;

            let mut aligned_refs: Vec<(String, String)> = Vec::new();
            let aligned_dir = out_aligned_dir
                .or_else(|| out_cxc.as_ref().and_then(|p| p.parent().map(PathBuf::from)));
            if let Some(adir) = &aligned_dir {
                std::fs::create_dir_all(adir)?;
                for (oname, amol) in &out.aligned_offtargets {
                    let p = adir.join(format!("{oname}_aligned.pdb"));
                    std::fs::write(&p, write_pdb(amol))?;
                    aligned_refs.push((oname.clone(), p.display().to_string()));
                }
            }
            if let Some(jp) = &out_json {
                if let Some(par) = jp.parent() {
                    std::fs::create_dir_all(par)?;
                }
                std::fs::write(jp, serde_json::to_string_pretty(&out.report)?)?;
            }
            let md = out.report.render_markdown();
            if let Some(mp) = &out_md {
                if let Some(par) = mp.parent() {
                    std::fs::create_dir_all(par)?;
                }
                std::fs::write(mp, &md)?;
            }
            if let Some(cp) = &out_cxc {
                if let Some(par) = cp.parent() {
                    std::fs::create_dir_all(par)?;
                }
                let refs_str: Vec<(&str, &str)> = aligned_refs
                    .iter()
                    .map(|(a, b)| (a.as_str(), b.as_str()))
                    .collect();
                let cxc = out
                    .report
                    .chimerax_overlay_script(&target.display().to_string(), &refs_str);
                std::fs::write(cp, cxc)?;
            }
            if let (Some(in_bp), Some(out_bp)) = (&in_blueprint, &out_blueprint) {
                let raw_bp = std::fs::read_to_string(in_bp)?;
                let base_bp = SiteBlueprint::from_json_str(&raw_bp)?;
                let sel_bp = out.report.augment_blueprint(&base_bp);
                if let Some(par) = out_bp.parent() {
                    std::fs::create_dir_all(par)?;
                }
                std::fs::write(out_bp, sel_bp.to_json_pretty()?)?;
            }
            println!("{md}");
        }
        Commands::SafetyPanel {
            prepare_raw_dir,
            manifest,
            ligands,
            target_dg,
            min_margin,
            exhaustiveness,
            out_json,
            out_md,
            out_poses_dir,
        } => {
            let manifest_path = manifest.unwrap_or_else(default_safety_panel_manifest_path);
            let panel_dir = manifest_path
                .parent()
                .map_or_else(default_safety_panel_dir, PathBuf::from);

            if let Some(raw_dir) = prepare_raw_dir {
                let mut catalog = default_bowes_tier1_catalog(&panel_dir);
                std::fs::create_dir_all(panel_dir.join("prepared"))?;
                let mut prepared_ok = 0usize;
                for entry in &mut catalog.targets {
                    let raw_pdb = raw_dir.join(format!("{}.pdb", entry.pdb_id));
                    if !raw_pdb.is_file() {
                        entry.enabled = false;
                        continue;
                    }
                    let cfg = PrepConfig {
                        chains: entry.chains.clone(),
                        ph: 7.4,
                        keep_cofactors: true,
                        keep_metals: true,
                        strip_ligands: true,
                        optimize_hbonds: true,
                        ..Default::default()
                    };
                    match prepare_protein_file(&raw_pdb, &cfg) {
                        Ok(prep) => {
                            std::fs::write(&entry.prepared_pdb, write_pdb(&prep.receptor))?;
                            // Determine pocket center:
                            // 1) Primary extracted organic ligand (>= 8 heavy atoms)
                            // 2) Anchor residue CA centroid (for apo/cryo-EM pores like hERG 5VA1 TYR652/PHE656)
                            // 3) Auto-detected top pocket fallback
                            let lig_center = prep
                                .extracted_ligands
                                .iter()
                                .filter(|l| l.heavy_atom_count() >= 8)
                                .max_by_key(|l| l.heavy_atom_count())
                                .map(heavy_centroid);
                            let anchor_center = if !entry.anchor_res_seqs.is_empty() {
                                let pts: Vec<[f64; 3]> = prep
                                    .receptor
                                    .atoms
                                    .iter()
                                    .filter(|a| {
                                        !a.is_hetatm
                                            && a.name.trim().eq_ignore_ascii_case("CA")
                                            && entry.anchor_res_seqs.contains(&a.res_seq)
                                    })
                                    .map(|a| a.coords)
                                    .collect();
                                if pts.is_empty() {
                                    None
                                } else {
                                    let k = pts.len() as f64;
                                    let mut s = [0.0; 3];
                                    for p in &pts {
                                        s[0] += p[0] / k;
                                        s[1] += p[1] / k;
                                        s[2] += p[2] / k;
                                    }
                                    Some(s)
                                }
                            } else {
                                None
                            };
                            entry.box_center = if entry.id == "hERG" {
                                anchor_center.or(lig_center).unwrap_or([0.0, 0.0, 0.0])
                            } else {
                                lig_center.or(anchor_center).unwrap_or_else(|| {
                                    detect_pockets(&prep.receptor, &PocketDetectConfig::default())
                                        .ok()
                                        .and_then(|pk| pk.first().map(|p| p.center))
                                        .unwrap_or([0.0, 0.0, 0.0])
                                })
                            };
                            entry.enabled = true;
                            prepared_ok += 1;
                            eprintln!(
                                "[SafetyPanel] Prepared {:6} ({}) -> center ({:.1}, {:.1}, {:.1}) [Grade {}]",
                                entry.id,
                                entry.pdb_id,
                                entry.box_center[0],
                                entry.box_center[1],
                                entry.box_center[2],
                                prep.audit.quality_grade
                            );
                        }
                        Err(err) => {
                            eprintln!(
                                "[SafetyPanel] Skipped {} ({}): {err}",
                                entry.id, entry.pdb_id
                            );
                            entry.enabled = false;
                        }
                    }
                }
                catalog.save_to_path(&manifest_path)?;
                println!(
                    "Prepared {prepared_ok}/{} Bowes Tier-1 anti-targets -> {}",
                    catalog.targets.len(),
                    manifest_path.display()
                );
                if ligands.is_none() {
                    return Ok(());
                }
            }

            let lig_path =
                ligands.ok_or("provide --ligands <SMI/SDF> (or --prepare-raw-dir <DIR>)")?;
            let panel_manifest = SafetyPanelManifest::load_from_path(&manifest_path)?;
            let bytes = std::fs::read(&lig_path)?;
            let ext = lig_path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("smi");
            let lig_records = load_ligand_library_bytes(ext, &bytes, 100)?;
            let sp_cfg = SafetyPanelConfig {
                exhaustiveness,
                target_affinity_kcal: target_dg,
                min_margin_kcal: min_margin,
                out_poses_dir,
                ..Default::default()
            };
            let report = run_safety_panel(&lig_records, &panel_manifest, &sp_cfg)?;
            if let Some(jp) = &out_json {
                if let Some(par) = jp.parent() {
                    std::fs::create_dir_all(par)?;
                }
                std::fs::write(jp, serde_json::to_string_pretty(&report)?)?;
            }
            let md = report.render_markdown();
            if let Some(mp) = &out_md {
                if let Some(par) = mp.parent() {
                    std::fs::create_dir_all(par)?;
                }
                std::fs::write(mp, &md)?;
            }
            println!("{md}");
        }
        Commands::DetectPockets {
            receptor,
            max_pockets,
        } => {
            let rec = read_receptor_file(&receptor, true)?;
            let cfg = PocketDetectConfig::default();
            let mut pockets = detect_pockets(&rec, &cfg)?;
            pockets.truncate(max_pockets);
            println!("{}", serde_json::to_string_pretty(&pockets)?);
        }
        Commands::DetectWaters {
            receptor,
            center,
            radius,
            min_hbonds,
        } => {
            if center.len() != 3 {
                return Err("--center must be a comma-separated 3-vector x,y,z".into());
            }
            let raw = std::fs::read_to_string(&receptor)?;
            let rec_raw = parse_pdb(&raw, false)?;
            let waters = detect_bridging_waters(
                &rec_raw,
                [center[0], center[1], center[2]],
                radius,
                min_hbonds,
            );
            println!("{}", serde_json::to_string_pretty(&waters)?);
        }
        Commands::ValidatePose {
            receptor,
            ligand,
            keep_waters,
        } => {
            let mut rec = read_receptor_file(&receptor, !keep_waters)?;
            if let Some(stem) = receptor.file_stem().and_then(|s| s.to_str()) {
                rec.name = stem.to_string();
            }
            let lig_raw = std::fs::read_to_string(&ligand)?;
            let mut ligs = parse_sdf_3d_with_limit(&lig_raw, 1);
            let mut lig = ligs.pop().ok_or("empty ligand SDF")??;
            struct_core::perceive_all(&mut lig);
            let pb = validate_pose_geometry(&rec, &lig);
            let torsions = analyze_torsions(&lig);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "posebusters": pb,
                    "torsion_report": torsions,
                }))?
            );
        }
        Commands::Dock {
            receptor,
            ligand,
            center,
            size,
            scoring,
            exhaustiveness,
            num_modes,
            seed,
            keep_waters,
            auto_waters,
            no_metal_coord,
            rerank_hyde,
            pharmacophore,
            pharmacophore_file,
            pharm_weight,
            flex_residues,
            box_from_biomolcraft,
            box_padding,
            selectivity_json,
            covalent,
            out_sdf,
            out_dock_bundle,
            out_biomol_zip,
        } => {
            let blueprint_opt = if let Some(pf) = &pharmacophore_file {
                let raw_bp = std::fs::read_to_string(pf)?;
                Some(SiteBlueprint::from_json_str(&raw_bp)?)
            } else {
                None
            };
            let (ctr, sz) = if box_from_biomolcraft {
                let sel = grid_box_from_biomolcraft_selection(box_padding)?;
                (sel.grid_box.center, sel.grid_box.size)
            } else if center.len() == 3 && size.len() == 3 {
                (
                    [center[0], center[1], center[2]],
                    [size[0], size[1], size[2]],
                )
            } else if let Some(bp) = &blueprint_opt {
                (bp.grid_box.center, bp.grid_box.size)
            } else {
                return Err(
                    "--center and --size must be comma-separated 3-vectors x,y,z (or pass --box-from-biomolcraft / --pharmacophore-file)"
                        .into(),
                );
            };
            let rec = if auto_waters && !keep_waters {
                let raw = std::fs::read_to_string(&receptor)?;
                let mut rec_raw = parse_pdb(&raw, false)?;
                let box_r = 0.5 * sz[0].max(sz[1]).max(sz[2]);
                let bw = detect_bridging_waters(&rec_raw, ctr, box_r, 2);
                let keep_ids: Vec<i32> = bw.iter().map(|w| w.res_seq).collect();
                prepare_receptor_keeping_waters(&mut rec_raw, &keep_ids);
                rec_raw
            } else {
                read_receptor_file(&receptor, !keep_waters)?
            };
            let lig_raw = std::fs::read_to_string(&ligand)?;
            let ext = ligand
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("sdf")
                .to_ascii_lowercase();
            let mut lig = match ext.as_str() {
                "pdbqt" => parse_pdbqt(&lig_raw)?,
                "mol2" => parse_mol2(&lig_raw)?,
                "pdb" => parse_pdb(&lig_raw, true)?,
                _ => {
                    let mut ligs = parse_sdf_3d_with_limit(&lig_raw, 1);
                    ligs.pop().ok_or("empty ligand SDF")??
                }
            };
            struct_core::perceive_all(&mut lig);
            let gbox = GridBox::from_center_size(ctr, sz, 0.375)?;
            let sf = match scoring {
                CliScoring::Vina => ScoringFunction::Vina,
                CliScoring::Vinardo => ScoringFunction::Vinardo,
                CliScoring::Hybrid => ScoringFunction::DockCraftHybrid,
            };
            let mut constraints: Vec<DockingConstraint> = blueprint_opt
                .as_ref()
                .map_or_else(Vec::new, |bp| bp.to_docking_constraints(5, pharm_weight));
            for spec in &pharmacophore {
                let parts: Vec<&str> = spec.split(',').collect();
                if parts.len() < 4 {
                    return Err(format!(
                        "invalid --pharmacophore '{spec}' (expected x,y,z,r[,kind])"
                    )
                    .into());
                }
                let px: f64 = parts[0].trim().parse()?;
                let py: f64 = parts[1].trim().parse()?;
                let pz: f64 = parts[2].trim().parse()?;
                let pr: f64 = parts[3].trim().parse()?;
                let kind = match parts
                    .get(4)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref()
                {
                    Some("hdonor" | "donor") => PharmacophoreKind::HDonor,
                    Some("hacceptor" | "acceptor") => PharmacophoreKind::HAcceptor,
                    Some("aromatic" | "arom") => PharmacophoreKind::Aromatic,
                    Some("hydrophobic" | "hyd") => PharmacophoreKind::Hydrophobic,
                    Some("pos" | "positive" | "cation") => PharmacophoreKind::PositiveIonizable,
                    Some("neg" | "negative" | "anion") => PharmacophoreKind::NegativeIonizable,
                    Some("metal" | "metalchelate") => PharmacophoreKind::MetalChelate,
                    _ => PharmacophoreKind::AnyHeavy,
                };
                constraints.push(DockingConstraint::PharmacophoreSphere {
                    center: [px, py, pz],
                    radius: pr,
                    kind,
                    weight: 4.0,
                });
            }
            if let Some(cov) = &covalent {
                let parts: Vec<&str> = cov.split(',').collect();
                if parts.len() != 3 {
                    return Err("--covalent expects rec_atom_idx,lig_atom_idx,bond_len_a".into());
                }
                constraints.push(DockingConstraint::CovalentAttachment {
                    receptor_atom_idx: parts[0].trim().parse()?,
                    ligand_atom_idx: parts[1].trim().parse()?,
                    target_bond_len: parts[2].trim().parse()?,
                    force_k: 45.0,
                });
            }
            let cfg = DockingConfig {
                scoring: sf,
                exhaustiveness,
                num_modes,
                seed,
                metal_coordination: !no_metal_coord,
                constraints,
                flex_residues,
                ..Default::default()
            };
            let mut report = dock_ligand(&rec, &lig, &gbox, &cfg)?;
            if rerank_hyde && report.poses.len() > 1 {
                let eval_rec = report.flex_receptor.as_ref().unwrap_or(&rec);
                let mut scored: Vec<(f64, dock_engine::DockingPose)> = report
                    .poses
                    .into_iter()
                    .map(|p| {
                        let hyde_dg = score_pose_hyde(eval_rec, &p.molecule)
                            .map_or(p.affinity_kcal_mol, |h| h.total_delta_g_kcal);
                        let cons = consensus_affinity_kcal(p.affinity_kcal_mol, hyde_dg);
                        (cons, p)
                    })
                    .collect();
                scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                report.poses = scored
                    .into_iter()
                    .enumerate()
                    .map(|(i, (_, mut p))| {
                        p.mode = i + 1;
                        p
                    })
                    .collect();
            }
            if let Some(sdf_path) = &out_sdf {
                let pose_refs: Vec<&struct_core::Molecule3D> =
                    report.poses.iter().map(|p| &p.molecule).collect();
                std::fs::write(sdf_path, write_sdf_3d(&pose_refs))?;
            }
            if out_dock_bundle.is_some() || out_biomol_zip.is_some() {
                let eval_rec = report.flex_receptor.as_ref().unwrap_or(&rec);
                let sel_opt: Option<SelectivityReport> = if let Some(sp) = &selectivity_json {
                    let raw_sel = std::fs::read_to_string(sp)?;
                    serde_json::from_str(&raw_sel).ok()
                } else {
                    None
                };
                let hydes: Vec<Option<HydeReport>> = report
                    .poses
                    .iter()
                    .map(|p| score_pose_hyde(eval_rec, &p.molecule).ok())
                    .collect();
                let pose_inputs: Vec<DockPoseInput<'_>> = report
                    .poses
                    .iter()
                    .zip(hydes.iter())
                    .map(|(p, h)| DockPoseInput {
                        pose_id: p.mode,
                        name: if p.molecule.name.trim().is_empty() {
                            format!("Mode_{}", p.mode)
                        } else {
                            format!("{}_Mode{}", p.molecule.name, p.mode)
                        },
                        canonical_smiles: p.molecule.source_smiles.clone(),
                        molecule: &p.molecule,
                        vina_kcal: p.affinity_kcal_mol,
                        hyde: h.as_ref(),
                        cnn_score: None,
                        mpo_score: None,
                    })
                    .collect();
                let bw = detect_bridging_waters(
                    &rec,
                    gbox.center,
                    0.5 * gbox.size[0].max(gbox.size[1]).max(gbox.size[2]),
                    2,
                );
                let bundle = build_dockcraft_scene_bundle(
                    &format!("{} — {} DockCraft ViewDockX", rec.name, lig.name),
                    eval_rec,
                    Some(receptor.display().to_string()),
                    &pose_inputs,
                    &BiomolBundleExtras {
                        grid_box: Some(&gbox),
                        constraints: &cfg.constraints,
                        site_blueprint: blueprint_opt.as_ref(),
                        selectivity: sel_opt.as_ref(),
                        bridging_waters: &bw,
                        ..Default::default()
                    },
                );
                if let Some(bundle_path) = &out_dock_bundle {
                    if let Some(par) = bundle_path.parent()
                        && !par.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(par)?;
                    }
                    std::fs::write(bundle_path, serde_json::to_string_pretty(&bundle)?)?;
                    eprintln!(
                        "Wrote BiomolCraft ViewDockX bundle -> {}",
                        bundle_path.display()
                    );
                }
                if let Some(zip_path) = &out_biomol_zip {
                    let bytes = write_biomol_session_zip(&bundle, zip_path)?;
                    eprintln!(
                        "Wrote verified portable BiomolCraft session -> {} ({bytes} bytes)",
                        zip_path.display()
                    );
                }
            }
            let modes: Vec<serde_json::Value> = report
                .poses
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "mode": p.mode,
                        "affinity_kcal": p.affinity_kcal_mol,
                        "terms": p.terms,
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "scoring": format!("{:?}", sf),
                    "elapsed_ms": report.elapsed_ms,
                    "evaluations": report.total_evaluations,
                    "modes": modes,
                }))?
            );
        }
        Commands::ScorePose {
            receptor,
            ligand,
            full,
            keep_waters,
        } => {
            let mut rec = read_receptor_file(&receptor, !keep_waters)?;
            if let Some(stem) = receptor.file_stem().and_then(|s| s.to_str()) {
                rec.name = stem.to_string();
            }
            let lig_raw = std::fs::read_to_string(&ligand)?;
            let mut ligs = parse_sdf_3d_with_limit(&lig_raw, 1);
            let mut lig = ligs.pop().ok_or("empty ligand SDF")??;
            struct_core::perceive_all(&mut lig);
            let hyde = score_pose_hyde(&rec, &lig)?;
            if full {
                let vina = score_complex(&rec, &lig, ScoringFunction::Vina);
                let vinardo = score_complex(&rec, &lig, ScoringFunction::Vinardo);
                let hybrid = score_complex(&rec, &lig, ScoringFunction::DockCraftHybrid);
                let consensus =
                    consensus_affinity_kcal(vina.total_affinity_kcal, hyde.total_delta_g_kcal);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "vina": vina,
                        "vinardo": vinardo,
                        "hybrid": hybrid,
                        "hyde": hyde,
                        "consensus_dg_kcal": consensus,
                    }))?
                );
            } else {
                println!("{}", serde_json::to_string_pretty(&hyde)?);
            }
        }
        Commands::Chimerax {
            receptor,
            ligand,
            name,
            out_dir,
            launch,
        } => {
            let rec = read_receptor_file(&receptor, true)?;
            let lig_raw = std::fs::read_to_string(&ligand)?;
            let mut ligs = parse_sdf_3d_with_limit(&lig_raw, 1);
            let mut lig = ligs.pop().ok_or("empty ligand SDF")??;
            struct_core::perceive_all(&mut lig);
            let hyde = score_pose_hyde(&rec, &lig)?;
            let complex_name = name.unwrap_or_else(|| {
                if lig.name.trim().is_empty() {
                    "DockCraftComplex".to_string()
                } else {
                    lig.name.clone()
                }
            });
            let bundle = if launch {
                launch_chimerax_for_scene(&complex_name, &rec, &lig, &hyde, out_dir.as_deref())?
            } else {
                write_chimerax_session_bundle(&complex_name, &rec, &lig, &hyde, out_dir.as_deref())?
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "scene_dir": bundle.scene_dir.display().to_string(),
                    "script": bundle.script_path.display().to_string(),
                    "receptor": bundle.receptor_path.display().to_string(),
                    "ligand": bundle.ligand_path.display().to_string(),
                    "bundle": bundle.bundle_path.display().to_string(),
                    "chimerax_command": bundle.open_command,
                    "chimerax_on_path": is_chimerax_available(),
                    "launched": launch,
                }))?
            );
        }
        Commands::MdValidate {
            check_env,
            receptor,
            ligand,
            out_dir,
            ns,
            nvt_ps,
            npt_ps,
            temp_k,
            padding_nm,
            charges,
            platform,
            replicates,
            seed,
            mmgbsa_model,
            solute_dielectric,
            python,
            dry_run,
        } => {
            if check_env {
                let status = check_openmm_env(python.as_deref());
                println!("{}", serde_json::to_string_pretty(&status)?);
                return Ok(());
            }
            let rec_p = receptor.ok_or("--receptor is required (or pass --check-env)")?;
            let lig_p = ligand.ok_or("--ligand is required (or pass --check-env)")?;
            let plat = match platform {
                CliMdPlatform::Auto => MdPlatform::Auto,
                CliMdPlatform::Cuda => MdPlatform::Cuda,
                CliMdPlatform::Opencl => MdPlatform::OpenCl,
                CliMdPlatform::Cpu => MdPlatform::Cpu,
            };
            let cfg = MdValidateConfig {
                receptor_path: rec_p,
                ligand_path: lig_p,
                out_dir,
                production_ns: ns,
                nvt_ps,
                npt_ps,
                temperature_k: temp_k,
                padding_nm,
                charge_method: charges,
                platform: plat,
                replicates,
                seed,
                mmgbsa_model,
                solute_dielectric,
                python_override: python,
                dry_run,
                ..Default::default()
            };
            let rep = run_md_validation(&cfg)?;
            println!("{}", rep.render_markdown());
        }
        Commands::LeadOpt {
            receptor,
            ligand,
            selectivity_json,
            mode,
            tpp,
            max_vectors,
            max_analogs,
            top_retro,
            no_external_clis,
            out_dir,
        } => {
            let mut rec = read_receptor_file(&receptor, true)?;
            if let Some(stem) = receptor.file_stem().and_then(|s| s.to_str()) {
                rec.name = stem.to_string();
            }
            let lig_raw = std::fs::read_to_string(&ligand)?;
            let ext = ligand
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("sdf")
                .to_ascii_lowercase();
            let mut lig = match ext.as_str() {
                "pdbqt" => parse_pdbqt(&lig_raw)?,
                "mol2" => parse_mol2(&lig_raw)?,
                "pdb" => parse_pdb(&lig_raw, true)?,
                _ => {
                    let mut ligs = parse_sdf_3d_with_limit(&lig_raw, 1);
                    ligs.pop().ok_or("empty ligand SDF")??
                }
            };
            struct_core::perceive_all(&mut lig);
            let lo_mode = match mode {
                CliLeadOptMode::Combined => LeadOptMode::Combined,
                CliLeadOptMode::PocketGrowth => LeadOptMode::PocketGrowth,
                CliLeadOptMode::SomBlocking => LeadOptMode::SomBlocking,
            };
            let cfg = LeadOptConfig {
                mode: lo_mode,
                tpp_profile: tpp,
                selectivity_json,
                max_vectors,
                max_analogs,
                top_retro,
                use_external_craft_clis: !no_external_clis,
                out_dir,
            };
            let rep = run_lead_optimization(&rec, &lig, &cfg)?;
            println!("{}", rep.render_markdown());
        }
        Commands::Fep {
            check_env,
            receptor,
            offtarget_receptor,
            ligands_sdf,
            backend,
            windows,
            ns_per_window,
            equil_ps,
            temp_k,
            padding_nm,
            charges,
            platform,
            max_edges,
            python,
            dry_run,
            out_dir,
        } => {
            if check_env {
                let status = check_fep_env(python.as_deref());
                println!("{}", serde_json::to_string_pretty(&status)?);
                return Ok(());
            }
            let rec_p = receptor.ok_or("--receptor is required (or pass --check-env)")?;
            let lig_p = ligands_sdf.ok_or("--ligands-sdf is required (or pass --check-env)")?;
            let plat = match platform {
                CliMdPlatform::Auto => MdPlatform::Auto,
                CliMdPlatform::Cuda => MdPlatform::Cuda,
                CliMdPlatform::Opencl => MdPlatform::OpenCl,
                CliMdPlatform::Cpu => MdPlatform::Cpu,
            };
            let be = match backend {
                CliFepBackend::Openmm => FepBackend::OpenmmAlchemical,
                CliFepBackend::Openfe => FepBackend::OpenFe,
            };
            let cfg = FepConfig {
                receptor_path: rec_p,
                offtarget_receptor_path: offtarget_receptor,
                ligands_sdf_path: lig_p,
                out_dir,
                backend: be,
                n_windows: windows,
                ns_per_window,
                equil_ps_per_window: equil_ps,
                temperature_k: temp_k,
                padding_nm,
                charge_method: charges,
                platform: plat,
                max_edges,
                python_override: python,
                dry_run,
                ..Default::default()
            };
            let rep = run_fep_network(&cfg)?;
            println!("{}", rep.render_markdown());
        }
        Commands::RescoreCnn {
            check_env,
            receptor,
            poses,
            out_sdf,
            out_csv,
            cpu,
            gnina_bin,
        } => {
            if check_env {
                let status = check_gnina_env(gnina_bin.as_deref());
                println!("{}", serde_json::to_string_pretty(&status)?);
                return Ok(());
            }
            let rec_p = receptor.ok_or("--receptor is required (or pass --check-env)")?;
            let pos_p = poses.ok_or("--poses is required (or pass --check-env)")?;
            let mut rec = read_receptor_file(&rec_p, true)?;
            if let Some(stem) = rec_p.file_stem().and_then(|s| s.to_str()) {
                rec.name = stem.to_string();
            }
            let cfg = GninaRescoreConfig {
                receptor_path: rec_p,
                poses_sdf_path: pos_p,
                out_sdf_path: out_sdf,
                out_csv_path: out_csv,
                force_cpu: cpu,
                gnina_override: gnina_bin,
            };
            let rep = run_gnina_rescore(&cfg, Some(&rec))?;
            println!("{}", rep.render_markdown());
        }
        Commands::CoFold {
            check_env,
            backend,
            name,
            receptor_pdb,
            sequence,
            partner_sequence,
            rna_seq,
            dna_seq,
            ligand_smiles,
            ion,
            reference_ligand,
            no_affinity,
            use_msa_server,
            samples,
            bin,
            timeout_s,
            project_ref,
            ip_tier,
            emit_job_bundle,
            ingest_job_bundle,
            dry_run,
            out_dir,
        } => {
            let be = match backend {
                CliCoFoldBackend::Boltz => CoFoldBackend::Boltz,
                CliCoFoldBackend::Chai => CoFoldBackend::Chai,
            };
            if check_env {
                let st = check_cofold_env(be, bin.as_deref());
                println!("{}", serde_json::to_string_pretty(&st)?);
                return Ok(());
            }
            if let Some(remote_out) = ingest_job_bundle {
                let cfg = CoFoldConfig {
                    job_name: name,
                    backend: be,
                    reference_ligand_path: reference_ligand,
                    timeout_s,
                    out_dir,
                    ..Default::default()
                };
                let (verified, rep) = ingest_cofold_job_bundle(&remote_out, &cfg)?;
                eprintln!(
                    "Verified {} artifact(s) from '{}' (job_id={}) via SHA-256.",
                    verified.verified_files.len(),
                    verified.manifest.target,
                    verified.manifest.job_id
                );
                println!("{}", rep.render_markdown());
                return Ok(());
            }
            let mut entities: Vec<CoFoldEntity> = Vec::new();
            if let Some(seq) = sequence {
                entities.push(CoFoldEntity::Protein {
                    chain_id: "A".to_string(),
                    sequence: seq.trim().to_ascii_uppercase(),
                });
            } else if let Some(rp) = receptor_pdb {
                let rec = read_receptor_file(&rp, true)?;
                for (cid, seq) in extract_protein_sequences_from_mol(&rec) {
                    entities.push(CoFoldEntity::Protein {
                        chain_id: cid,
                        sequence: seq,
                    });
                }
            }
            if let Some(pseq) = partner_sequence {
                entities.push(CoFoldEntity::Protein {
                    chain_id: "P".to_string(),
                    sequence: pseq.trim().to_ascii_uppercase(),
                });
            }
            if let Some(rseq) = rna_seq {
                entities.push(CoFoldEntity::Rna {
                    chain_id: "R".to_string(),
                    sequence: rseq.trim().to_ascii_uppercase(),
                });
            }
            if let Some(dseq) = dna_seq {
                entities.push(CoFoldEntity::Dna {
                    chain_id: "D".to_string(),
                    sequence: dseq.trim().to_ascii_uppercase(),
                });
            }
            if let Some(smi) = ligand_smiles {
                entities.push(CoFoldEntity::LigandSmiles {
                    chain_id: "L".to_string(),
                    smiles: smi.trim().to_string(),
                });
            }
            for (ii, ccd) in ion.iter().enumerate() {
                entities.push(CoFoldEntity::IonOrCcd {
                    chain_id: format!("I{}", ii + 1),
                    ccd_code: ccd.trim().to_ascii_uppercase(),
                });
            }
            let cfg = CoFoldConfig {
                job_name: name,
                backend: be,
                entities,
                predict_affinity: !no_affinity,
                use_msa_server,
                diffusion_samples: samples,
                reference_ligand_path: reference_ligand,
                bin_override: bin,
                timeout_s,
                dry_run,
                out_dir,
            };
            if let Some(bundle_dir) = emit_job_bundle {
                let parsed_ip = match ip_tier.trim().to_ascii_lowercase().as_str() {
                    "public" => craftbio_compute::IpTier::Public,
                    "confidential" => craftbio_compute::IpTier::Confidential,
                    other => {
                        return Err(format!(
                            "invalid --ip-tier '{other}' (expected public | confidential)"
                        )
                        .into());
                    }
                };
                let (jid, spec_path) = emit_cofold_job_bundle(
                    &cfg,
                    &bundle_dir,
                    None,
                    project_ref.as_deref(),
                    parsed_ip,
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "job_id": jid,
                        "backend": be.as_str(),
                        "bundle_dir": bundle_dir.display().to_string(),
                        "job_spec": spec_path.display().to_string(),
                    }))?
                );
                return Ok(());
            }
            let rep = run_cofold_prediction(&cfg)?;
            println!("{}", rep.render_markdown());
        }
        Commands::ExportHtml {
            receptor,
            ligand,
            title,
            selectivity_json,
            md_metrics,
            fep_metrics,
            pk_json,
            pk_svg,
            no_offline_molstar,
            out,
        } => {
            let mut rec = read_receptor_file(&receptor, true)?;
            if let Some(stem) = receptor.file_stem().and_then(|s| s.to_str()) {
                rec.name = stem.to_string();
            }
            let lig_raw = std::fs::read_to_string(&ligand)?;
            let ext = ligand
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("sdf")
                .to_ascii_lowercase();
            let mut ligs: Vec<struct_core::Molecule3D> = match ext.as_str() {
                "pdbqt" => vec![parse_pdbqt(&lig_raw)?],
                "mol2" => vec![parse_mol2(&lig_raw)?],
                "pdb" => vec![parse_pdb(&lig_raw, true)?],
                _ => parse_sdf_3d_with_limit(&lig_raw, 30)
                    .into_iter()
                    .filter_map(Result::ok)
                    .collect(),
            };
            for m in &mut ligs {
                struct_core::perceive_all(m);
            }
            let cfg = HtmlDossierConfig {
                title,
                selectivity_json,
                md_metrics_json: md_metrics,
                fep_metrics_json: fep_metrics,
                pk_dose_json: pk_json,
                pk_svg_path: pk_svg,
                offline_embed_molstar: !no_offline_molstar,
            };
            let summary = write_interactive_html_dossier(&rec, &ligs, &cfg, &out)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Commands::Campaign {
            spec,
            init_template,
        } => {
            if let Some(tpl_path) = init_template {
                let tpl = default_cdk2_campaign_template();
                std::fs::write(&tpl_path, serde_json::to_string_pretty(&tpl)?)?;
                println!(
                    "Wrote reproducible CampaignSpec template -> {}",
                    tpl_path.display()
                );
                return Ok(());
            }
            let sp = spec.ok_or("provide --spec <campaign.json> (or --init-template <path>)")?;
            let raw = std::fs::read_to_string(&sp)?;
            let parsed: CampaignSpec = serde_json::from_str(&raw)?;
            let manifest = run_campaign(&parsed)?;
            println!("{}", manifest.render_markdown());
        }
        Commands::LinkBiomol {
            pdb,
            dcd,
            poses_sdf,
            blueprint,
            selectivity_json,
            out_bundle,
            out_biomol_zip,
            out_artcraft_dir,
            launch,
            module,
        } => {
            if let Some(sdf_p) = poses_sdf {
                let mut rec = read_receptor_file(&pdb, true)?;
                if let Some(stem) = pdb.file_stem().and_then(|s| s.to_str()) {
                    rec.name = stem.to_string();
                }
                let raw_sdf = std::fs::read_to_string(&sdf_p)?;
                let mut pose_mols: Vec<struct_core::Molecule3D> =
                    parse_sdf_3d_with_limit(&raw_sdf, 50)
                        .into_iter()
                        .filter_map(Result::ok)
                        .collect();
                for m in &mut pose_mols {
                    struct_core::perceive_all(m);
                }
                let bp_opt = if let Some(bp_p) = &blueprint {
                    let s = std::fs::read_to_string(bp_p)?;
                    Some(SiteBlueprint::from_json_str(&s)?)
                } else {
                    None
                };
                let sel_opt: Option<SelectivityReport> = if let Some(sp) = &selectivity_json {
                    let s = std::fs::read_to_string(sp)?;
                    serde_json::from_str(&s).ok()
                } else {
                    None
                };
                let hydes: Vec<Option<HydeReport>> = pose_mols
                    .iter()
                    .map(|m| score_pose_hyde(&rec, m).ok())
                    .collect();
                let vinas: Vec<f64> = pose_mols
                    .iter()
                    .map(|m| score_complex(&rec, m, ScoringFunction::Vina).total_affinity_kcal)
                    .collect();
                let pose_inputs: Vec<DockPoseInput<'_>> = pose_mols
                    .iter()
                    .enumerate()
                    .map(|(i, m)| DockPoseInput {
                        pose_id: i + 1,
                        name: if m.name.trim().is_empty() {
                            format!("Pose_{}", i + 1)
                        } else {
                            m.name.clone()
                        },
                        canonical_smiles: m.source_smiles.clone(),
                        molecule: m,
                        vina_kcal: vinas[i],
                        hyde: hydes[i].as_ref(),
                        cnn_score: None,
                        mpo_score: None,
                    })
                    .collect();
                let gbox = bp_opt.as_ref().map(|b| b.grid_box.clone()).or_else(|| {
                    pose_mols
                        .first()
                        .and_then(|m| GridBox::from_ligand(m, 5.5).ok())
                });
                let bundle = build_dockcraft_scene_bundle(
                    &format!("{} ViewDockX", rec.name),
                    &rec,
                    Some(pdb.display().to_string()),
                    &pose_inputs,
                    &BiomolBundleExtras {
                        grid_box: gbox.as_ref(),
                        site_blueprint: bp_opt.as_ref(),
                        selectivity: sel_opt.as_ref(),
                        trajectory_dcd_path: dcd.as_ref().map(|d| d.display().to_string()),
                        ..Default::default()
                    },
                );
                if let Some(ob) = &out_bundle {
                    if let Some(par) = ob.parent()
                        && !par.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(par)?;
                    }
                    std::fs::write(ob, serde_json::to_string_pretty(&bundle)?)?;
                    println!(
                        "Wrote ViewDockX bundle ({} poses) -> {}",
                        bundle.poses.len(),
                        ob.display()
                    );
                }
                if let Some(zp) = &out_biomol_zip {
                    let bytes = write_biomol_session_zip(&bundle, zp)?;
                    println!(
                        "Wrote verified portable .biomol.zip session ({} poses, {bytes} bytes) -> {}",
                        bundle.poses.len(),
                        zp.display()
                    );
                }
                if let Some(ad) = &out_artcraft_dir {
                    let sum = export_dockcraft_artcraft_report(&bundle, ad)?;
                    println!(
                        "Exported DockCraft ArtCraft report -> {} (DOCX={:?}, PPTX={:?}, XLSX={:?})",
                        sum.out_dir, sum.wordcraft_docx, sum.deckcraft_pptx, sum.gridcraft_xlsx
                    );
                }
                if launch {
                    let rep = send_or_launch_biomolcraft(&rec.name, &bundle, None)?;
                    println!(
                        "ViewDockX delivered to BiomolCraft (live={}, launched={}, poses={}) -> {}",
                        rep.pushed_live,
                        rep.launched_new_instance,
                        rep.pose_count,
                        rep.bundle_path.display()
                    );
                } else if out_bundle.is_none()
                    && out_biomol_zip.is_none()
                    && out_artcraft_dir.is_none()
                {
                    let live = craftbio_scene::discover_craft_instances(None, Some("biomolcraft"))?;
                    let target = live
                        .first()
                        .ok_or("no running BiomolCraft instance on Craft Link v1 (pass --launch or --out-bundle)")?;
                    let reply =
                        craftbio_scene::push_dockcraft_bundle_via_craft_link(target, &bundle)?;
                    println!("Craft Link v1 → BiomolCraft ViewDockX: {reply}");
                }
            } else if let Some(d) = dcd {
                let live = craftbio_scene::discover_craft_instances(None, Some("biomolcraft"))?;
                let target = live
                    .first()
                    .ok_or("no running BiomolCraft instance on Craft Link v1")?;
                let reply = craftbio_scene::send_trajectory_via_craft_link(
                    target,
                    "dockcraft",
                    &pdb.display().to_string(),
                    &d.display().to_string(),
                )?;
                println!("Craft Link v1 → BiomolCraft trajectory: {reply}");
            } else {
                let reply = craftbio_scene::push_pdb_to_live_biomolcraft(
                    "dockcraft",
                    &pdb.display().to_string(),
                    module.as_deref(),
                )?;
                println!("Craft Link v1 → BiomolCraft: {reply}");
            }
        }
        Commands::KbBrief {
            target,
            context_json,
            kb_overlay,
        } => {
            let cwd = std::env::current_dir()?;
            let sb = craftbio_sandbox::PathSandbox::new(
                Some(cwd),
                None,
                craftbio_sandbox::DEFAULT_MAX_FILE_BYTES,
            )?;
            let ctx = craftbio_kb::load_context_or_session(&sb, context_json.as_deref())?;
            let (kb, warnings) = craftbio_kb::mount_kb_overlays_or_default(&sb, &kb_overlay)?;
            let brief = craftbio_kb::kb_docking_selectivity_brief(&kb, &target, ctx.as_ref());
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "kb_brief": brief,
                    "mount_warnings": warnings,
                }))?
            );
        }
        Commands::Mcp {
            read_root,
            write_root,
            transport,
            bind,
            auth_token,
        } => {
            let (eff_read, eff_write) =
                craftbio_sandbox::resolve_sandbox_roots("DOCKCRAFT", read_root, write_root);
            let sandbox = PathSandbox::new(eff_read, eff_write, DEFAULT_MAX_FILE_BYTES)?;
            match transport {
                McpTransport::Stdio => mcp::serve_stdio(&sandbox)?,
                McpTransport::Tcp => {
                    let tok = auth_token
                        .filter(|s| !s.trim().is_empty())
                        .ok_or("--auth-token is mandatory when --transport tcp")?;
                    mcp::serve_tcp(sandbox, &bind, &tok)?;
                }
            }
        }
    }
    Ok(())
}
