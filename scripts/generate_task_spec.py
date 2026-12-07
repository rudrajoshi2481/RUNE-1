#!/usr/bin/env python3
"""Generate 1000+ real-world workflow task specifications for dataset generation.

Each task is a prompt for an AI agent to author a valid .runbook workflow.
Tasks use REAL pack ids and REAL node titles from the downloaded hub catalog.

Horizon definitions:
  short  = 2-4 operation nodes   (single analysis step)
  medium = 5-8 operation nodes   (multi-step analysis)
  long   = 9+ operation nodes    (end-to-end pipeline)

Expansion axes (each combination = one distinct task):
  variants  = alternative valid method chains for the same scientific goal
  scenarios = distinct real-world biological/chemical contexts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Template library. Node titles must match the hub catalog exactly.
# ---------------------------------------------------------------------------
# fmt: off

T = []

def flow(domain, packs, title, chain, scenarios, variants=None, notes=""):
    T.append({
        "domain": domain, "packs": packs, "title": title,
        "chain": chain, "scenarios": scenarios,
        "variants": variants or [], "notes": notes,
    })

# ===========================================================================
# CHEMINFORMATICS (sorcerylab/rdkit + medchem + molfeat + admet + qsar...)
# ===========================================================================

# --- library curation / filtering ---
flow("cheminformatics", ["sorcerylab/rdkit"],
    "Curate a compound library: standardize, filter PAINS/reactive groups, export",
    ["Read Molecule File", "Standardize Molecule", "Screen Filter Catalogs", "Write Molecule File"],
    [
        "You purchased a 2,000-compound screening library as an SDF and want to remove reactive/PAINS compounds before ordering",
        "A vendor sent an SD-file of 850 fragments; clean it up and flag undesirable chemotypes before uploading to your inventory",
        "You downloaded the Asinex gold-platinum collection subset and need a standardized, filtered version for virtual screening",
    ],
    variants=[
        (["Read Molecule File", "Standardize Molecule", "Add / Remove Hydrogens", "Screen Filter Catalogs", "Molecule Hash", "Write Molecule File"],
         "same curation goal but also normalize protonation/hydrogens and deduplicate by exact molecule hash"),
        (["Read Molecule File", "Standardize Molecule", "Enumerate Tautomers", "Screen Filter Catalogs", "Write Molecule File"],
         "variant that enumerates tautomers before filtering so tautomeric PAINS are caught"),
    ])

flow("cheminformatics", ["sorcerylab/rdkit"],
    "Compute molecular descriptors and drug-likeness for a compound set",
    ["SMILES to Molecule", "Calculate Descriptors", "Drug Likeness Score"],
    [
        "You have a CSV of 300 SMILES from a patent and want Lipinski/QED-style profiling",
        "You need physchem triage of 50 hits from a fragment screen before committing to analog synthesis",
        "A collaborator emailed a list of 25 natural product SMILES; profile their drug-likeness",
    ],
    variants=[
        (["SMILES to Molecule", "Generate Conformer", "Calculate 3D Descriptors", "Calculate Descriptors", "Drug Likeness Score"],
         "same goal but include 3D descriptors (requires conformer generation)"),
    ])

flow("cheminformatics", ["sorcerylab/rdkit"],
    "Cluster a chemical library and pick diverse representatives",
    ["Read Molecule File", "Generate Fingerprint", "Cluster Molecules", "Draw Molecule Grid"],
    [
        "You have 1,200 screening hits and want 50 maximally diverse compounds for follow-up",
        "Before ordering a focused library, cluster the 800 available analogs and visualize representatives",
        "Diversity selection for a 96-well plate from a 2,500 compound deck",
    ],
    variants=[
        (["Read Molecule File", "Generate Fingerprint", "Similarity Matrix", "Cluster Molecules", "Murcko Scaffold", "Draw Molecule Grid"],
         "variant using explicit similarity matrix plus scaffold analysis of cluster centers"),
    ])

flow("cheminformatics", ["sorcerylab/rdkit", "packdev/medchem"],
    "Scaffold analysis and medchem triage of hit series",
    ["Read Molecule File", "Murcko Scaffold", "Medchem: R-Group Decomposition", "Medchem: NIBR/Industry Filters"],
    [
        "You have 120 confirmed actives from a phenotypic screen and want to understand scaffold diversity and R-group SAR",
        "Analyze which cores dominate your 400-compound hit list and flag structures that big-pharma filters reject",
    ],
    variants=[
        (["Read Molecule File", "Medchem: Matched Molecular Pairs", "Medchem: Lilly Demerits", "Medchem: NIBR/Industry Filters"],
         "same triage goal via matched molecular pair analysis instead of R-group decomposition"),
        (["Read Molecule File", "Murcko Scaffold", "Medchem: Chemical Space Plot", "Medchem: NIBR/Industry Filters", "Medchem: R-Group Decomposition"],
         "fuller version adding a chemical space visualization"),
    ])

flow("cheminformatics", ["sorcerylab/rdkit"],
    "Similarity search: find analogs of a lead compound in a vendor library",
    ["Read Molecule File", "Generate Fingerprint", "Similarity Search", "Write Molecule File"],
    [
        "Your lead compound ERK-77 is micromolar but toxic; find close analogs in the 40k Enamine in-stock library",
        "A natural product hit cannot be synthesized; search for purchasable lookalikes",
        "You need 10 analogs of a fluorescent probe scaffold for structure-property optimization",
    ],
    variants=[
        (["Read Molecule File", "Generate Fingerprint", "Substructure Search", "Write Molecule File"],
         "same goal via substructure constraint instead of fingerprint similarity"),
        (["Read Molecule File", "Find Maximum Common Substructure", "Generate Fingerprint", "Similarity Search", "Write Molecule File"],
         "variant that first identifies the shared core via MCS, then searches by similarity"),
    ])

flow("cheminformatics", ["sorcerylab/rdkit", "packdev/molfeat"],
    "Featurize molecules with pretrained embeddings for downstream ML",
    ["Read Molecule File", "Molfeat: Featurize", "Molfeat: Pretrained Embeddings"],
    [
        "You want learned molecular embeddings for 5,000 compounds to train a toxicity classifier later",
        "Compare classical fingerprints vs pretrained transformer embeddings for your 800-compound dataset",
    ],
    variants=[
        (["Read Molecule File", "Molfeat: Benchmark Compare"],
         "variant that benchmarks multiple featurizers head-to-head on the dataset"),
    ])

# --- QSAR model building ---
flow("qsar", ["sorcerylab/qsar", "sorcerylab/rdkit"],
    "Build and validate a QSAR model from measured activities",
    ["Read Molecule File", "QSAR: Build Descriptors", "QSAR: Train Model", "QSAR: Predict", "QSAR: Feature Importance"],
    [
        "You measured IC50 for 96 compounds against CDK2 and want a predictive model for prioritizing new analogs",
        "Build a solubility QSAR from your internal 400-measurement dataset and interpret which descriptors matter",
        "You have percent-inhibition data at 10 uM for 250 compounds; train a model and screen 2,000 virtual analogs",
    ],
    variants=[
        (["Read Molecule File", "QSAR: Build Descriptors", "QSAR: Train Model", "QSAR: Applicability Domain", "QSAR: Predict"],
         "variant adding applicability-domain estimation so predictions outside chemical space are flagged"),
        (["Read Molecule File", "QSAR: Build Descriptors", "QSAR X: Scaffold Split", "QSAR: Train Model", "QSAR X: Cross-Validate"],
         "variant using scaffold-split validation instead of random split — stricter generalization test", ["packdev/qsar-extras"]),
    ])

flow("qsar", ["packdev/pytdc", "sorcerylab/qsar"],
    "Benchmark a model on a TDC benchmark dataset",
    ["TDC: Load Benchmark", "TDC: Scaffold Split", "QSAR: Train Model", "TDC: Evaluate"],
    [
        "Evaluate your QSAR implementation on the TDC hERG benchmark with a proper scaffold split",
        "Reproduce baseline numbers on TDC Caco-2 permeability before publishing your method",
    ])

# --- ADMET ---
flow("admet", ["sorcerylab/admet", "sorcerylab/rdkit"],
    "ADMET profiling of a hit series",
    ["Read Molecule File", "ADMET: Predict", "ADMET: Screen & Flag"],
    [
        "Profile 30 optimized leads for ADMET liabilities before nominating a preclinical candidate",
        "You have 200 docking hits; flag the ones likely to fail for solubility, hERG, or microsomal stability",
    ],
    variants=[
        (["Read Molecule File", "ADMET X: Batch Screen", "ADMET X: hERG/CYP Panel", "ADMET X: Compare Molecules"],
         "variant using the extended ADMET-X panel with explicit hERG/CYP breakdown", ["packdev/admet-extras"]),
        (["Read Molecule File", "ADMET: Predict", "ADMET X: Per-Property Breakdown", "ADMET X: Compare Molecules"],
         "variant combining base prediction with per-property breakdown analysis", ["packdev/admet-extras"]),
    ])

# --- synthesis planning ---
flow("synthesis", ["packdev/aizynthfinder", "sorcerylab/rdkit"],
    "Retrosynthetic route search for target molecules",
    ["SMILES to Molecule", "AiZynth: Configure Search", "AiZynth: Search Routes", "AiZynth: Parse Routes"],
    [
        "You designed 5 novel kinase inhibitors in silico and need synthetic routes before ordering building blocks",
        "Find a route to a key intermediate that avoids the expensive palladium coupling in the literature synthesis",
    ],
    variants=[
        (["SMILES to Molecule", "AiZynth: Configure Search", "AiZynth: Batch Search", "Stock: Build/Query", "AiZynth: Parse Routes"],
         "variant that batch-searches multiple targets and cross-references building-block stock availability"),
    ])

# --- reaction enumeration ---
flow("cheminformatics", ["sorcerylab/rdkit"],
    "Enumerate a virtual library by reaction",
    ["SMILES to Molecule", "Run Reaction", "Standardize Molecule", "Write Molecule File"],
    [
        "Enumerate amide products from 20 acid chlorides x 50 amines for a focused library",
        "You have a Suzuki coupling SMARTS and reagent lists; enumerate 1,000 virtual products",
    ],
    variants=[
        (["SMILES to Molecule", "Run Reaction", "Standardize Molecule", "Enumerate Stereoisomers", "Write Molecule File"],
         "variant that additionally enumerates undefined stereocenters in the products"),
        (["SMILES to Molecule", "Run Reaction", "BRICS Build", "Write Molecule File"],
         "variant combining reaction enumeration with BRICS recombination for diversity"),
    ])

# ===========================================================================
# DOCKING & STRUCTURE (docking, diffdock, smina, structure-prediction, md)
# ===========================================================================

flow("docking", ["sorcerylab/docking"],
    "Dock a single ligand into a receptor and analyze interactions",
    ["PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Docking: Prepare Ligand", "Docking: Compute Search Box", "Vina: Dock Ligand", "Docking: Parse Vina Results", "ProLIF: Interaction Fingerprints"],
    [
        "Dock your lead compound into the ATP site of CDK2 (PDB 1H1Q) and characterize the binding interactions",
        "Validate your docking protocol by re-docking the crystallographic ligand of HSP90 (PDB 1YET)",
        "You synthesized a new analog; dock it into BRD4 (PDB 3MXF) and compare interactions with the parent compound",
    ],
    variants=[
        (["PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Docking: Prepare Ligand", "Docking: Compute Search Box", "Vina: Dock Ligand", "Docking: Poses to SDF + NGL Scene", "ProLIF: LigNetwork 2D Plot"],
         "variant ending in visual outputs (3D scene + 2D interaction diagram) for a lab meeting"),
        (["PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Docking: Prepare Ligand", "Vina: Score / Minimize Pose", "ProLIF: Interaction Barcode"],
         "variant that only rescoring/minimizing an existing pose rather than full docking"),
    ])

flow("docking", ["sorcerylab/docking", "sorcerylab/rdkit"],
    "Virtual screen: dock a library and triage hits",
    ["PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Read Molecule File", "Docking: Compute Search Box", "Vina: Batch Docking", "Docking: Parse Vina Results", "ProLIF: Interaction Fingerprints"],
    [
        "Screen 500 fragments against the SARS-CoV-2 Mpro active site (PDB 6LU7) and rank by interactions with the catalytic dyad",
        "Dock your 200-compound focused library into the estrogen receptor ligand binding domain (PDB 1ERE)",
        "Virtual screen of a 1,000-compound diversity set against Keap1 (PDB 4L71) for NRF2 pathway activation",
    ],
    variants=[
        (["PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Read Molecule File", "Generate Conformer", "Docking: Compute Search Box", "Vina: Batch Docking", "Docking: Parse Vina Results", "ProLIF: Interaction Fingerprints", "Cluster Molecules"],
         "extended variant adding conformer generation and post-docking chemical clustering of hits"),
    ])

flow("docking", ["packdev/diffdock", "sorcerylab/docking"],
    "Diffusion-based docking with confidence ranking and validation",
    ["PDB: Fetch Structure by ID", "DiffDock: Predict Pose", "DiffDock: Confidence Ranking", "PoseBusters: Validate Pose Geometry"],
    [
        "Dock a flexible peptide-like ligand where Vina performs poorly, using DiffDock, and sanity-check geometry with PoseBusters",
        "Compare DiffDock poses vs Vina for a fragment in a shallow binding pocket and validate physical plausibility",
    ],
    variants=[
        (["PDB: Fetch Structure by ID", "DiffDock: Predict Pose", "PoseBusters: Validate Pose Geometry", "Smina: Rescore", "ProLIF: Interaction Fingerprints"],
         "variant that rescored DiffDock poses with smina and analyzes interactions", ["packdev/smina"]),
    ])

flow("structure", ["sorcerylab/structure-prediction" if False else "packdev/structure-prediction"],
    "Predict protein structure from sequence and assess confidence",
    ["Structure: ColabFold Predict", "Structure: Extract Confidence", "Structure: Confidence Plots"],
    [
        "You have the sequence of an uncharacterized bacterial enzyme and need a structural model to plan mutagenesis",
        "Predict the structure of a designed protein and check whether the core is confidently packed",
    ],
    variants=[
        (["Structure: Boltz-2 Predict", "Structure: Extract Confidence", "Structure: Confidence Plots"],
         "same goal using Boltz-2 instead of ColabFold"),
        (["Structure: Chai-1 Predict", "Structure: Extract Confidence", "Structure: PAE Domain Segmentation"],
         "variant using Chai-1 and segmenting domains from the PAE matrix"),
        (["Structure: ColabFold Predict", "Structure: PAE Domain Segmentation", "Foldseek: EasySearch", "Structure: Parse Hits"],
         "extended version: predict then search the PDB for structural homologs with foldseek", ["packdev/structure-search"]),
    ])

flow("structure", ["packdev/structure-search"],
    "Structural similarity search across the PDB",
    ["Foldseek: CreateDB", "Foldseek: EasySearch", "Structure: Parse Hits"],
    [
        "You crystallized a protein of unknown function; find structurally similar proteins to infer its role",
        "Search for all PDB entries resembling your AlphaFold model of a viral protein",
    ],
    variants=[
        (["MMseqs2: EasySearch", "Structure: Parse Hits"],
         "variant using sequence-based search (MMseqs2) instead of structure-based"),
        (["MMseqs2: Cluster", "Foldseek: EasySearch", "Structure: Parse Hits"],
         "variant that first clusters a sequence set then searches representatives"),
    ])

flow("md-analysis", ["packdev/md-analysis"],
    "Analyze a molecular dynamics trajectory",
    ["MD: Load Trajectory Info", "MD: RMSD RMSF Rg", "MD: Convergence Report"],
    [
        "You ran a 200 ns GROMACS simulation of a kinase-inhibitor complex; assess equilibration and flexibility",
        "Check whether your 500 ns membrane protein simulation converged before analyzing binding events",
    ],
    variants=[
        (["MD: Load Trajectory Info", "MD: Contacts H-bonds", "MD: Contact Distance Maps", "MD: RMSD RMSF Rg"],
         "variant focused on interaction stability: hydrogen bonds and contact maps over the trajectory"),
    ])

flow("protein-design", ["packdev/protein-design"],
    "Design protein binders with RFdiffusion + ProteinMPNN + validation",
    ["Design: RFdiffusion Backbones", "Design: ProteinMPNN Sequences", "Design: ipSAE Interface Score", "Design: Composite QC Table"],
    [
        "Design a small helical binder against the IL-6 receptor interface and filter by interface quality scores",
        "Generate binder candidates for a viral spike epitope, sequence them, and rank with composite QC",
    ],
    variants=[
        (["Design: RFdiffusion Backbones", "Design: LigandMPNN Sequences", "Design: Cluster Dereplicate", "Design: ipSAE Interface Score", "Design: Composite QC Table"],
         "variant using LigandMPNN (small-molecule-aware) and cluster dereplication"),
        (["Design: RFdiffusion Backbones", "Design: SolubleMPNN Sequences", "Design: ipSAE Interface Score"],
         "variant using SolubleMPNN for soluble expression"),
    ])

# ===========================================================================
# PEPTIDES
# ===========================================================================

flow("peptides", ["sorcerylab/peptides"],
    "Analyze peptide sequences: properties and motifs",
    ["Peptide: Residue Properties", "Peptide: Motif Discovery"],
    [
        "You have 200 peptide hits from a phage display screen; compute physicochemical properties and find enriched motifs",
        "Characterize charge/hydrophobicity distribution of 50 antimicrobial peptide candidates",
    ],
    variants=[
        (["DNA: Translate to Peptide", "Peptide: Residue Properties", "Peptide: Motif Discovery"],
         "variant starting from DNA sequences that must be translated first"),
    ])

flow("peptides", ["sorcerylab/peptides"],
    "mRNA display selection analysis: count, enrich, sequence",
    ["mRNA Display: FASTQ to Peptide Counts", "mRNA Display: Peptide Enrichment", "Peptide: Motif Discovery"],
    [
        "You completed 3 rounds of mRNA display selection against a target; compute enrichment and identify binding motifs",
        "Analyze NGS data from a RaPID display selection for macrocyclic peptide binders",
    ],
    variants=[
        (["mRNA Display: FASTQ to Peptide Counts", "mRNA Display: Peptide Enrichment", "Peptide: Sequence to Boltz YAML", "Boltz: Predict Structure", "Peptide: Parse Boltz Results"],
         "extended variant: enrich, then predict structures of top peptide hits with Boltz"),
    ])

flow("peptides", ["sorcerylab/peptides"],
    "Predict peptide structure and convert to small-molecule representation",
    ["Peptide: Sequence to Boltz YAML", "Boltz: Model Setup", "Boltz: Predict Structure", "Peptide: Parse Boltz Results"],
    [
        "You designed a 15-mer stapled peptide and want a structural model before synthesis",
        "Predict the bound conformation of a peptide inhibitor candidate",
    ],
    variants=[
        (["Peptide: Sequence to SMILES", "Peptide: Sequence to Boltz YAML", "Boltz: Predict Structure"],
         "variant additionally converting the peptide to SMILES for downstream chemistry"),
    ])

# ===========================================================================
# BULK RNA-SEQ / TRANSCRIPTOMICS
# ===========================================================================

flow("rna-seq", ["sorcerylab/rna-seq"],
    "Full bulk RNA-seq differential expression pipeline from FASTQ",
    ["FastQC Quality Control", "fastp Trimming", "HISAT2 Alignment", "featureCounts — Read Quantification", "Process featureCounts — Count Matrix", "DESeq2 — Differential Expression", "RNA-seq: DESeq2 QC & Plots", "RNA-seq: Pathway Enrichment (gseapy)"],
    [
        "You have paired-end RNA-seq from 4 control and 4 drug-treated HeLa replicates and need differentially expressed genes and enriched pathways",
        "Liver RNA-seq from wild-type vs knockout mice (5 per group): full DE analysis with QC",
        "Time-course experiment day 0 vs day 7 of differentiation, 3 replicates each: find expression changes and pathway-level effects",
    ],
    variants=[
        (["FastQC Quality Control", "fastp Trimming", "RNA-seq: Salmon Index", "RNA-seq: Salmon Quant", "RNA-seq: Salmon to Gene Counts (tximport)", "DESeq2 — Differential Expression", "RNA-seq: DESeq2 QC & Plots", "RNA-seq: Pathway Enrichment (gseapy)"],
         "same goal using alignment-free Salmon quantification instead of HISAT2+featureCounts"),
        (["FastQC Quality Control", "fastp Trimming", "HISAT2 Alignment", "featureCounts — Read Quantification", "DESeq2 — Differential Expression", "RNA-seq: MultiQC Report"],
         "variant emphasizing QC aggregation with MultiQC instead of pathway enrichment"),
    ])

flow("rna-seq", ["sorcerylab/rna-seq"],
    "QC-only triage of incoming sequencing data",
    ["FastQC Quality Control", "RNA-seq: MultiQC Report"],
    [
        "The core facility just delivered 24 RNA-seq samples; check quality before committing to analysis",
        "A collaborator's FASTQ files look suspicious (low mapping); verify per-base quality and adapter content",
    ],
    variants=[
        (["FastQC Quality Control", "fastp Trimming", "RNA-seq: MultiQC Report"],
         "variant that trims first so the report compares pre/post trimming"),
    ])

flow("rna-seq", ["sorcerylab/rna-seq"],
    "Strandedness inference then quantification",
    ["RNA-seq: Infer Strandedness (Salmon libtype)", "RNA-seq: Salmon Quant", "RNA-seq: Salmon to Gene Counts (tximport)"],
    [
        "You inherited RNA-seq data with no library-prep documentation; infer strandedness before quantifying",
        "A public dataset lacks protocol metadata: determine the library type empirically then quantify",
    ])

flow("splicing", ["packdev/splicing", "sorcerylab/rna-seq"],
    "Differential splicing analysis between conditions",
    ["HISAT2 Alignment", "rMATS: Differential Splicing", "rMATS: Parse Output", "Splicing: MAJIQ-Style PSI Summary Plots"],
    [
        "You suspect your splicing-factor knockout changes exon skipping; quantify differential splicing vs wild-type from aligned RNA-seq",
        "Compare alternative splicing between tumor and normal tissue RNA-seq samples",
    ],
    variants=[
        (["HISAT2 Alignment", "Leafcutter: Quantify Intron Clusters + Diff"],
         "variant using intron-cluster-based Leafcutter instead of rMATS"),
        (["featureCounts — Read Quantification", "DEXSeq: Exon Usage"],
         "variant testing exon-level usage differences with DEXSeq"),
        (["HISAT2 Alignment", "SUPPA2: Generate PSI + Diff Splice", "Splicing: MAJIQ-Style PSI Summary Plots"],
         "variant using SUPPA2 PSI quantification"),
    ])

flow("mirna", ["packdev/mirna"],
    "Small RNA-seq miRNA quantification and novel discovery",
    ["miRge3: Quantify miRNAs", "miRNA: Target Prediction Lookup"],
    [
        "Quantify miRNAs from serum small RNA-seq of cancer patients vs controls and look up targets of the top hits",
        "Profile miRNA expression in exosome preparations",
    ],
    variants=[
        (["miRDeep2: Identify Novel + Known", "miRNA: Target Prediction Lookup"],
         "variant that also discovers novel miRNAs with miRDeep2"),
    ])

flow("riboseq", ["packdev/riboseq"],
    "Ribo-seq translation analysis: QC and ORF calling",
    ["riboWaltz: P-site Offset + Periodicity QC", "Riboseq: Coverage/Metagene Plots", "RiboCode: ORF Calling"],
    [
        "You have ribosome profiling data from yeast stress timecourse; verify P-site periodicity then call translated ORFs including uORFs",
        "Quality-check Ribo-seq libraries and hunt for non-canonical translated reading frames",
    ])

# ===========================================================================
# SINGLE-CELL (scanpy + expansions + scvi + scvelo + celltypist + liana)
# ===========================================================================

flow("single-cell", ["sorcerylab/scanpy"],
    "Standard scRNA-seq clustering pipeline",
    ["Scanpy: Read Data", "Scanpy: QC Metrics", "Scanpy: Filter Cells & Genes", "Scanpy: Normalize Counts", "Scanpy: Highly Variable Genes", "Scanpy: Scale Genes", "Scanpy: PCA", "Scanpy: Neighbor Graph", "Scanpy: UMAP Embedding", "Scanpy: Cluster Cells (Leiden)", "Scanpy: Plot Embedding"],
    [
        "You have a 10x filtered matrix from PBMCs; perform the standard clustering workflow and visualize",
        "Process a fresh mouse brain single-cell experiment through basic clustering",
        "Analyze a public dataset's counts matrix: QC, cluster, visualize",
    ],
    variants=[
        (["Scanpy: Read Data", "Scanpy: QC Metrics", "Scanpy: Plot QC", "Scanpy: Filter Cells & Genes", "Scanpy: Normalize Counts", "Scanpy: Highly Variable Genes", "Scanpy: PCA", "Scanpy: Neighbor Graph", "Scanpy: UMAP Embedding", "Scanpy: Cluster Cells (Leiden)", "Scanpy: Rank Marker Genes", "Scanpy: Plot Markers"],
         "extended variant with QC plots and marker-gene identification"),
    ])

flow("single-cell", ["sorcerylab/scanpy", "packdev/scanpy-expansion"],
    "Clustering with doublet detection and batch correction",
    ["Scanpy: Read Data", "Scanpy: Doublet Detection (Scrublet)", "Scanpy: Filter Cells & Genes", "Scanpy: Normalize Counts", "Scanpy: Highly Variable Genes", "Scanpy: PCA", "Scanpy: Harmony Batch Correction", "Scanpy: Neighbor Graph", "Scanpy: UMAP Embedding", "Scanpy: Cluster Cells (Leiden)"],
    [
        "You pooled 4 patient samples in one 10x run and expect doublets plus batch effects; produce a clean integrated embedding",
        "Two experimental batches of the same tissue need joint analysis; correct batch and cluster",
    ],
    variants=[
        (["Scanpy: Read Data", "Scanpy: Doublet Detection (Scrublet)", "Scanpy: Filter Cells & Genes", "Scanpy: Normalize Counts", "Scanpy: Highly Variable Genes", "Scanpy: PCA", "Scanpy: BBKNN Batch Correction", "Scanpy: UMAP Embedding", "Scanpy: Cluster Cells (Leiden)"],
         "variant using BBKNN graph-level correction instead of Harmony"),
    ])

flow("single-cell", ["sorcerylab/scanpy", "packdev/celltypist"],
    "Automated cell type annotation of clusters",
    ["Scanpy: Read Data", "Scanpy: Normalize Counts", "Scanpy: Cluster Cells (Leiden)", "CellTypist: Annotate", "Scanpy: Plot Embedding"],
    [
        "You clustered PBMC data; annotate immune cell types automatically with CellTypist reference models",
        "Annotate a lung single-cell dataset and compare two annotation models",
    ],
    variants=[
        (["Scanpy: Read Data", "Scanpy: Normalize Counts", "Scanpy: Cluster Cells (Leiden)", "CellTypist: Annotate", "CellTypist: Compare"],
         "variant comparing multiple CellTypist models for annotation confidence"),
    ])

flow("single-cell", ["packdev/scvi-tools"],
    "scVI deep generative analysis of single-cell data",
    ["scVI: Setup AnnData", "scVI: Train Model", "scVI: Differential Expression"],
    [
        "Use scVI's probabilistic model for batch-aware differential expression between conditions in your single-cell data",
        "Train scVI on a large atlas dataset for latent representation",
    ],
    variants=[
        (["scVI: Setup AnnData", "scVI: Train Model", "scVI/scANVI: Label Transfer", "scVI: Model Save/Load + Convert"],
         "variant training scANVI for reference-based label transfer to a query dataset"),
    ])

flow("single-cell", ["packdev/scvelo", "sorcerylab/scanpy"],
    "RNA velocity analysis of a differentiating system",
    ["scVelo: Preprocess / Moments", "scVelo: Recover Dynamics + Velocity", "scVelo: Velocity Graph + Embedding Stream", "scVelo: Latent Time"],
    [
        "You have spliced/unspliced counts from a hematopoiesis timecourse; compute RNA velocity and latent time to infer differentiation direction",
        "Analyze velocity in a neurogenesis dataset to confirm progenitor-to-neuron trajectories",
    ],
    variants=[
        (["Scanpy: Read Data", "Scanpy: Neighbor Graph", "scVelo: Preprocess / Moments", "scVelo: Recover Dynamics + Velocity", "scVelo: Velocity Graph + Embedding Stream"],
         "variant integrated into an existing scanpy embedding"),
    ])

flow("single-cell", ["sorcerylab/scanpy"],
    "Trajectory inference with PAGA",
    ["Scanpy: Read Data", "Scanpy: Normalize Counts", "Scanpy: Neighbor Graph", "Scanpy: Cluster Cells (Leiden)", "Scanpy: PAGA Trajectory", "Scanpy: Diffusion Map"],
    [
        "Map the branching trajectory of T-cell differentiation in your dataset with PAGA",
        "You expect a continuum rather than discrete clusters; use diffusion maps and PAGA",
    ])

flow("single-cell", ["packdev/liana", "sorcerylab/scanpy"],
    "Cell-cell communication inference from scRNA-seq",
    ["Scanpy: Read Data", "Scanpy: Cluster Cells (Leiden)", "CellPhoneDB: Statistical Analysis", "LIANA: Rank Interactions", "LIANA: Summary Plot"],
    [
        "Infer ligand-receptor interactions between immune and stromal compartments in tumor microenvironment data",
        "Which cell types talk to each other in your fibrosis model? Rank interactions and summarize",
    ])

flow("single-cell", ["sorcerylab/scanpy", "packdev/scanpy-expansion"],
    "Compositional analysis across conditions",
    ["Scanpy: Read Data", "Scanpy: Cluster Cells (Leiden)", "Scanpy: Pseudobulk Aggregation", "Scanpy: Composition Analysis"],
    [
        "Test whether cell-type proportions shift between disease and control samples (compositional analysis, not just DE)",
        "You have 8 donors per group; use pseudobulk for rigorous differential expression",
    ])

# --- scATAC ---
flow("scatac", ["packdev/scatac"],
    "scATAC-seq processing: QC, LSI, clustering",
    ["scATAC: Fragment QC + Count Matrix", "scATAC: TF-IDF Transform", "scATAC: LSI Reduction", "scATAC: Coverage Plots"],
    [
        "Process a 10x scATAC fragment file: QC the fragments, build the count matrix, reduce with LSI and inspect coverage",
        "You have a new scATAC dataset of brain tissue; produce the standard dimensionality-reduced representation",
    ],
    variants=[
        (["scATAC: Fragment QC + Count Matrix", "scATAC: TF-IDF Transform", "scATAC: LSI Reduction", "scATAC: Gene Activity Scores", "scATAC: Integration-Ready Export"],
         "extended variant computing gene activity scores for later integration with scRNA-seq"),
        (["scATAC: Fragment QC + Count Matrix", "scATAC: TF-IDF Transform", "scATAC: LSI Reduction", "scATAC: Per-Cluster MACS3 Peak Calling", "scATAC: Motif Deviations"],
         "variant going deeper: per-cluster peaks then TF motif deviation analysis"),
    ])

# ===========================================================================
# EPIGENOMICS: ChIP-seq, ATAC bulk, deepTools, HOMER
# ===========================================================================

flow("chipseq", ["sorcerylab/chipseq"],
    "Full ChIP-seq pipeline: align, peak-call, QC, annotate",
    ["ChIP-seq: FastQC Quality Control", "ChIP-seq: fastp Trimming", "ChIP-seq: Bowtie2 Alignment", "ChIP-seq: Filter BAM (Dedup + MAPQ)", "ChIP-seq: MACS3 Peak Calling", "ChIP-seq: FRiP QC (Reads in Peaks)", "ChIP-seq: Peak Annotation (nearest gene)", "ChIP-seq: bigWig Signal Track (bamCoverage)"],
    [
        "You have H3K27ac ChIP-seq from treated vs control cells; run the full pipeline and annotate peaks to genes",
        "Process a transcription factor ChIP-seq experiment end-to-end with quality control at each step",
    ],
    variants=[
        (["ChIP-seq: FastQC Quality Control", "ChIP-seq: Bowtie2 Alignment", "ChIP-seq: Filter BAM (Dedup + MAPQ)", "ChIP-seq: Blacklist Filter", "ChIP-seq: MACS3 Peak Calling", "ChIP-seq: FRiP QC (Reads in Peaks)", "ChIP-seq: Peak Annotation (nearest gene)"],
         "variant including blacklisted-region filtering for hg38"),
        (["ChIP-seq: Bowtie2 Alignment", "ChIP-seq: Filter BAM (Dedup + MAPQ)", "ChIP-seq: MACS3 Peak Calling", "ChIP-seq: Motif Discovery (MEME)", "ChIP-seq: TSS Metaplot (computeMatrix + plotProfile)"],
         "variant focused on downstream: motif discovery in peaks plus TSS metaplot"),
    ])

flow("chipseq", ["sorcerylab/chipseq"],
    "ChIP-seq replicate QC and differential binding",
    ["ChIP-seq: Bowtie2 Alignment", "ChIP-seq: MACS3 Peak Calling", "ChIP-seq: Replicate QC (Overlap + Correlation)", "ChIP-seq: Differential Binding (MACS3 bdgdiff)"],
    [
        "You have duplicate ChIP-seq experiments per condition; check reproducibility then call differential binding",
        "Two treatment timepoints of the same TF: verify replicate quality before differential analysis",
    ])

flow("epigenomics", ["packdev/homer", "sorcerylab/chipseq"],
    "HOMER motif enrichment on peak sets",
    ["HOMER: Prepare Peak Input", "HOMER: findMotifsGenome", "HOMER: annotatePeaks"],
    [
        "You have a BED file of ATAC-seq peaks; find enriched transcription factor motifs and annotate genomic context",
        "Motif analysis of ChIP-seq peaks from your factor of interest",
    ],
    variants=[
        (["HOMER: makeTagDirectory/makeUCSCfile", "HOMER: annotatePeaks", "HOMER: findMotifsGenome"],
         "variant starting from tag directories rather than prepared peaks"),
    ])

flow("epigenomics", ["packdev/deeptools"],
    "Signal comparison and visualization across regions with deepTools",
    ["deepTools: Compute Matrix", "deepTools: Plot Heatmap / Profile"],
    [
        "Plot ChIP-seq signal heatmaps centered on TSS for three different histone marks",
        "Compare ATAC signal at enhancers vs promoters across conditions",
    ],
    variants=[
        (["deepTools: Replicate PCA + Correlation", "deepTools: Plot Fingerprint"],
         "variant focused on replicate-level QC: PCA/correlation plus fingerprint plots"),
        (["deepTools: Bam Coverage / Compare", "deepTools: Compute Matrix", "deepTools: Plot Heatmap / Profile"],
         "variant starting from BAM coverage normalization"),
    ])

flow("methylation", ["packdev/methylation"],
    "Bisulfite sequencing: align, extract, call DMRs",
    ["Bismark: Bisulfite Align", "Bismark: Methylation Extractor", "Methylation: Ingest Bismark Coverage", "Methylation: DMP/DMR Calling"],
    [
        "WGBS data from tumor/normal pairs: align, extract methylation, find differentially methylated regions",
        "RRBS experiment comparing young vs aged tissue: full pipeline to DMRs",
    ],
    variants=[
        (["Methylation: QC + Probe Filter", "Methylation: Beta/M Value Computation", "Methylation: DMP/DMR Calling", "Methylation: Cell-Type Deconvolution"],
         "variant for array-based (EPIC/450k) data instead of bisulfite sequencing: QC, beta values, DMPs, deconvolution"),
    ])

# ===========================================================================
# WGS / VARIANT CALLING
# ===========================================================================

flow("wgs", ["sorcerylab/WGS", "sorcerylab/genomics-utils"],
    "Germline variant calling pipeline (GATK-style)",
    ["WGS: Prepare Reference Genome", "WGS: fastp Trimming", "WGS: BWA-MEM Alignment", "samtools: Sort BAM/SAM", "WGS: Mark Duplicates", "WGS: Base Quality Recalibration (BQSR)", "WGS: Germline Variant Calling (HaplotypeCaller)", "WGS: VCF Stats (bcftools)"],
    [
        "You have WGS of a patient with suspected rare disease; produce a filtered germline variant callset",
        "Process a trios exome (child + parents) through germline calling for de novo variant analysis",
    ],
    variants=[
        (["WGS: Prepare Reference Genome", "WGS: BWA-MEM Alignment", "samtools: Sort BAM/SAM", "WGS: Mark Duplicates", "WGS: Germline Variant Calling (HaplotypeCaller)", "WGS: Joint Genotyping (CombineGVCFs + GenotypeGVCFs)", "WGS: VCF Stats (bcftools)"],
         "cohort variant: joint genotyping of 30 samples after per-sample GVCF calling"),
    ])

flow("wgs", ["sorcerylab/WGS"],
    "Somatic tumor-normal variant calling",
    ["WGS: BWA-MEM Alignment", "WGS: Mark Duplicates", "WGS: Somatic Variant Calling (Mutect2)", "WGS: Learn Read Orientation Model", "WGS: Filter Somatic Variants (FilterMutectCalls)", "WGS: Somatic Annotation (Funcotator)"],
    [
        "You have matched tumor/normal exomes from a melanoma patient; call and annotate somatic mutations",
        "Somatic variant calling on a lung tumor with panel of normals available",
    ],
    variants=[
        (["WGS: BWA-MEM Alignment", "WGS: Mark Duplicates", "WGS: Build Panel of Normals (bcftools)", "WGS: Somatic Variant Calling (Mutect2)", "WGS: Estimate Cross-Sample Contamination", "WGS: Filter Somatic Variants (FilterMutectCalls)", "WGS: Somatic Annotation (Funcotator)"],
         "extended variant including contamination estimation and a panel of normals"),
    ])

flow("wgs", ["sorcerylab/WGS"],
    "CNV and SV analysis from WGS",
    ["WGS: BWA-MEM Alignment", "WGS: CNV Calling (CNVkit)"],
    [
        "Detect copy number alterations in a tumor exome using the matched normal as reference",
        "You suspect a large deletion in your patient's genome; run CNV analysis",
    ],
    variants=[
        (["WGS: BWA-MEM Alignment", "WGS: SV Calling (Delly)"],
         "variant for structural variants (Delly) instead of copy number"),
        (["WGS: BWA-MEM Alignment", "WGS: SV Calling (Delly)", "WGS: CNV Calling (CNVkit)", "WGS: Annotate Variants (snpEff)"],
         "comprehensive variant combining SV and CNV detection with annotation"),
    ])

flow("wgs", ["sorcerylab/WGS"],
    "Alignment QC assessment",
    ["WGS: FastQC Quality Control", "WGS: BWA-MEM Alignment", "WGS: Collect Alignment & Insert Size Metrics", "WGS: Coverage QC (mosdepth + Qualimap)"],
    [
        "Before variant calling, verify your 30x WGS sample meets coverage and insert-size expectations",
        "A sample shows odd downstream results; audit alignment quality metrics",
    ])

flow("variant-annotation", ["packdev/vep", "sorcerylab/genomics-utils"],
    "Variant annotation and prioritization",
    ["VEP: Annotate VCF", "VEP: Parse Annotation", "bcftools: Query (VCF to TSV)"],
    [
        "Annotate your filtered germline VCF with VEP consequences and export a table for manual review",
        "You have candidate variants from a rare disease case; annotate and tabulate impact predictions",
    ],
    variants=[
        (["SnpEff: Annotate", "Annotation: Merge/Match Transcripts"],
         "variant using SnpEff instead of VEP"),
        (["VEP: Annotate VCF", "VEP: Parse Annotation", "ClinVar — Search By Gene"],
         "variant cross-referencing annotated variants with ClinVar pathogenicity", ["sorcerylab/bio-databases"]),
    ])

flow("pgx", ["packdev/pgx", "packdev/clinpgx"],
    "Pharmacogenomics: star-allele calling and drug recommendations",
    ["PGx: Star-Allele Calling", "PGx: Phenotype Translation", "PGx: CPIC Recommendation Lookup"],
    [
        "Call CYP2D6 and CYP2C19 star alleles from patient genotype data and retrieve CPIC dosing recommendations",
        "A patient is a poor metabolizer candidate; translate diplotypes to phenotypes and check recommendations for their medications",
    ],
    variants=[
        (["ClinPGx: Allele Definitions", "ClinPGx: Gene-Drug Lookup", "ClinPGx: Recommendation"],
         "variant using ClinPGx lookup tables directly"),
    ])

# ===========================================================================
# GWAS / POPULATION GENETICS
# ===========================================================================

flow("gwas", ["packdev/plink2"],
    "GWAS quality control and association testing",
    ["PLINK2: Import/Convert", "PLINK2: QC Filter", "PLINK2: Kinship/Relatedness", "PLINK2: PCA", "PLINK2: Association (GLM)", "PLINK2: Parse/Tabulate"],
    [
        "You have genotypes for 2,000 cases and 3,000 controls; run QC, check relatedness/ancestry, and test association",
        "A quantitative trait (BMI) measured in a cohort: full GWAS pipeline with population structure control",
    ],
    variants=[
        (["PLINK2: Import/Convert", "PLINK2: QC Filter", "PLINK2: PCA", "PLINK2: Association (GLM)", "PLINK2: Clump/Prune", "PLINK2: Parse/Tabulate"],
         "variant adding clumping of significant hits into independent loci"),
    ])

flow("gwas", ["packdev/gwas-models"],
    "Biobank-scale association with mixed models",
    ["REGENIE: Step 1 (ridge/LOCO)", "REGENIE: Step 2 (association)"],
    [
        "Run a REGENIE two-step association for a binary phenotype in 50k biobank samples with related individuals",
        "You need proper control of population stratification at biobank scale; use whole-genome regression",
    ],
    variants=[
        (["SAIGE/BOLT-LMM: Association"],
         "variant using SAIGE/BOLT-LMM for case-control imbalance instead of REGENIE"),
    ])

flow("gwas", ["packdev/imputation", "packdev/plink2"],
    "Genotype imputation pipeline",
    ["Reference Panel: Download/Index", "Phasing: SHAPEIT5", "Imputation: Minimac4/Beagle", "Imputation: Info-Score QC"],
    [
        "Your array genotypes cover only 600k SNPs; phase and impute to a reference panel then filter poorly imputed variants",
        "Prepare imputed genotypes for a GWAS meta-analysis requiring harmonized variants",
    ],
    variants=[
        (["Reference Panel: Download/Index", "Phasing: SHAPEIT5", "Imputation: Minimac4/Beagle", "Imputation: Info-Score QC", "PLINK2: Association (GLM)"],
         "extended variant continuing directly into association testing"),
    ])

flow("gwas", ["packdev/prs"],
    "Polygenic risk score construction and evaluation",
    ["PRS: Build Posterior Weights", "PRS: Score Samples", "PRS: Evaluate/Normalize"],
    [
        "Build a PRS for coronary artery disease from published summary statistics and evaluate it in your validation cohort",
        "Score 500 patient samples for schizophrenia polygenic risk and check case-control separation",
    ])

flow("gwas", ["packdev/finemapping"],
    "Fine-mapping and colocalization of a GWAS locus",
    ["SuSiE: Fine-map Locus", "LocusZoom-Style Plot"],
    [
        "A GWAS hit on chromosome 6 spans 40 correlated variants; fine-map the credible set and visualize the locus",
        "Determine the likely causal variant at your top association signal",
    ],
    variants=[
        (["coloc: Colocalization", "LocusZoom-Style Plot"],
         "variant testing colocalization of the GWAS signal with eQTL data"),
        (["LDSC: Heritability", "LDSC: Genetic Correlation"],
         "different goal same pack: SNP heritability estimation and genetic correlation between two traits"),
    ])

# ===========================================================================
# METAGENOMICS / MICROBIOME / ASSEMBLY
# ===========================================================================

flow("metagenomics", ["packdev/metagenomics"],
    "Taxonomic profiling of shotgun metagenomes",
    ["FastQC: Run", "Kraken2: Classify", "Kraken: Parse Report", "Bracken: Abundance"],
    [
        "Profile the taxonomic composition of 12 gut microbiome shotgun samples",
        "You have stool samples from antibiotic-treated and control mice; quantify species-level abundances",
    ],
    variants=[
        (["FastQC: Run", "MetaPhlAn: Profile", "Metaphlan: Parse/Merge"],
         "same goal using MetaPhlAn marker-based profiling instead of Kraken/Bracken"),
        (["FastQC: Run", "Kraken2: Classify", "Bracken: Abundance", "MAG: Diversity Stats", "MAG: Compare Groups"],
         "extended variant continuing into alpha/beta diversity comparison between groups"),
    ])

flow("metagenomics", ["packdev/metagenomics"],
    "Functional profiling of metagenomes",
    ["HUMAnN: Pathways", "MAG: Compare Groups"],
    [
        "Beyond taxonomy: quantify metabolic pathway abundance in your gut metagenomes and compare disease vs control",
        "Functional potential comparison of soil microbiomes across land-use types",
    ])

flow("amplicon", ["packdev/amplicon"],
    "16S amplicon analysis: denoise, taxonomy, diversity",
    ["QIIME2: Import", "DADA2: Denoise (R)", "Taxonomy: Assign (sklearn)", "Taxa: Table Operations", "Diversity: Alpha", "Diversity: Beta", "Taxa: Barplot"],
    [
        "You have 16S V4 amplicon data from 48 gut samples; run the full DADA2-based pipeline to diversity analysis",
        "Analyze skin microbiome 16S data: ASV inference, taxonomy, alpha and beta diversity",
    ],
    variants=[
        (["QIIME2: Import", "DADA2: Denoise (R)", "Taxonomy: Assign (sklearn)", "Amplicon: Stats Report"],
         "short variant ending at a stats report before diversity analysis"),
    ])

flow("assembly", ["packdev/assembly"],
    "Short-read genome assembly with QC",
    ["SPAdes/metaSPAdes: Assemble Short Reads", "QUAST: Assembly QC"],
    [
        "Assemble a bacterial isolate genome from Illumina paired-end reads and assess quality",
        "You have 150x coverage short reads of a novel Bacillus; assemble and evaluate contiguity",
    ],
    variants=[
        (["MEGAHIT: Assemble Metagenome", "QUAST: Assembly QC"],
         "variant using MEGAHIT for a metagenomic sample instead of an isolate"),
        (["SPAdes/metaSPAdes: Assemble Short Reads", "Assembly: Polish with Pilon/Racon", "QUAST: Assembly QC"],
         "variant adding a polishing round before QC"),
    ])

flow("assembly", ["packdev/assembly"],
    "Long-read assembly and validation",
    ["Flye/Hifiasm: Assemble Long Reads", "Assembly: Read-Back Alignment", "QUAST: Assembly QC"],
    [
        "Assemble a bacterial genome from Oxford Nanopore reads and validate by mapping reads back",
        "HiFi reads of a yeast strain: assemble and QC",
    ],
    variants=[
        (["Flye/Hifiasm: Assemble Long Reads", "Assembly: Polish with Pilon/Racon", "Assembly: Read-Back Alignment", "QUAST: Assembly QC", "BUSCO: Assess Completeness"],
         "extended variant adding polishing and BUSCO completeness assessment", ["packdev/busco"]),
    ])

flow("annotation", ["packdev/annotation", "packdev/assembly"],
    "Genome annotation of a new assembly",
    ["Bakta: Annotate Genome", "GFF: Validate / Convert"],
    [
        "Annotate your newly assembled bacterial genome and validate the GFF for database submission",
        "You need consistent annotations for 10 assembled isolates",
    ],
    variants=[
        (["Prokka: Annotate Genome", "GFF: Validate / Convert"],
         "variant using Prokka instead of Bakta"),
    ])

flow("amr", ["packdev/amr", "packdev/assembly"],
    "Antimicrobial resistance screening of assemblies",
    ["AMRFinderPlus: Scan", "AMRFinderPlus: Parse Report"],
    [
        "Screen 20 clinical Klebsiella isolates for resistance genes and produce a summary matrix",
        "Does your assembled E. coli carry carbapenemase genes? Scan and parse the report",
    ],
    variants=[
        (["RGI: CARD Resistance Prediction", "RGI: Parse Results"],
         "variant using RGI/CARD instead of AMRFinderPlus"),
        (["AMRFinderPlus: Scan", "AMRFinderPlus: Parse Report", "RGI: CARD Resistance Prediction", "RGI: Parse Results"],
         "comprehensive variant cross-validating with both tools"),
    ])

flow("pangenome", ["packdev/pangenome"],
    "Pan-genome analysis of a bacterial species",
    ["Roary: Pan Genome", "Pangenome: Partition Analysis"],
    [
        "You have 30 annotated Streptococcus genomes; compute the pan-genome and analyze core vs accessory partition",
        "Compare gene content across 15 clinical isolates of the same species",
    ],
    variants=[
        (["Panaroo/PIRATE: Pan Genome", "Pangenome: Partition Analysis"],
         "variant using Panaroo (better with draft assemblies) instead of Roary"),
    ])

# ===========================================================================
# PHYLOGENETICS
# ===========================================================================

flow("phylogenetics", ["packdev/phylogenetics"],
    "Gene tree inference from homologous sequences",
    ["MAFFT: Align", "trimAl: Trim", "FastTree: Infer", "Tree: Render"],
    [
        "You collected ortholog sequences for a gene family across 40 species; align, trim, infer the tree, and visualize",
        "Build a phylogenetic tree of viral spike sequences from an outbreak investigation",
    ],
    variants=[
        (["MAFFT: Align", "ClipKIT: Trim", "IQ-TREE: Infer", "Tree: Render"],
         "variant using maximum-likelihood IQ-TREE (with model selection) instead of FastTree"),
        (["MAFFT: Align", "MSA: Stats", "trimAl: Trim", "IQ-TREE: Infer", "Tree: Root/Outgroup", "Tree: Render"],
         "extended variant adding alignment QC stats and outgroup rooting"),
    ])

flow("phylogenetics", ["packdev/phylogenetics"],
    "Multi-gene concatenated species tree",
    ["MAFFT: Align", "trimAl: Trim", "MSA: Concatenate", "IQ-TREE: Infer", "Tree: Render"],
    [
        "You have alignments of 12 housekeeping genes per species; concatenate and infer the species tree",
        "Resolve relationships among 25 fungal species using concatenated marker genes",
    ],
    variants=[
        (["MAFFT: Align", "trimAl: Trim", "MSA: Concatenate", "IQ-TREE: Infer", "Phylo: Species-Gene Reconcile Lite", "Tree: Render"],
         "variant adding gene-species tree reconciliation"),
    ])

flow("phylogenetics", ["packdev/phylogenetics"],
    "Tree comparison and distances",
    ["Tree: Distances", "Tree: Render"],
    [
        "Compare trees built from different marker genes — are they congruent?",
        "Quantify topological distance between your ML tree and a published tree",
    ])

# ===========================================================================
# HI-C / 3D GENOME
# ===========================================================================

flow("hi-c", ["sorcerylab/hic"],
    "Hi-C processing from reads to contact matrix",
    ["Hi-C: BWA Alignment + samtools", "Hi-C: pairtools parse + sort + dedup + select", "Hi-C: cooler contact matrix", "Hi-C: Insulation & TAD Boundaries"],
    [
        "You have Hi-C reads from human fibroblasts; process to a contact matrix and call TAD boundaries",
        "Generate a multi-resolution contact map for a mouse liver Hi-C experiment",
    ],
    variants=[
        (["Hi-C: BWA Alignment + samtools", "Hi-C: pairtools parse + sort + dedup + select", "Hi-C: cooler contact matrix", "Hi-C: Insulation & TAD Boundaries", "Hi-C: Visualize Insulation & Boundaries", "Call Dots (Focal Enrichment)", "Hi-C: Visualize Dots on Contact Map"],
         "extended variant with loop calling and visualization"),
    ])

flow("hi-c", ["packdev/juicer", "sorcerylab/hic"],
    "Juicer-based Hi-C loop calling",
    ["Juicer: Prepare Contact Pairs", "Juicer: Generate .hic", "HiCCUPS: Call Loops"],
    [
        "Use the Juicer ecosystem to build a .hic file and call significant chromatin loops",
        "You need Juicebox-compatible output for manual curation of loops",
    ],
    variants=[
        (["Juicer: Prepare Contact Pairs", "Juicer: Generate .hic", "HiCCUPS: Call Loops", "Juicebox: Export/Convert Matrix"],
         "variant adding matrix export for downstream analysis"),
    ])

flow("hi-c", ["packdev/hic-extras"],
    "Compartment and aggregate analysis of Hi-C",
    ["Hi-C X: Compartments/PC1", "Hi-C X: Saddle Plot"],
    [
        "Compute A/B compartment eigenvectors and visualize compartment strength with a saddle plot",
        "Compare compartmentalization between two cell types",
    ],
    variants=[
        (["Hi-C X: Expected and O/E", "Hi-C X: Pileup/APA"],
         "variant performing aggregate peak analysis at loop anchors"),
    ])

# ===========================================================================
# PROTEOMICS
# ===========================================================================

flow("proteomics", ["packdev/proteomics"],
    "Label-free proteomics: import, normalize, differential expression",
    ["Proteomics: ID-free Quant Convert", "Proteomics: Contaminant/Decoy Filter", "Proteomics: Normalize", "Proteomics: Impute", "Proteomics: DE (limma-style)", "Proteomics: Volcano"],
    [
        "You have MaxQuant output from 5 control and 5 treated samples; run full differential protein expression analysis",
        "LFQ proteomics comparing responder vs non-responder patient plasma",
    ],
    variants=[
        (["Proteomics: ID-free Quant Convert", "Proteomics: Contaminant/Decoy Filter", "Proteomics: QC Report", "Proteomics: Normalize", "Proteomics: Impute", "Proteomics: DE (limma-style)", "Proteomics: Volcano", "Proteomics: Write mzTab/Export"],
         "extended variant with QC report and standards-compliant export"),
        (["Proteomics: PSM/Peptide Rollup", "Proteomics: ID-free Quant Convert", "Proteomics: Normalize", "Proteomics: DE (limma-style)"],
         "variant starting from PSM-level data that must roll up to proteins"),
    ])

flow("proteomics", ["packdev/proteomics"],
    "Proteomics QC-only assessment",
    ["Proteomics: ID-free Quant Convert", "Proteomics: QC Report"],
    [
        "The core delivered proteomics data for 30 samples; audit quality before any analysis",
        "You suspect a batch effect in your proteomics run; generate the QC report",
    ])

# ===========================================================================
# METABOLOMICS
# ===========================================================================

flow("metabolomics", ["packdev/metabolomics"],
    "Untargeted metabolomics: feature detection to differential stats",
    ["pyOpenMS: Feature Detection", "Metabolomics: Import Feature Table", "Metabolomics: QC + Drift", "Metabolomics: Normalize", "Metabolomics: Differential Stats"],
    [
        "You have LC-MS raw files from plasma of exercised vs sedentary subjects; detect features, correct drift, find differential metabolites",
        "Untargeted metabolomics comparison of two yeast growth conditions",
    ],
    variants=[
        (["pyOpenMS: Feature Detection", "Metabolomics: Import Feature Table", "Metabolomics: QC + Drift", "Metabolomics: Normalize", "Metabolomics: Differential Stats", "matchms: Spectral Matching", "Metabolomics: MSI Annotation"],
         "extended variant annotating significant features by spectral matching"),
    ])

flow("metabolomics", ["packdev/metabolomics"],
    "Metabolite annotation by spectral matching",
    ["matchms: Spectral Matching", "Metabolomics: MSI Annotation"],
    [
        "Annotate unknown MS2 spectra from your feature table against reference libraries",
        "You have 50 significant unknown features; identify them by spectral similarity",
    ])

flow("flux", ["packdev/cobrapy"],
    "Constraint-based metabolic modeling with FBA",
    ["cobrapy: Load/Validate Model", "cobrapy: FBA"],
    [
        "Load the E. coli core model and predict growth rates across carbon sources",
        "Simulate metabolic flux redistribution after a gene knockout",
    ],
    variants=[
        (["cobrapy: Load/Validate Model", "cobrapy: Gene/Reaction Knockouts", "cobrapy: FBA"],
         "variant systematically testing knockout phenotypes"),
        (["cobrapy: Load/Validate Model", "cobrapy: FVA", "cobrapy: Sampling"],
         "variant using flux variability analysis and sampling for solution-space characterization"),
        (["cobrapy: Load/Validate Model", "cobrapy: Gapfill", "cobrapy: FBA"],
         "variant gap-filling a draft reconstruction before simulation"),
    ])

flow("flux", ["packdev/mfapy"],
    "13C metabolic flux analysis",
    ["mfapy: Model/Setup", "mfapy: Multistart Fit", "mfapy: Flux Profile Intervals"],
    [
        "Fit a 13C labeling model to your isotopomer data and estimate confidence intervals for fluxes",
        "Compare central carbon fluxes between wild-type and engineered strains using MFA",
    ])

# ===========================================================================
# SPATIAL TRANSCRIPTOMICS
# ===========================================================================

flow("spatial", ["packdev/squidpy"],
    "Spatial tissue analysis: graph, autocorrelation, neighborhoods",
    ["Squidpy: Build Spatial Graph", "Squidpy: Neighborhood Enrichment", "Squidpy: Spatial Plots"],
    [
        "You have Visium data of a tumor section; build the spatial graph and test which cell types co-localize",
        "Analyze spatial organization of immune infiltrate in a lymph node section",
    ],
    variants=[
        (["Squidpy: Build Spatial Graph", "Squidpy: Moran's I / Spatial Autocorrelation", "Squidpy: Spatial Plots"],
         "variant finding spatially variable genes via autocorrelation"),
        (["Squidpy: Build Spatial Graph", "Squidpy: Ligand-Receptor Analysis (ligrec)", "Squidpy: Spatial Plots"],
         "variant performing spatially-aware ligand-receptor analysis"),
        (["Squidpy: Build Spatial Graph", "Squidpy: Ripley's Statistics", "Squidpy: Co-occurrence Score", "Squidpy: Centrality Scores", "Squidpy: Spatial Plots"],
         "extended variant with multiple spatial statistics"),
    ])

flow("spatial", ["packdev/spatial-deconv"],
    "Spatial deconvolution with a single-cell reference",
    ["Cell2location: Train Reference", "Cell2location: Spatial Mapping"],
    [
        "You have matched scRNA-seq and Visium data; map cell-type abundances onto the tissue",
        "Deconvolve spatial spots in a brain section using your single-cell atlas reference",
    ],
    variants=[
        (["Tangram: Map Single Cells", "Tangram: Project Genes / Score"],
         "variant using Tangram instead of cell2location"),
    ])

flow("spatial", ["packdev/spatial-domains"],
    "Spatial domain identification",
    ["GraphST: Identify Domains"],
    [
        "Identify spatially coherent domains in your Visium brain section",
        "Segment tumor microenvironment regions from spatial transcriptomics",
    ],
    variants=[
        (["SpaGCN: Identify Domains"], "variant using SpaGCN"),
        (["UTAG: Segment Domains"], "variant using UTAG graph segmentation"),
    ])

# ===========================================================================
# CRISPR SCREENS
# ===========================================================================

flow("crispr", ["packdev/crispr"],
    "CRISPR screen analysis: count to hit calling",
    ["MAGeCK: Count", "MAGeCK: Test (RRA)", "Screen: Hit Calling", "Screen: QC Report"],
    [
        "You have sequencing from a genome-wide knockout screen (control vs drug-treated); count guides, test enrichment, call hits",
        "Analyze a dropout viability screen in a cancer cell line",
    ],
    variants=[
        (["MAGeCK: Count", "MAGeCK: MLE", "Screen: Hit Calling"],
         "variant using MAGeCK-MLE for multi-condition design instead of RRA"),
        (["MAGeCK: Count", "MAGeCK: Test (RRA)", "MAGeCK: Parse Summaries", "Screen: Hit Calling", "Screen: QC Report"],
         "variant with explicit summary parsing"),
    ])

flow("crispr", ["packdev/offtarget"],
    "Guide RNA off-target assessment",
    ["Cas-OFFinder: Enumerate", "Off-target: CFD Scoring", "Off-target: Annotate"],
    [
        "You designed 6 gRNAs against your target gene; enumerate and score potential off-targets before ordering",
        "Assess off-target risk for a therapeutic guide candidate in the human genome",
    ])

# ===========================================================================
# CYTOMETRY
# ===========================================================================

flow("cytometry", ["packdev/cytometry"],
    "Flow cytometry analysis: compensate, transform, gate",
    ["FCS: Parse + Inventory", "FCS: Compensation", "FCS: Transform", "Gating: Automated", "Gating: Population Statistics"],
    [
        "You have 20 FCS files from an immunophenotyping experiment; compensate, transform, gate populations, and export statistics",
        "Analyze T-cell subset frequencies across patient samples",
    ],
    variants=[
        (["FCS: Parse + Inventory", "FCS: Compensation", "FCS: Transform", "Gating: Manual Gates", "Gating: Population Statistics"],
         "variant with manual gate definitions instead of automated"),
        (["FlowJo: Workspace Import", "Gating: Population Statistics", "FCS: Concatenate/Export"],
         "variant importing existing FlowJo gates and exporting concatenated data"),
    ])

# ===========================================================================
# NEUROPHYSIOLOGY / SIGNALS
# ===========================================================================

flow("neuro", ["packdev/spikeinterface"],
    "Spike sorting pipeline for extracellular recordings",
    ["SI: Read Recording", "SI: Preprocess", "SI: Run Sorter", "SI: Quality Metrics", "SI: Export Phy"],
    [
        "You have a Neuropixels recording from mouse cortex; preprocess, spike-sort, compute quality metrics, export for manual curation",
        "Process a tetrode recording of hippocampal place cells",
    ],
    variants=[
        (["SI: Read Recording", "SI: Detect/Estimate Drift", "SI: Correct Motion", "SI: Preprocess", "SI: Run Sorter", "SI: Quality Metrics", "SI: Export Phy"],
         "variant with motion correction for long recordings with drift"),
        (["SI: Read Recording", "SI: Preprocess", "SI: Run Sorter", "SI: Compare Sorters"],
         "variant comparing multiple spike sorters for validation"),
        (["SI: Read Recording", "SI: Preprocess", "SI: Run Sorter", "SI: SortingAnalyzer", "SI: Quality Metrics", "SI: Curate", "SI: Export Phy"],
         "extended variant including automated curation"),
    ])

flow("neuro", ["packdev/neurokit"],
    "Physiological signal processing (ECG/EDA/respiration)",
    ["NeuroKit: Process Signal", "NeuroKit: Analyze Features"],
    [
        "Analyze heart-rate variability from ECG recorded during a stress experiment",
        "Process EDA signals from a psychophysiology study and extract skin-conductance responses",
    ],
    variants=[
        (["NeuroKit: Process Signal", "NeuroKit: Peak QC Overlay", "NeuroKit: Analyze Features"],
         "variant adding visual peak-detection QC"),
    ])

# ===========================================================================
# IMAGING
# ===========================================================================

flow("bioimage", ["packdev/bioimage"],
    "Cell segmentation and measurement",
    ["Image: Preprocess", "Cellpose: Segment", "Image: Measure (regionprops)"],
    [
        "Segment nuclei in fluorescence microscopy images and measure size/intensity distributions per field",
        "Quantify cell morphology in a drug-treated vs control imaging experiment",
    ],
    variants=[
        (["Image: Preprocess", "Cellpose: Batch + QC Overlay", "Image: Measure (regionprops)"],
         "variant for batch processing many images with QC overlays"),
        (["Image: Preprocess", "Trackpy: Locate + Link", "Image: Measure (regionprops)"],
         "variant for particle tracking in time-lapse data instead of segmentation"),
    ])

flow("bioimage", ["packdev/bioimage"],
    "Whole-slide image tiling and tissue detection",
    ["WSI: Tissue Detect + Tile", "Image: Preprocess"],
    [
        "Tile a histopathology whole-slide image into patches, keeping only tissue regions, for downstream ML",
        "Preprocess tumor slides for a deep-learning classifier",
    ])

# ===========================================================================
# RNA STRUCTURE
# ===========================================================================

flow("rna-structure", ["packdev/rnastructure"],
    "RNA secondary structure prediction and analysis",
    ["ViennaRNA: RNAfold", "Structure: BP/Shape Reactivity Plots"],
    [
        "Predict secondary structures of 20 designed RNA aptamers and compare",
        "Fold a viral RNA element and visualize base-pairing probabilities",
    ],
    variants=[
        (["RNA Framework: rf-count", "RNA Framework: rf-norm + rf-fold", "Structure: BP/Shape Reactivity Plots"],
         "variant incorporating SHAPE reactivity data into folding"),
        (["ViennaRNA: RNAplfold / Accessibility"],
         "variant computing local accessibility instead of global folding"),
    ])

# ===========================================================================
# KINETICS / STATS / SURVIVAL
# ===========================================================================

flow("enzyme-kinetics", ["packdev/kinetics"],
    "Enzyme kinetics fitting",
    ["Kinetics: Michaelis-Menten Fit"],
    [
        "Fit Michaelis-Menten parameters from initial-rate measurements across substrate concentrations",
        "You measured reaction velocities at 8 substrate concentrations in triplicate; extract Km and Vmax",
    ],
    variants=[
        (["Kinetics: Inhibition Model Fit"],
         "variant fitting competitive inhibition Ki from dose-response"),
        (["Kinetics: Timecourse Simulation"],
         "variant simulating full timecourses from fitted parameters"),
    ])

flow("statistics", ["packdev/power-design"],
    "Statistical power analysis for experiment design",
    ["Power: Simulation"],
    [
        "How many mice per group do you need to detect a 30% reduction in tumor volume with 80% power?",
        "Design the sample size for an RNA-seq experiment expecting 2-fold changes",
    ],
    variants=[
        (["Power: Closed-Form"], "variant using closed-form power calculation for a two-sample test"),
        (["Power: Sensitivity Curve"], "variant generating a sensitivity curve across effect sizes"),
        (["Power: MDE for Completed"], "variant computing the minimum detectable effect of an already-completed experiment"),
    ])

flow("survival", ["packdev/survival-stats"],
    "Survival analysis of patient cohorts",
    ["Survival: KM Fit + Plot", "Survival: Log-Rank Test"],
    [
        "Compare survival curves between treatment arms in your clinical cohort and test significance",
        "Plot Kaplan-Meier curves stratified by biomarker expression",
    ],
    variants=[
        (["Survival: Cox PH", "Survival: C-Index/Calibration"],
         "variant fitting multivariable Cox proportional hazards and evaluating calibration"),
        (["Survival: Penalized Cox", "Survival: C-Index/Calibration"],
         "variant using penalized Cox for high-dimensional molecular covariates"),
    ])

# ===========================================================================
# NETWORKS / KNOWLEDGE
# ===========================================================================

flow("network", ["packdev/network-analysis"],
    "Network construction and analysis from interaction data",
    ["Network: Build from Edges", "Network: Centrality Suite", "Network: Community Detection", "Network: Export/Visualize"],
    [
        "Build a protein interaction network from your hit list, find hubs and communities",
        "Analyze the topology of a gene co-expression network",
    ],
    variants=[
        (["Network: Build from Edges", "Network: Neighborhood/Paths", "Network: Export/Visualize"],
         "variant exploring paths and neighborhoods around specific nodes"),
    ])

flow("network", ["packdev/string-ppi", "sorcerylab/bio-databases"],
    "STRING interaction network of a gene set",
    ["STRING — Get Interactions", "STRING: PPI Enrichment"],
    [
        "You have 50 genes upregulated in your screen; fetch STRING interactions and test network enrichment",
        "Is your hit list more interconnected than chance? Check with STRING",
    ],
    variants=[
        (["STRING: Network Evidence Fetch", "STRING: Channel Score Table", "STRING: PPI Enrichment"],
         "variant examining evidence channels behind interactions"),
    ])

flow("network", ["packdev/primekg"],
    "Knowledge-graph drug repurposing analysis",
    ["PrimeKG: Load/Query", "PrimeKG: Neighborhood Paths"],
    [
        "Use the PrimeKG knowledge graph to find drugs mechanistically close to your disease genes",
        "Explore paths connecting a drug target to a disease phenotype",
    ],
    variants=[
        (["PrimeKG: Contraindication Check"],
         "variant checking contraindications for a proposed drug combination"),
    ])

flow("grn", ["packdev/arboreto"],
    "Gene regulatory network inference",
    ["Arboreto: GENIE3 Infer GRN", "Network: Community Detection"],
    [
        "Infer a gene regulatory network from your bulk expression matrix and analyze its modules",
        "Reconstruct TF-target relationships in your single-cell dataset",
    ],
    variants=[
        (["Arboreto: GRNBoost2 Infer GRN", "Network: Centrality Suite"],
         "variant using GRNBoost2 and centrality analysis of key regulators"),
    ])

# ===========================================================================
# CROSS-PACK INTEGRATION — multi-domain real-world projects
# (these teach the model how domains chain together)
# ===========================================================================

flow("cross:drug-discovery", ["sorcerylab/bio-databases", "sorcerylab/docking", "sorcerylab/rdkit"],
    "Target-to-hit pipeline: database lookup to docking",
    ["ChEMBL — Get Target", "ChEMBL — Get Activities For Target", "Read Molecule File", "Standardize Molecule", "PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Vina: Batch Docking", "Docking: Parse Vina Results"],
    [
        "Pull known CDK9 inhibitors from ChEMBL, standardize them, dock against the target structure, compare predicted vs measured activity",
        "You want benchmarking data: fetch actives for your target from ChEMBL and run a self-docking validation",
    ],
    variants=[
        (["ChEMBL — Get Target", "ChEMBL — Get Activities For Target", "Read Molecule File", "Generate Fingerprint", "Cluster Molecules", "PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Vina: Batch Docking", "Docking: Parse Vina Results", "ProLIF: Interaction Fingerprints"],
         "extended variant clustering actives first and analyzing interactions of docked representatives"),
    ])

flow("cross:drug-discovery", ["sorcerylab/bio-databases", "sorcerylab/rdkit", "sorcerylab/admet"],
    "Literature compound procurement-to-profile pipeline",
    ["PubChem — Search By Name", "PubChem — Get Compound", "SMILES to Molecule", "Standardize Molecule", "Calculate Descriptors", "ADMET: Predict", "ADMET: Screen & Flag"],
    [
        "You found 15 candidate repurposing drugs in a paper; pull their structures from PubChem and profile developability",
        "Gather structures for a panel of natural products mentioned in a review and triage them computationally",
    ])

flow("cross:drug-discovery", ["sorcerylab/rdkit", "sorcerylab/docking", "packdev/admet-extras", "sorcerylab/qsar"],
    "Complete virtual screening cascade",
    ["Read Molecule File", "Standardize Molecule", "Screen Filter Catalogs", "PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Vina: Batch Docking", "Docking: Parse Vina Results", "ADMET X: Batch Screen", "QSAR: Train Model"],
    [
        "Full cascade: filter 5,000 compounds, dock survivors, ADMET-profile the top 100, and build a QSAR model from docking scores to speed future rounds",
        "You are running a real hit-finding campaign end to end; chain the filtering, docking, and developability stages",
    ])

flow("cross:genomics", ["sorcerylab/rna-seq", "sorcerylab/bio-databases"],
    "DE genes to pathway interpretation via public databases",
    ["DESeq2 — Differential Expression", "Enrichr — Enrich", "STRING — Get Interactions", "STRING — Get Functional Enrichment"],
    [
        "You finished differential expression; interpret the upregulated genes with enrichment analysis and interaction networks",
        "Characterize your knockout signature: what pathways and complexes do the DE genes form?",
    ],
    variants=[
        (["DESeq2 — Differential Expression", "RNA-seq: Pathway Enrichment (gseapy)", "Reactome — Analyze"],
         "variant using gseapy plus Reactome for pathway-level interpretation"),
    ])

flow("cross:genomics", ["sorcerylab/WGS", "sorcerylab/bio-databases"],
    "Variant-to-clinical-interpretation pipeline",
    ["WGS: VCF Stats (bcftools)", "bcftools: Query (VCF to TSV)", "ClinVar — Search Variants", "gnomAD — Search Variant", "HGNC — Fetch By Symbol"],
    [
        "You have candidate rare variants from a patient; cross-reference ClinVar pathogenicity and gnomAD frequencies",
        "Prioritize variants in a rare disease case by population frequency and clinical significance",
    ])

flow("cross:multiomics", ["sorcerylab/scanpy", "packdev/scatac", "packdev/scvi-tools"],
    "Multiome integration: scRNA + scATAC joint analysis",
    ["scATAC: Fragment QC + Count Matrix", "scATAC: TF-IDF Transform", "scATAC: LSI Reduction", "scATAC: Gene Activity Scores", "MultiVI: Setup + Train", "scATAC: Integration-Ready Export"],
    [
        "You have paired multiome data (RNA+ATAC per cell); process the ATAC side and integrate with MultiVI",
        "Integrate unpaired scRNA-seq and scATAC-seq of the same tissue into a joint representation",
    ])

flow("cross:multiomics", ["sorcerylab/rna-seq", "packdev/proteomics"],
    "RNA-protein concordance analysis",
    ["DESeq2 — Differential Expression", "Proteomics: DE (limma-style)", "Table: Join / Merge"],
    [
        "You measured matched transcriptomics and proteomics on the same samples; compare which changes concord and which are protein-specific",
        "Join mRNA and protein fold-changes to find post-transcriptional regulation candidates",
    ], )

flow("cross:multiomics", ["packdev/methylation", "sorcerylab/rna-seq"],
    "Methylation-expression integration",
    ["Methylation: DMP/DMR Calling", "DESeq2 — Differential Expression", "Table: Join / Merge"],
    [
        "Test whether promoter methylation differences explain expression differences in your tumor cohort",
        "Integrate DMRs with DE genes: find epigenetically silenced candidates",
    ])

flow("cross:systems", ["sorcerylab/bio-databases", "packdev/network-analysis", "sorcerylab/rna-seq"],
    "Network medicine analysis of disease genes",
    ["OpenTargets — Get Associations", "Network: Build from Edges", "Network: Centrality Suite", "Network: Community Detection"],
    [
        "Pull disease-associated genes from OpenTargets, build the interaction network, and identify central disease modules",
        "Which network communities do your disease candidates form and who are the hub regulators?",
    ])

flow("cross:drug-discovery", ["sorcerylab/bio-databases", "packdev/literature"],
    "Evidence gathering for a target validation report",
    ["OpenTargets — Search Targets", "OpenTargets — Get Associations", "PubMed — Search", "PubMed — Fetch Details"],
    [
        "You are evaluating a novel drug target; gather genetic evidence from OpenTargets and supporting publications",
        "Build the evidence dossier for a target: associations plus recent literature",
    ],
    variants=[
        (["OpenTargets — Search Targets", "EuropePMC: Search + Fetch", "PubMed: Parse efetch XML", "Literature: Dedup/Funnel"],
         "variant using EuropePMC with deduplication"),
    ])

flow("cross:literature", ["packdev/literature"],
    "Systematic literature search and dedup funnel",
    ["PubMed: Search + Fetch", "EuropePMC: Search + Fetch", "Literature: Dedup/Funnel", "Unpaywall: Legal Full-Text"],
    [
        "Systematic review start: search two databases for CRISPR delivery methods papers, deduplicate, locate legal full texts",
        "Gather all publications on your drug target since 2020 and resolve open-access versions",
    ],
    variants=[
        (["OpenAlex: Search/Works", "Crossref: Resolve DOI", "Literature: Dedup/Funnel"],
         "variant using OpenAlex/Crossref metadata instead of PubMed"),
    ])

flow("cross:genomics", ["sorcerylab/chipseq", "sorcerylab/bio-databases", "sorcerylab/rna-seq"],
    "ChIP-seq + RNA-seq integration for target gene validation",
    ["ChIP-seq: MACS3 Peak Calling", "ChIP-seq: Peak Annotation (nearest gene)", "DESeq2 — Differential Expression", "Table: Join / Merge"],
    [
        "Validate direct transcriptional targets of your factor: intersect ChIP-seq peak-nearest genes with knockout DE genes",
        "Your TF ChIP and knockout RNA-seq are done; find genes both bound and regulated",
    ],
    variants=[
        (["ChIP-seq: MACS3 Peak Calling", "ChIP-seq: Peak Annotation (nearest gene)", "DESeq2 — Differential Expression", "Table: Join / Merge", "Enrichr — Enrich"],
         "extended variant adding enrichment analysis of the validated direct targets"),
    ])

flow("cross:genomics", ["sorcerylab/chipseq", "packdev/homer"],
    "Peak-motif-target regulatory chain",
    ["ChIP-seq: MACS3 Peak Calling", "HOMER: findMotifsGenome", "JASPAR — Search Matrices", "JASPAR — Get Matrix"],
    [
        "Call peaks, discover enriched motifs, and pull the matching JASPAR matrices for the implicated transcription factors",
        "Which TF motifs drive your ATAC peaks? Retrieve the motif models for follow-up",
    ])

flow("cross:chemistry", ["sorcerylab/rdkit", "sorcerylab/matplot"],
    "Chemical data visualization report",
    ["Read Molecule File", "Calculate Descriptors", "Scatter Plot"],
    [
        "Plot molecular weight vs logP for your library, colored by scaffold class, for a report",
        "Visualize the property space of actives vs inactives",
    ],
    variants=[
        (["Read Molecule File", "Calculate Descriptors", "Medchem: Chemical Space Plot"],
         "variant using a dimensionality-reduced chemical space plot", ["packdev/medchem"]),
        (["Read Molecule File", "Calculate Descriptors", "Violin Plot", "Heatmap"],
         "variant producing distribution plots and descriptor correlation heatmap"),
    ])

flow("cross:genomics", ["sorcerylab/scanpy", "sorcerylab/matplot"],
    "Single-cell marker visualization for publication",
    ["Scanpy: Read Data", "Scanpy: Rank Marker Genes", "Scanpy: Plot Markers", "Multi-Panel Figure"],
    [
        "Produce publication-quality multi-panel marker plots for your clusters",
        "Assemble the figure panels for the single-cell section of your paper",
    ])

flow("cross:structural", ["sorcerylab/structure-prediction" if False else "packdev/structure-prediction", "sorcerylab/docking"],
    "Predict structure of unpurified target then dock into it",
    ["Structure: ColabFold Predict", "Structure: Extract Confidence", "Docking: Prepare Receptor", "Docking: Compute Search Box", "Vina: Dock Ligand"],
    [
        "Your target has no crystal structure; predict it, verify confidence, and dock your lead series into the model",
        "Dock into an AlphaFold-quality structure of an orphan receptor",
    ])

flow("cross:structural", ["sorcerylab/peptides", "packdev/protein-design", "sorcerylab/docking"],
    "Peptide binder design-validation loop",
    ["Peptide: Sequence to Boltz YAML", "Boltz: Predict Structure", "Peptide: Parse Boltz Results", "Design: ipSAE Interface Score"],
    [
        "Validate designed peptide binders structurally: predict the complex and score interface quality",
        "Rank your 10 peptide candidates by predicted binding geometry",
    ])

flow("cross:metagenomics", ["packdev/metagenomics", "packdev/assembly", "packdev/annotation", "packdev/amr"],
    "MAG-oriented pipeline: assemble, annotate, screen resistome",
    ["FastQC: Run", "SPAdes/metaSPAdes: Assemble Short Reads", "QUAST: Assembly QC", "Bakta: Annotate Genome", "AMRFinderPlus: Scan", "AMRFinderPlus: Parse Report"],
    [
        "From metagenomic reads of a clinical sample: assemble, QC, annotate, and screen for resistance genes",
        "Reconstruct and characterize a pathogen genome directly from a sample without culturing",
    ])

flow("cross:phylo", ["packdev/ncbi-datasets", "packdev/phylogenetics"],
    "Comparative genomics: fetch genomes then infer phylogeny",
    ["NCBI Datasets: Search/Summary Genomes", "NCBI Datasets: Download Genome Bundle", "MAFFT: Align", "IQ-TREE: Infer", "Tree: Render"],
    [
        "Download all available RefSeq genomes of your genus, align a marker gene, and infer species relationships",
        "Where does your novel isolate sit taxonomically? Fetch relatives and build the tree",
    ])

flow("cross:epigenomics", ["sorcerylab/hic", "sorcerylab/chipseq", "packdev/deeptools"],
    "3D genome + histone mark integration",
    ["Hi-C: Insulation & TAD Boundaries", "ChIP-seq: MACS3 Peak Calling", "deepTools: Compute Matrix", "deepTools: Plot Heatmap / Profile"],
    [
        "Do CTCF peaks coincide with your TAD boundaries? Integrate Hi-C boundaries with CTCF ChIP signal",
        "Compare enhancer-mark signal inside vs outside loop anchors",
    ])

flow("cross:screen-followup", ["packdev/crispr", "sorcerylab/bio-databases", "sorcerylab/rna-seq"],
    "CRISPR hits mechanistic follow-up",
    ["MAGeCK: Test (RRA)", "Screen: Hit Calling", "Enrichr — Enrich", "STRING — Get Interactions"],
    [
        "Your resistance screen yielded 200 hits; interpret them through enrichment and interaction networks",
        "Which complexes/pathways do your screen hits converge on?",
    ])

flow("cross:immunology", ["packdev/cytometry", "sorcerylab/scanpy"],
    "Flow + single-cell cross-validation of immune populations",
    ["FCS: Parse + Inventory", "Gating: Automated", "Gating: Population Statistics", "Scanpy: Read Data", "Scanpy: Cluster Cells (Leiden)", "Scanpy: Composition Analysis"],
    [
        "Validate flow-cytometry population frequencies against matched single-cell compositional analysis",
        "Cross-check your scRNA-seq cell-type proportions with orthogonal flow data",
    ])

# --- database-driven short tasks (hub bio-databases is huge — cover it) ---
flow("database", ["sorcerylab/bio-databases"],
    "Compound information retrieval",
    ["PubChem — Search By Name", "PubChem — Get Properties"],
    [
        "Look up physicochemical properties for a list of 20 drug names",
        "Resolve synonyms and properties for a natural product you are studying",
    ],
    variants=[
        (["ChEMBL — Search Molecules", "ChEMBL — Get Molecule"], "variant resolving the compound in ChEMBL instead"),
        (["UniChem — Search Compound", "UniChem: Cross-Reference"], "variant cross-referencing database identifiers", ["packdev/unichem-zinc"]),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Protein/gene information retrieval",
    ["UniProt — Search By Gene", "UniProt — Get Entry"],
    [
        "Fetch UniProt entries for 15 human kinases including sequence and annotation",
        "Pull reviewed protein records for your candidate gene list",
    ],
    variants=[
        (["Ensembl — Lookup Symbol", "Ensembl — Get Sequence"], "variant fetching sequences from Ensembl"),
        (["NCBI Gene — Search", "NCBI Gene — Fetch"], "variant using NCBI Gene"),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Disease-gene association lookup",
    ["OpenTargets — Search Targets", "OpenTargets — Get Associations"],
    [
        "What genetic evidence links your gene to inflammatory bowel disease?",
        "Rank disease associations for a candidate drug target",
    ],
    variants=[
        (["GWAS Catalog — Search", "GWAS Catalog — Get By Gene"], "variant querying GWAS Catalog associations"),
        (["Monarch — Search", "Monarch — Get Associations"], "variant using Monarch for cross-species phenotype associations"),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Literature evidence retrieval",
    ["PubMed — Search", "PubMed — Get Summaries"],
    [
        "Find recent papers on bispecific antibodies in solid tumors and summarize them",
        "Collect publication evidence for a gene-phenotype link",
    ],
    variants=[
        (["EuropePMC: Search + Fetch"], "variant using EuropePMC full-text capable search", ["packdev/literature"]),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Structure lookup and comparison",
    ["PDB — Search", "PDB — Get Entry"],
    [
        "Find all PDB structures of human carbonic anhydrase with bound inhibitors",
        "Which structures exist for your target with resolution better than 2.5A?",
    ],
    variants=[
        (["AlphaFold — Get Prediction"], "variant fetching a computed AlphaFold model instead"),
        (["EMDB — Search", "EMDB — Get Entry"], "variant searching cryo-EM maps"),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Pathway enrichment lookup",
    ["Enrichr — Get Libraries", "Enrichr — Enrich"],
    [
        "Which pathways are enriched in your 80-gene signature? Browse libraries and enrich",
        "Test enrichment of your hit list against transcription factor target libraries",
    ],
    variants=[
        (["Reactome — Analyze", "Reactome — Get Pathways Top"], "variant using Reactome's analysis service"),
        (["QuickGO — Search Terms", "QuickGO — Search Annotations"], "variant working with GO terms directly"),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Drug-label and safety information retrieval",
    ["DailyMed — Search Drugnames", "DailyMed — Get Spl"],
    [
        "Pull the FDA label sections for a drug you are repurposing",
        "Check the official warnings for a compound in your combination screen",
    ],
    variants=[
        (["OpenFDA — Drug Labels", "OpenFDA — Drug Events"], "variant using openFDA including adverse events"),
        (["ClinicalTrials.gov — Search"], "variant checking ongoing clinical trials for the drug"),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Variant lookup in population and clinical databases",
    ["dbSNP — Search", "ClinVar — Search Variants", "gnomAD — Search Variant"],
    [
        "Annotate a list of rsIDs with clinical significance and population frequencies",
        "Is your candidate variant present in gnomAD and at what frequency?",
    ],
    variants=[
        (["RegulomeDB — Search Region"], "variant checking regulatory annotations of non-coding variants"),
    ])

flow("database", ["sorcerylab/bio-databases"],
    "Gene expression atlas lookup",
    ["Human Protein Atlas — Get Gene", "Human Protein Atlas — Get Tissue Expression"],
    [
        "Where is your target expressed across human tissues? Pull HPA expression",
        "Check tissue specificity of a drug target candidate for safety assessment",
    ],
    variants=[
        (["Mouse Phenome DB — Get Gene Info"], "variant checking mouse phenotype data"),
        (["cBioPortal — Get Studies", "cBioPortal — Get Molecular Profiles", "cBioPortal — Get Clinical Data"], "variant pulling cancer genomics cohort data"),
    ])

# --- table/data manipulation chains (studio-utils) ---
flow("data-wrangling", ["packdev/studio-utils"],
    "Table reshaping and aggregation",
    ["Table: Read/Write Typed Formats", "Table: Filter Rows", "Table: Aggregate (groupby stats)"],
    [
        "Load your assay results CSV, keep only passing rows, and compute per-compound statistics",
        "Aggregate replicate measurements into means with error estimates",
    ],
    variants=[
        (["Table: Read/Write Typed Formats", "Table: Reshape (pivot/melt)", "Table: Aggregate (groupby stats)"],
         "variant requiring pivoting the long-format table first"),
        (["Table: Read/Write Typed Formats", "Table: Join / Merge", "Table: Filter Rows", "Table: Rename/Reorder Columns", "Table: Read/Write Typed Formats"],
         "variant joining two tables then cleaning column layout for export"),
    ])

flow("data-wrangling", ["packdev/dataframes"],
    "Large table profiling and lazy processing",
    ["Frame: Schema/Profile", "Frame: Smart Read", "Frame: Chunked Write"],
    [
        "Profile a 5GB results parquet that does not fit in memory and write a filtered subset",
        "Inspect schema of unknown large data files before analysis",
    ],
    variants=[
        (["Frame: Lazy Scan + Collect", "Frame: Join Diagnostics"],
         "variant with lazy join validation across two large tables"),
        (["Frame: Smart Read", "Frame: Sparse/Dense Convert", "Frame: Chunked Write"],
         "variant converting sparse matrix formats"),
    ])

# ===========================================================================
# SCENARIO BANKS — additional realistic experimental contexts per domain.
# Each entry is a complete standalone scenario compatible with any chain in
# the domain. These create legitimate diversity: the same analysis structure
# applied to different real biological questions yields genuinely different
# runbooks (parameters, interpretations, downstream decisions).
# ===========================================================================

BANKS = {
"single-cell": [
    "Analyze bone marrow aspirates from leukemia patients vs healthy donors",
    "You have developing zebrafish embryo single-cell data across 3 timepoints",
    "Profile infiltrating immune cells in fresh tumor biopsies",
    "Process lung epithelium data from fibrosis patients",
    "Analyze microglia-enriched single-cell data from Alzheimer model mice",
    "You have stimulated vs resting T-cells from the same donors",
    "Investigate intestinal epithelial diversity in inflammatory bowel disease",
    "Analyze cardiac progenitor cells during in vitro differentiation",
],
"rna-seq": [
    "Compare hypoxic vs normoxic cancer cell cultures (4 replicates each)",
    "Analyze muscle biopsies from exercised vs sedentary subjects",
    "You have neuron cultures treated with a neuroprotective compound vs vehicle",
    "Compare antibiotic-persistor vs normal bacterial population transcriptomes",
    "Analyze leaf tissue under drought stress in a plant experiment",
    "Compare macrophages activated with two different stimuli",
    "Investigate batch-controlled patient fibroblasts with a genetic disorder vs matched controls",
],
"cheminformatics": [
    "Working with a focused kinase-inhibitor library this time",
    "Applied to a fragment library of 1,500 low-molecular-weight compounds",
    "Applied to a natural product collection with complex stereochemistry",
    "Applied to macrocyclic peptide-mimetic compounds",
    "For a covalent inhibitor library bearing warheads",
],
"docking": [
    "Applied to a GPCR transmembrane pocket",
    "Applied to a protein-protein interaction interface rather than the orthosteric site",
    "Applied to a metal-containing enzyme active site",
    "Targeting an allosteric pocket identified by cryptic-site analysis",
],
"wgs": [
    "Applied to a cohort of pediatric rare-disease trios",
    "Investigating a familial cancer pedigree",
    "Population resequencing of 50 individuals for diversity analysis",
    "A prenatal genomics case requiring careful QC",
],
"metagenomics": [
    "Ocean water samples across a depth gradient",
    "Soil samples from agricultural fields with different fertilizer treatments",
    "Fermented food microbiomes from artisanal producers",
    "Skin microbiome across body sites",
    "Wastewater surveillance samples from 10 locations",
],
"proteomics": [
    "CSF proteomics comparing Alzheimer patients to controls",
    "Serum proteomics of vaccine responders vs non-responders",
    "Comparing drug-resistant vs sensitive cancer cell line proteomes",
    "Time-course proteomics of stem cell differentiation",
],
"chipseq": [
    "Applied to a histone mark comparison in differentiation timecourse",
    "A pioneer transcription factor with expected low peak counts",
    "Comparing enhancer landscapes between two cancer subtypes",
],
"phylogenetics": [
    "Applied to mitochondrial marker genes across mammalian genera",
    "Viral outbreak sequences requiring careful molecular-clock-quality trees",
    "Fungal ITS sequences from environmental isolates",
    "Bacterial housekeeping genes for species delineation",
],
"spatial": [
    "Applied to a breast tumor Visium section with heterogeneous infiltration",
    "Developing brain spatial data across cortical layers",
    "A liver lobule zonation study",
],
"crispr": [
    "A synthetic-lethal screen in a KRAS-mutant background",
    "An immune-evasion screen co-culturing tumor cells with T cells",
    "A drug-resistance screen with gradual dose escalation",
],
"cytometry": [
    "Characterizing CAR-T cell products before infusion",
    "Minimal residual disease monitoring panels in leukemia patients",
    "Cell cycle analysis panels after drug treatment",
],
}

# endpoint additions: realistic terminal steps appended for extra variants
ENDPOINTS = {
    "plot": ["Bar Chart", "Heatmap"],
    "report": ["Print"],
}

# ===========================================================================
# EXPANSION ENGINE
# ===========================================================================

def load_catalog_titles(hub_dir: str) -> dict[str, str]:
    """title -> pack_id for every hub node."""
    import glob, os
    titles = {}
    for f in glob.glob(os.path.join(hub_dir, "*.json")):
        if f.endswith("index.json"):
            continue
        data = json.load(open(f))
        pid = os.path.basename(f)[:-5].replace("__", "/")
        for n in (data.get("nodes") or []):
            t = n.get("title") or n.get("function_name")
            if t:
                titles[t] = pid
    return titles


def horizon_of(chain: list[str]) -> str:
    n = len(chain)
    return "short" if n <= 4 else "medium" if n <= 8 else "long"


def derive_packs(chain: list[str], title2pack: dict[str, str], declared: list[str]) -> list[str]:
    packs = list(dict.fromkeys(declared))
    for node in chain:
        p = title2pack.get(node)
        if p and p not in packs:
            packs.append(p)
    return packs


def expand(hub_dir: str) -> tuple[list[dict], list[str]]:
    title2pack = load_catalog_titles(hub_dir)
    tasks = []
    problems = []
    seen = set()

    def emit(domain, packs, title, chain, scenario, variant_note, base_id):
        key = (title, tuple(chain), scenario[:60])
        if key in seen:
            return
        seen.add(key)
        tid = f"T{len(tasks)+1:04d}"
        full_packs = derive_packs(chain, title2pack, packs)
        tasks.append({
            "id": tid,
            "horizon": horizon_of(chain),
            "domain": domain,
            "packs": full_packs,
            "cross_pack": len(set(full_packs)) > 1,
            "n_nodes": len(chain),
            "title": title,
            "goal": scenario,
            "variant_note": variant_note,
            "expected_flow": chain,
            "base_template": base_id,
        })

    base_counter = 0
    for t in T:
        base_counter += 1
        bid = f"base{base_counter:03d}"
        chains = [(t["chain"], "")]
        for v in t["variants"]:
            vchain, vdesc = v[0], v[1]
            vpacks = v[2] if len(v) > 2 else None
            chains.append((vchain, vdesc, vpacks))
        # normalize: some entries have 2-tuples
        norm = []
        for c in chains:
            if len(c) == 2:
                norm.append((c[0], c[1], None))
            else:
                norm.append(c)
        for vchain, vdesc, vpacks in norm:
            packs = list(t["packs"])
            if vpacks:
                packs = list(dict.fromkeys(packs + vpacks))
            scenarios = list(t["scenarios"])
            # domain bank scenarios expand coverage
            domkey = t["domain"].split(":")[-1]
            for bk in (domkey, t["domain"]):
                for s in BANKS.get(bk, []):
                    scenarios.append(s + " — " + t["title"].lower())
            for s in scenarios:
                emit(t["domain"], packs, t["title"], vchain, s, vdesc, bid)

    # validation: every node title must exist in catalog
    missing = {}
    for task in tasks:
        for node in task["expected_flow"]:
            if node not in title2pack and node != "Print":
                missing.setdefault(node, []).append(task["id"])
    for node, ids in sorted(missing.items()):
        problems.append(f"UNKNOWN NODE '{node}' in {len(ids)} tasks e.g. {ids[:3]}")

    return tasks, problems


def main() -> int:
    hub_dir = "data/hub_packages"
    tasks, problems = expand(hub_dir)
    out_jsonl = Path("data/task_spec/generation_tasks.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as fh:
        for task in tasks:
            fh.write(json.dumps(task) + "\n")

    from collections import Counter
    hz = Counter(t["horizon"] for t in tasks)
    dom = Counter(t["domain"] for t in tasks)
    xp = sum(1 for t in tasks if t["cross_pack"])
    print(f"generated: {len(tasks)} tasks -> {out_jsonl}")
    print(f"horizons: short={hz['short']} medium={hz['medium']} long={hz['long']}")
    print(f"cross-pack tasks: {xp}")
    print(f"domains: {len(dom)}")
    for d, c in dom.most_common():
        print(f"  {d}: {c}")
    if problems:
        print(f"\nVALIDATION PROBLEMS ({len(problems)}):")
        for p in problems:
            print(" ", p)
        return 1
    print("\nvalidation: all node titles exist in hub catalog")
    return 0


# ===========================================================================
# LONG-HORIZON END-TO-END PIPELINES (appended late: still in T via flow())
# ===========================================================================
# NOTE: this block is placed after the engine definitions in source order,
# but python executes top-to-bottom, so these flow() calls must appear BEFORE
# expand() runs in main — they do, because main() is only called at the end.

flow("pipeline:rare-disease", ["sorcerylab/WGS", "packdev/vep", "sorcerylab/bio-databases", "sorcerylab/genomics-utils"],
    "Complete rare-disease diagnostic pipeline",
    ["WGS: Prepare Reference Genome", "WGS: fastp Trimming", "WGS: FastQC Quality Control", "WGS: BWA-MEM Alignment", "samtools: Sort BAM/SAM", "WGS: Mark Duplicates", "WGS: Base Quality Recalibration (BQSR)", "WGS: Germline Variant Calling (HaplotypeCaller)", "WGS: Annotate Variants (snpEff)", "VEP: Annotate VCF", "ClinVar — Search Variants", "gnomAD — Search Variant"],
    [
        "A child with unexplained developmental delay: full diagnostic pipeline from raw WGS reads to clinically annotated, frequency-filtered candidate variants",
        "Trio analysis of a suspected de novo disorder: complete pipeline producing annotated candidates for clinical review",
        "Reanalysis of undiagnosed cases with updated annotations: full pipeline on archival reads",
    ],
    variants=[
        (["WGS: fastp Trimming", "WGS: BWA-MEM Alignment", "samtools: Sort BAM/SAM", "WGS: Mark Duplicates", "WGS: Germline Variant Calling (HaplotypeCaller)", "WGS: Hard-Filter Variants (VariantFiltration)", "VEP: Annotate VCF", "VEP: Parse Annotation", "ClinVar — Search Variants", "gnomAD — Search Variant", "HGNC — Fetch By Symbol"],
         "variant using hard filtering instead of BQSR/VQSR-style refinement"),
    ])

flow("pipeline:cancer-multiomics", ["sorcerylab/WGS", "sorcerylab/rna-seq", "sorcerylab/bio-databases"],
    "Tumor genomic+transcriptomic characterization",
    ["WGS: BWA-MEM Alignment", "WGS: Mark Duplicates", "WGS: Somatic Variant Calling (Mutect2)", "WGS: Filter Somatic Variants (FilterMutectCalls)", "WGS: Somatic Annotation (Funcotator)", "HISAT2 Alignment", "featureCounts — Read Quantification", "DESeq2 — Differential Expression", "Enrichr — Enrich"],
    [
        "Matched tumor/normal WGS plus tumor RNA-seq: characterize the somatic mutation landscape and the expression consequences in one analysis project",
        "Integrate mutation calls with differential expression to find driver candidates in a cancer sample",
        "Characterize a panel of patient-derived xenograft tumors genomically and transcriptomically",
    ])

flow("pipeline:drug-campaign", ["sorcerylab/bio-databases", "sorcerylab/rdkit", "sorcerylab/docking", "sorcerylab/admet", "sorcerylab/qsar"],
    "Full hit-finding campaign: target curation to ranked candidates",
    ["ChEMBL — Get Target", "ChEMBL — Get Activities For Target", "Read Molecule File", "Standardize Molecule", "Screen Filter Catalogs", "Generate Fingerprint", "Cluster Molecules", "PDB: Fetch Structure by ID", "Docking: Prepare Receptor", "Vina: Batch Docking", "Docking: Parse Vina Results", "ProLIF: Interaction Fingerprints", "ADMET: Predict", "ADMET: Screen & Flag"],
    [
        "Run a complete structure-based hit-finding campaign for a novel oncology target: curate known chemical matter, prepare a diverse library, dock, analyze interactions, flag developability liabilities",
        "End-to-end virtual screening cascade for a GPCR target starting from public bioactivity data",
        "Repurposing campaign: full cascade for a neglected-disease target using public data",
    ])

flow("pipeline:scrna-atlas", ["sorcerylab/scanpy", "packdev/scanpy-expansion", "packdev/celltypist", "packdev/liana"],
    "Complete single-cell tissue atlas construction",
    ["Scanpy: Read Data", "Scanpy: Doublet Detection (Scrublet)", "Scanpy: QC Metrics", "Scanpy: Filter Cells & Genes", "Scanpy: Normalize Counts", "Scanpy: Highly Variable Genes", "Scanpy: Scale Genes", "Scanpy: PCA", "Scanpy: Harmony Batch Correction", "Scanpy: Neighbor Graph", "Scanpy: UMAP Embedding", "Scanpy: Cluster Cells (Leiden)", "Scanpy: Rank Marker Genes", "CellTypist: Annotate", "CellPhoneDB: Statistical Analysis", "LIANA: Rank Interactions"],
    [
        "Build a complete annotated cell atlas of the tissue you study: multi-batch integration, doublet removal, clustering, annotation, and intercellular communication mapping",
        "Construct the reference atlas for your organ system from 12 donor samples",
        "Build the integrated disease-vs-control reference map for your tissue",
    ])

flow("pipeline:metagenome-full", ["packdev/metagenomics", "packdev/assembly", "packdev/annotation", "packdev/amr", "packdev/busco"],
    "Complete metagenome analysis: profiling, assembly, annotation, resistome",
    ["FastQC: Run", "Kraken2: Classify", "Bracken: Abundance", "SPAdes/metaSPAdes: Assemble Short Reads", "QUAST: Assembly QC", "BUSCO: Assess Completeness", "Bakta: Annotate Genome", "AMRFinderPlus: Scan", "AMRFinderPlus: Parse Report", "HUMAnN: Pathways", "MAG: Diversity Stats"],
    [
        "Full characterization of a clinical metagenome sample: who is there, what can they do, what resistances do they carry — end to end",
        "Complete genomic reconstruction and functional profiling of a novel environmental isolate from mixed culture",
        "Full workup of a bioreactor microbiome sample end to end",
    ])

flow("pipeline:gwas-full", ["packdev/plink2", "packdev/imputation", "packdev/finemapping", "packdev/prs"],
    "Complete GWAS: QC to fine-mapping to polygenic score",
    ["PLINK2: Import/Convert", "PLINK2: QC Filter", "PLINK2: Kinship/Relatedness", "PLINK2: PCA", "PLINK2: Association (GLM)", "PLINK2: Clump/Prune", "SuSiE: Fine-map Locus", "LocusZoom-Style Plot", "coloc: Colocalization", "PRS: Build Posterior Weights", "PRS: Score Samples", "PRS: Evaluate/Normalize"],
    [
        "End-to-end genetic association study: QC, association, fine-map the top locus, test eQTL colocalization, and derive a polygenic score",
        "Complete analysis of your cohort genotypes from raw data to biological interpretation and risk prediction",
        "End-to-end pharmacogenomic association study for drug response",
    ])

flow("pipeline:chipseq-full", ["sorcerylab/chipseq", "packdev/homer", "sorcerylab/bio-databases", "packdev/deeptools"],
    "Complete ChIP-seq characterization of a transcription factor",
    ["ChIP-seq: FastQC Quality Control", "ChIP-seq: fastp Trimming", "ChIP-seq: Bowtie2 Alignment", "ChIP-seq: Filter BAM (Dedup + MAPQ)", "ChIP-seq: Blacklist Filter", "ChIP-seq: MACS3 Peak Calling", "ChIP-seq: FRiP QC (Reads in Peaks)", "ChIP-seq: Replicate QC (Overlap + Correlation)", "ChIP-seq: Peak Annotation (nearest gene)", "ChIP-seq: Motif Discovery (MEME)", "HOMER: findMotifsGenome", "ChIP-seq: TSS Metaplot (computeMatrix + plotProfile)"],
    [
        "Comprehensive characterization of your transcription factor's binding: peaks, quality metrics, target genes, motifs, and meta-profiles in one analysis",
        "Full regulatory analysis of a factor no one has ChIP'd before in your cell type",
    ])

flow("pipeline:epitope-therapeutics", ["sorcerylab/peptides", "packdev/protein-design", "packdev/structure-prediction", "sorcerylab/docking"],
    "Computational peptide-therapeutic development pipeline",
    ["mRNA Display: FASTQ to Peptide Counts", "mRNA Display: Peptide Enrichment", "Peptide: Motif Discovery", "Peptide: Residue Properties", "Peptide: Sequence to Boltz YAML", "Boltz: Predict Structure", "Peptide: Parse Boltz Results", "Design: ipSAE Interface Score", "Design: Composite QC Table"],
    [
        "From selection-sequencing data to validated lead peptides: enrich, characterize, structurally validate, and score interface quality of candidates",
        "Complete computational triage of mRNA-display hits against your therapeutic target",
        "End-to-end macrocycle discovery pipeline for an ion channel target",
    ])

flow("pipeline:spatial-multiomics", ["packdev/spatial-deconv", "sorcerylab/scanpy", "packdev/squidpy", "packdev/spatial-domains"],
    "Complete spatial multi-omic tissue analysis",
    ["Scanpy: Read Data", "Scanpy: QC Metrics", "Scanpy: Filter Cells & Genes", "Scanpy: Normalize Counts", "Scanpy: Cluster Cells (Leiden)", "Scanpy: Rank Marker Genes", "Cell2location: Train Reference", "Cell2location: Spatial Mapping", "Squidpy: Build Spatial Graph", "GraphST: Identify Domains", "Squidpy: Ligand-Receptor Analysis (ligrec)", "Squidpy: Spatial Plots"],
    [
        "Full spatial tissue characterization: annotate your single-cell reference, map cell types into space, identify tissue domains, analyze spatially-resolved cell communication",
        "End-to-end analysis of matched scRNA + Visium tumor samples",
        "Complete spatial characterization of a developing organ section",
    ])

flow("pipeline:protein-engineering", ["packdev/protein-design", "packdev/structure-search", "packdev/structure-prediction"],
    "Complete de novo protein design and validation pipeline",
    ["Design: RFdiffusion Backbones", "Design: ProteinMPNN Sequences", "Structure: ColabFold Predict", "Structure: Extract Confidence", "Design: ipSAE Interface Score", "Design: Cluster Dereplicate", "Foldseek: EasySearch", "Structure: Parse Hits", "Design: Composite QC Table"],
    [
        "Design a novel binder end-to-end: backbone generation, sequence design, structure validation, novelty assessment against known folds",
        "Complete computational validation funnel before ordering gene synthesis of designed proteins",
        "Full in silico validation of 200 designed binder candidates",
    ])

flow("pipeline:epigenetics-multi", ["packdev/methylation", "sorcerylab/chipseq", "sorcerylab/rna-seq", "packdev/studio-utils"],
    "Multi-layer epigenetic regulatory analysis",
    ["Bismark: Bisulfite Align", "Bismark: Methylation Extractor", "Methylation: Ingest Bismark Coverage", "Methylation: DMP/DMR Calling", "ChIP-seq: Bowtie2 Alignment", "ChIP-seq: MACS3 Peak Calling", "ChIP-seq: Peak Annotation (nearest gene)", "HISAT2 Alignment", "featureCounts — Read Quantification", "DESeq2 — Differential Expression", "Table: Join / Merge"],
    [
        "Integrate DNA methylation, H3K27ac, and expression in one regulatory analysis: which methylation-driven enhancer changes drive expression differences?",
        "Triple-omics investigation of epigenetic reprogramming in differentiation",
        "Multi-layer epigenetic comparison of tumor subtypes",
    ])

flow("pipeline:amr-surveillance", ["packdev/ncbi-datasets", "packdev/assembly", "packdev/amr", "packdev/pangenome", "packdev/phylogenetics"],
    "Pathogen surveillance: download, assemble, resistome, phylogeny",
    ["NCBI Datasets: Search/Summary Genomes", "NCBI Datasets: Download Genome Bundle", "Bakta: Annotate Genome", "Roary: Pan Genome", "MAFFT: Align", "IQ-TREE: Infer", "Tree: Root/Outgroup", "AMRFinderPlus: Scan", "AMRFinderPlus: Parse Report", "Pangenome: Partition Analysis"],
    [
        "Surveillance study of an emerging pathogen: collect public genomes, characterize the pan-genome, map resistance carriage, infer outbreak phylogeny",
        "Investigate the spread of a resistant clone across hospitals using all available genomes",
        "Continental spread analysis of an emerging resistant lineage",
    ],)

flow("pipeline:proteomics-full", ["packdev/proteomics", "packdev/literature", "sorcerylab/bio-databases"],
    "Complete proteomics biomarker study",
    ["Proteomics: ID-free Quant Convert", "Proteomics: Contaminant/Decoy Filter", "Proteomics: QC Report", "Proteomics: Normalize", "Proteomics: Impute", "Proteomics: DE (limma-style)", "Proteomics: Volcano", "Enrichr — Enrich", "STRING: Network Evidence Fetch", "Proteomics: Write mzTab/Export"],
    [
        "Full biomarker discovery study: from raw quantification through statistics to pathway interpretation and standards-compliant export",
        "End-to-end plasma proteomics comparison in your disease cohort with biological interpretation",
        "Complete biomarker study of treatment response in your trial cohort",
    ])


# ===========================================================================
# REMAINING PACK COVERAGE: nf-core, automation, ELN, HF, openbiomed, provenance
# ===========================================================================

flow("pipeline-execution", ["packdev/nf-core"],
    "Execute a production nf-core pipeline",
    ["NF: Fetch Samplesheet Schema", "NF: Build Samplesheet", "NF: Run Pipeline", "NF: Verify Outputs"],
    [
        "Run nf-core/rnaseq on your 12 samples using a properly built samplesheet and verify the outputs",
        "Execute nf-core/atacseq for your experiment end-to-end with schema-validated inputs",
        "You want nf-core/sarek for tumor-normal calling; prepare inputs, run, verify",
        "Launch nf-core/methylseq on bisulfite samples with correct samplesheet structure",
    ])

flow("lab-automation", ["packdev/lab-automation"],
    "Generate and simulate a liquid-handling protocol",
    ["Opentrons: Reagent/Volume Table", "Opentrons: Generate Protocol", "Opentrons: Simulate"],
    [
        "Convert your 96-well qPCR setup table into an Opentrons protocol and simulate it before running",
        "Automate serial dilutions for a dose-response assay; simulate to catch volume errors",
        "Generate a normalization protocol for 80 DNA samples to equal molarity",
    ],
    variants=[
        (["PyLabRobot: Deck/Protocol", "Automation: Deck Map Render"],
         "variant using PyLabRobot with deck visualization"),
    ])

flow("documentation", ["packdev/eln"],
    "Document experimental results in the ELN",
    ["Benchling: Search/Resolve Entities", "Benchling: Create ELN Entry"],
    [
        "Create a Benchling entry documenting today's transfection results linked to the plasmid inventory",
        "Record the completed screen results in the ELN with proper entity links",
    ],
    variants=[
        (["Protocols.io: Fetch Protocol", "Benchling: Create ELN Entry"],
         "variant fetching the published protocol first, then documenting its execution"),
        (["LabArchives: Entry Create/Update", "Benchling: Inventory Link"],
         "variant using LabArchives with inventory linking"),
    ])

flow("ml-folding", ["sorcerylab/huggingface"],
    "Local protein folding with ESMFold",
    ["ESMFold2 — Fold Protein (Local)"],
    [
        "Fold a 200-residue designed protein locally with ESMFold instead of a remote service",
        "You need quick single-sequence structure guesses for 10 variants; fold them locally",
    ],
    variants=[
        (["ESMFold2 — Fold Complex (Local)"],
         "variant folding a protein-peptide complex"),
    ])

flow("ml-models", ["sorcerylab/huggingface"],
    "Discover and evaluate HuggingFace models for a bio task",
    ["HuggingFace — Search Models", "HuggingFace — Model Info", "HuggingFace — Download Model"],
    [
        "Find and download a suitable model for protein sequence embedding",
        "Evaluate candidate models for molecule property prediction before committing",
    ],
    variants=[
        (["HuggingFace — Download Model", "HuggingFace — Local Pipeline"],
         "variant running inference locally after download"),
        (["HuggingFace — Late Interaction Score"],
         "variant computing interaction scores for a protein pair"),
    ])

flow("de-novo-design", ["packdev/openbiomed", "sorcerylab/rdkit"],
    "Generative de novo molecule design",
    ["Generation: De Novo Molecules", "Generation: Validate + Standardize", "Calculate Descriptors"],
    [
        "Generate 500 novel molecules with a generative model targeting your scaffold-hopping project, validate and profile them",
        "You need ideas outside your current chemical series; generate and triage de novo candidates",
    ],
    variants=[
        (["Generation: Scaffold-Constrained Generation", "Generation: Validate + Standardize", "Calculate Descriptors"],
         "variant constrained to a required scaffold"),
        (["Generation: Linker Design", "Generation: Validate + Standardize"],
         "variant designing linkers for a PROTAC/fragment-linking application"),
    ])

flow("provenance", ["packdev/provenance"],
    "Data provenance tracking for reproducibility",
    ["LaminDB: Track Artifact", "LaminDB: Validate Metadata"],
    [
        "Register your analysis artifacts with proper lineage so results are reproducible",
        "Validate metadata completeness of your study artifacts before publication",
    ],
    variants=[
        (["Datalad: Get/Status"],
         "variant managing versioned datasets with DataLad"),
    ])

flow("cloud-compute", ["packdev/tamarind"],
    "Submit heavy compute to the cloud service",
    ["Tamarind: Cost Estimate", "Tamarind: Submit Job", "Tamarind: Poll/Retrieve"],
    [
        "Your local machine cannot handle the molecular dynamics prep; estimate cost, submit, retrieve",
        "Offload a large structure-prediction batch to the cloud and collect results",
    ])

flow("genomics-utils", ["sorcerylab/genomics-utils"],
    "BAM/VCF file manipulation and inspection",
    ["samtools: View / Filter BAM", "samtools: Sort BAM/SAM", "samtools: Index BAM", "samtools: Flagstat"],
    [
        "Filter a BAM to properly paired primary alignments, sort, index, and check statistics",
        "Extract chromosome-specific reads from a large BAM for targeted analysis",
    ],
    variants=[
        (["bcftools: View / Filter VCF", "htslib: bgzip + tabix", "bcftools: Stats"],
         "variant filtering and indexing a VCF then computing stats"),
        (["bcftools: Merge VCFs", "htslib: bgzip + tabix", "bcftools: Query (VCF to TSV)"],
         "variant merging per-chromosome VCFs and exporting a table"),
        (["bedtools: Intersect", "bedtools: Coverage"],
         "variant computing coverage of variants over target regions"),
    ])

flow("genomics-utils", ["sorcerylab/genomics-utils"],
    "Interval operations on genomic regions",
    ["bedtools: Merge Intervals", "bedtools: Intersect"],
    [
        "Merge overlapping peak regions then intersect with gene annotations",
        "Find which of your regions of interest overlap repeats",
    ],
    variants=[
        (["bedtools: getfasta", "seqkit: Stats"],
         "variant extracting sequences for regions and checking composition"),
        (["samtools: FASTA Index (faidx)", "bedtools: getfasta"],
         "variant indexing the reference before extraction"),
    ])

flow("visualization", ["sorcerylab/matplot"],
    "Multi-panel scientific figure assembly",
    ["Multi-Panel Figure"],
    [
        "Assemble a 4-panel figure combining your volcano plot, heatmap, pathway bars, and PCA",
        "Create the composite figure for your paper's main result",
    ],
    variants=[
        (["Heatmap", "Violin Plot"],
         "variant producing clustered heatmap with distribution violins"),
        (["Scatter Plot", "Error Bar Plot", "Dual Axis Plot"],
         "variant combining quantitative comparison plots"),
        (["Line Plot", "Step Plot"],
         "variant comparing timecourse measurements"),
    ])


# --- coverage fill-ins for remaining small packs ---
flow("alignment", ["packdev/aligners"],
    "Read alignment with multiple aligner options",
    ["Align: BWA-MEM2 Index", "Align: BWA-MEM2", "Align: Stats + QC"],
    [
        "Align whole-genome sequencing reads to hg38 with BWA-MEM2 and collect alignment statistics",
        "Align targeted panel reads to the reference and audit quality",
    ],
    variants=[
        (["Align: Bowtie2", "Align: Stats + QC"],
         "variant using Bowtie2 for the alignment"),
        (["Align: Minimap2 Index+Map", "Align: Stats + QC"],
         "variant using minimap2 for long reads"),
    ])

flow("drug-interactions", ["packdev/ddinter"],
    "Drug-drug interaction checking",
    ["DDInter: Resolve Drug IDs", "DDInter: Pairwise Interactions"],
    [
        "A patient is on 6 medications; check pairwise interaction risks before adding a new drug",
        "Screen your combination-therapy candidates for known interactions",
    ])

flow("ppi-affinity", ["packdev/prodigy"],
    "Protein-protein binding affinity prediction",
    ["PRODIGY: Predict PPI ΔG", "PRODIGY: Parse/Compare"],
    [
        "Predict binding affinity of your designed protein complex and compare mutants",
        "Rank interface designs by predicted ΔG",
    ])

flow("batch-integration", ["packdev/integration", "sorcerylab/scanpy"],
    "Multi-study expression integration",
    ["ComBat: Correct Expression", "Integration: Mixing Metrics"],
    [
        "Merge your bulk expression data with a public study while controlling batch effects, and quantify mixing",
        "Correct batch effects across three sequencing runs before joint analysis",
    ],
    variants=[
        (["Scanorama: Integrate Batches", "Integration: Mixing Metrics"],
         "variant using Scanorama for single-cell integration"),
    ])

flow("doublet-qc", ["packdev/scrublet"],
    "Standalone doublet scoring of single-cell data",
    ["Scrublet: Score", "Scrublet: Call", "Scrublet: Report"],
    [
        "Score and flag doublets in your 10x dataset before any downstream analysis",
        "Audit doublet rates across 8 multiplexed samples",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
