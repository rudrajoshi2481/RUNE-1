#!/usr/bin/env python3
"""Generate a small semantic, context-sensitive dummy workflow corpus.

The corpus is not executable science. It is a controlled diagnostic: several
workflow templates share the same generic middle nodes, so the correct next
node depends on upstream graph context rather than only the immediate source
node type.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def semantic_spec(
    node_id: str,
    label: str,
    domain: str,
    role: str,
    action: str,
    use: str,
    inputs: list[dict[str, Any]] | None = None,
    outputs: list[dict[str, Any]] | None = None,
    parameters: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "label": label,
        "purpose": f"{label} {action} in a {domain} workflow.",
        "when_to_use": f"Use this node when the workflow needs to {use}.",
        "when_not_to_use": f"Do not use this node outside {domain} workflows or when the requested operation is unrelated to {use}.",
        "workflow_role": role,
        "domain_tags": [domain, role],
        "inputs": inputs if inputs is not None else [data_input()],
        "outputs": outputs if outputs is not None else [data_output()],
        "parameters": parameters or [],
    }


def data_input(port_id: str = "records", dtype: str = "list", meaning: str = "Workflow data records to process.") -> dict[str, Any]:
    return {"id": port_id, "dtype": dtype, "role": "data", "required": True, "meaning": meaning}


def data_output(port_id: str = "records", dtype: str = "list", meaning: str = "Processed workflow data records.") -> dict[str, Any]:
    return {"id": port_id, "dtype": dtype, "role": "data", "meaning": meaning}


def path_input(meaning: str) -> dict[str, Any]:
    return {"id": "source_path", "dtype": "file", "role": "param", "required": True, "meaning": meaning}


def build_catalog() -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}

    def add(*args, **kwargs) -> None:
        spec = semantic_spec(*args, **kwargs)
        catalog[spec["id"]] = spec

    # Shared context-dependent nodes. They intentionally use broad list data
    # contracts so semantics/graph context, not dtype, carries the decision.
    add(
        "shared.validate_input", "Validate Input Data", "shared", "validation",
        "checks that incoming workflow data is structurally valid",
        "validate incoming records before scientific or data processing",
        inputs=[data_input(meaning="Raw input records that should be validated before processing.")],
        outputs=[data_output(meaning="Validated workflow records ready for quality filtering.")],
        parameters=[{"name": "strict", "dtype": "bool", "meaning": "Whether validation failures stop the workflow.", "default": True}],
    )
    add(
        "shared.quality_filter", "Quality Filter Records", "shared", "filter",
        "removes low-quality or incomplete records",
        "filter records before downstream analysis",
        inputs=[data_input(meaning="Validated records that may contain low-quality entries.")],
        outputs=[data_output(meaning="Quality-filtered workflow records ready for domain-specific analysis.")],
        parameters=[{"name": "min_quality", "dtype": "float", "meaning": "Minimum quality score retained by the filter.", "default": 0.5}],
    )
    add(
        "shared.visualize_output", "Visualize Workflow Output", "shared", "visualization",
        "creates a visual summary of processed workflow results",
        "visualize final workflow results",
        inputs=[data_input(meaning="Final workflow result records that should be rendered visually.")],
        outputs=[data_output("figure", "file", "Figure file summarizing the workflow results.")],
        parameters=[{"name": "width", "dtype": "int", "meaning": "Width of the output figure in pixels.", "default": 800}],
    )
    add(
        "shared.export_report", "Export Workflow Report", "shared", "writer",
        "writes final figures and workflow summaries to a report file",
        "save or share final workflow output",
        inputs=[
            data_input("figure", "file", "Figure file that should be included in the final report."),
            {"id": "output_path", "dtype": "string", "role": "sink", "required": True, "meaning": "Destination path for the final report."},
        ],
        outputs=[data_output("report_file", "file", "Exported final workflow report file.")],
        parameters=[{"name": "format", "dtype": "string", "meaning": "Report output format.", "default": "html"}],
    )

    specs = [
        # Chemistry loaders and analysis branches.
        ("chem.load_screening_library", "Load Screening Compound Library", "chemistry", "reader", "loads compounds for similarity screening", "load molecules before chemical similarity analysis", "Path to a screening compound library.", "Normalized screening compound records."),
        ("chem.load_property_library", "Load Property Analysis Compounds", "chemistry", "reader", "loads compounds for physicochemical property analysis", "load molecules before descriptor calculation", "Path to compounds used for property analysis.", "Normalized compound records for property analysis."),
        ("chem.compute_similarity", "Compute Compound Similarity", "chemistry", "analysis", "scores chemical similarity between compounds", "compare molecules using chemical fingerprints", None, "Compounds annotated with chemical similarity scores."),
        ("chem.cluster_compounds", "Cluster Similar Compounds", "chemistry", "clustering", "groups chemically similar compounds", "group molecules by chemical similarity", None, "Groups of chemically similar compounds."),
        ("chem.calculate_descriptors", "Calculate Chemical Descriptors", "chemistry", "analysis", "calculates physicochemical molecular descriptors", "measure chemical properties such as size, polarity, and hydrogen bonding", None, "Compounds annotated with physicochemical descriptor values."),
        ("chem.plot_properties", "Plot Chemical Properties", "chemistry", "analysis", "prepares chemical property distributions for visualization", "summarize molecular property distributions", None, "Chemical property distribution results ready for plotting."),
        # Image workflows.
        ("img.load_microscopy_scan", "Load Microscopy Scan", "imaging", "reader", "loads microscopy images for object analysis", "load microscopy scans before segmentation", "Path to microscopy image data.", "Microscopy image pixel records."),
        ("img.load_photo_batch", "Load Photo Batch", "imaging", "reader", "loads ordinary photographs for enhancement", "load photos before resizing or enhancement", "Path to a batch of photographic images.", "Photographic image pixel records."),
        ("img.denoise_image", "Denoise Microscopy Image", "imaging", "transform", "removes visual noise from microscopy pixels", "clean noisy microscopy images before object segmentation", None, "Noise-reduced microscopy image records."),
        ("img.segment_objects", "Segment Image Objects", "imaging", "analysis", "identifies objects inside microscopy images", "detect and segment objects in microscopy scans", None, "Segmented object regions and measurements."),
        ("img.resize_image", "Resize Photo Images", "imaging", "transform", "changes photo dimensions measured in pixels", "resize photographs before visual enhancement", None, "Resized photographic image records."),
        ("img.enhance_image", "Enhance Photo Images", "imaging", "transform", "improves brightness, contrast, and visual quality", "enhance resized photographs", None, "Enhanced photographic image records."),
        # Table workflows.
        ("table.load_customer_table", "Load Customer Table", "tables", "reader", "loads customer records for reference joining", "load customer rows before joining reference data", "Path to a customer table.", "Customer table row records."),
        ("table.load_transaction_table", "Load Transaction Table", "tables", "reader", "loads transaction records for aggregation", "load transaction rows before aggregation", "Path to a transaction table.", "Transaction table row records."),
        ("table.clean_rows", "Clean Table Rows", "tables", "transform", "removes invalid rows and normalizes table fields", "clean tabular rows before joining or aggregation", None, "Cleaned normalized table rows."),
        ("table.join_reference", "Join Reference Table", "tables", "transform", "joins customer rows with reference metadata", "merge customer records with reference data", None, "Customer rows enriched with reference metadata."),
        ("table.aggregate_rows", "Aggregate Table Rows", "tables", "analysis", "aggregates transaction rows into summary metrics", "summarize transaction rows by group", None, "Aggregated transaction summary rows."),
        # Genomics workflows.
        ("seq.load_fastq_reads", "Load FASTQ Reads", "genomics", "reader", "loads raw sequencing reads for alignment", "load FASTQ reads before trimming and alignment", "Path to raw FASTQ sequencing reads.", "Raw sequencing read records."),
        ("seq.load_exome_reads", "Load Exome Reads", "genomics", "reader", "loads exome sequencing reads for variant analysis", "load exome reads before variant counting", "Path to exome sequencing reads.", "Exome sequencing read records."),
        ("seq.trim_reads", "Trim Sequencing Reads", "genomics", "transform", "trims adapters and low-quality read ends", "prepare sequencing reads for alignment or variant analysis", None, "Trimmed high-quality sequencing reads."),
        ("seq.align_reads", "Align Sequencing Reads", "genomics", "analysis", "aligns sequencing reads against a reference genome", "map trimmed reads onto a reference genome", None, "Reference-aligned sequencing read records."),
        ("seq.count_variants", "Count Genetic Variants", "genomics", "analysis", "counts variant calls in exome sequencing reads", "summarize genetic variants from exome reads", None, "Variant count summary records."),
        # Text workflows.
        ("text.load_article_collection", "Load Article Collection", "text", "reader", "loads long articles for summarization", "load articles before document summarization", "Path to a collection of articles.", "Article document records."),
        ("text.load_support_tickets", "Load Support Tickets", "text", "reader", "loads support tickets for keyword extraction", "load support tickets before keyword analysis", "Path to customer support tickets.", "Support ticket text records."),
        ("text.tokenize_text", "Tokenize Text Records", "text", "transform", "splits text records into tokens", "prepare text for summarization or keyword extraction", None, "Tokenized text records."),
        ("text.summarize_text", "Summarize Articles", "text", "analysis", "produces concise summaries of long documents", "summarize article text", None, "Concise document summary records."),
        ("text.extract_keywords", "Extract Ticket Keywords", "text", "analysis", "extracts important keywords and topics from support tickets", "identify recurring support-ticket topics", None, "Keyword and topic extraction records."),
    ]

    for node_id, label, domain, role, action, use, source_meaning, output_meaning in specs:
        inputs = [path_input(source_meaning)] if source_meaning else [data_input()]
        input_meaning = None
        if not source_meaning:
            input_meaning = {
                "chemistry": "Chemical workflow records to process.",
                "imaging": "Image workflow records to process.",
                "tables": "Table workflow records to process.",
                "genomics": "Sequencing workflow records to process.",
                "text": "Text workflow records to process.",
            }[domain]
            inputs = [data_input(meaning=input_meaning)]
        outputs = [data_output(meaning=output_meaning)]
        add(node_id, label, domain, role, action, use, inputs=inputs, outputs=outputs)
    return catalog


TEMPLATES = [
    ("chem_similarity", ["chem.load_screening_library", "shared.validate_input", "shared.quality_filter", "chem.compute_similarity", "chem.cluster_compounds", "shared.visualize_output", "shared.export_report"]),
    ("chem_descriptors", ["chem.load_property_library", "shared.validate_input", "shared.quality_filter", "chem.calculate_descriptors", "chem.plot_properties", "shared.visualize_output", "shared.export_report"]),
    ("img_segmentation", ["img.load_microscopy_scan", "shared.validate_input", "shared.quality_filter", "img.denoise_image", "img.segment_objects", "shared.visualize_output", "shared.export_report"]),
    ("img_enhancement", ["img.load_photo_batch", "shared.validate_input", "shared.quality_filter", "img.resize_image", "img.enhance_image", "shared.visualize_output", "shared.export_report"]),
    ("table_join", ["table.load_customer_table", "shared.validate_input", "shared.quality_filter", "table.clean_rows", "table.join_reference", "shared.visualize_output", "shared.export_report"]),
    ("table_aggregate", ["table.load_transaction_table", "shared.validate_input", "shared.quality_filter", "table.clean_rows", "table.aggregate_rows", "shared.visualize_output", "shared.export_report"]),
    ("seq_alignment", ["seq.load_fastq_reads", "shared.validate_input", "shared.quality_filter", "seq.trim_reads", "seq.align_reads", "shared.visualize_output", "shared.export_report"]),
    ("seq_variants", ["seq.load_exome_reads", "shared.validate_input", "shared.quality_filter", "seq.trim_reads", "seq.count_variants", "shared.visualize_output", "shared.export_report"]),
    ("text_summary", ["text.load_article_collection", "shared.validate_input", "shared.quality_filter", "text.tokenize_text", "text.summarize_text", "shared.visualize_output", "shared.export_report"]),
    ("text_keywords", ["text.load_support_tickets", "shared.validate_input", "shared.quality_filter", "text.tokenize_text", "text.extract_keywords", "shared.visualize_output", "shared.export_report"]),
]


def safe_name(node_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", node_id).strip("_")


def instantiate(node_type: str, spec: dict[str, Any], instance_id: str) -> dict[str, Any]:
    fn = f"run_{safe_name(node_type)}"
    return {
        "id": instance_id,
        "kind": "script",
        "ref": "sys:script:python",
        "label": spec["label"],
        "origin": f"custom:semantic_{safe_name(node_type)}",
        "semantic": {
            "purpose": spec["purpose"],
            "when_to_use": spec["when_to_use"],
            "when_not_to_use": spec["when_not_to_use"],
            "workflow_role": spec["workflow_role"],
            "domain_tags": spec["domain_tags"],
            "parameters": spec["parameters"],
        },
        "params": {"code": f"def {fn}(*args, **kwargs):\n    return {{'records': []}}\n", "function_name": fn},
        "in": [
            {
                "id": port["id"],
                "name": port["id"],
                "dtype": port["dtype"],
                "role": port.get("role") or "data",
                "required": port.get("required") is True,
                "description": port.get("meaning") or "",
            }
            for port in spec["inputs"]
        ],
        "out": [
            {
                "id": port["id"],
                "name": port["id"],
                "dtype": port["dtype"],
                "role": port.get("role") or "data",
                "description": port.get("meaning") or "",
            }
            for port in spec["outputs"]
        ],
        "ui": {"x": 0, "y": 0},
    }


def write_corpus(out: Path, copies_per_template: int) -> None:
    catalog = build_catalog()
    missing = sorted({node for _name, chain in TEMPLATES for node in chain if node not in catalog})
    if missing:
        raise RuntimeError(f"template nodes missing from catalog: {missing}")
    out.mkdir(parents=True, exist_ok=True)
    index = 0
    for template_name, chain in TEMPLATES:
        for copy_index in range(copies_per_template):
            instance_ids = [f"n{i}" for i in range(len(chain))]
            nodes = [instantiate(node_type, catalog[node_type], instance) for node_type, instance in zip(chain, instance_ids)]
            edges = []
            for edge_index in range(len(chain) - 1):
                src_type = chain[edge_index]
                dst_type = chain[edge_index + 1]
                src_port = catalog[src_type]["outputs"][0]["id"]
                dst_port = next(port["id"] for port in catalog[dst_type]["inputs"] if port.get("role") != "sink")
                edges.append({"id": f"e{edge_index}", "from": f"{instance_ids[edge_index]}.{src_port}", "to": f"{instance_ids[edge_index + 1]}.{dst_port}"})
            doc = {
                "format": "sorcery-runbook",
                "format_version": 2,
                "id": f"semantic_dummy_{index:04d}",
                "name": f"{template_name}_{copy_index}",
                "meta": {"created": "2026-11-29T00:00:00.000Z", "modified": "2026-11-29T00:00:00.000Z", "author": "semantic-dummy-generator", "tags": ["semantic", "dummy", template_name]},
                "ports": "typed",
                "nodes": nodes,
                "edges": edges,
                "view": {"pan": {"x": 0, "y": 0}, "zoom": 1},
                "schema_hints": {"execution_mode": "dag", "semantic_only": True},
            }
            (out / f"{index:04d}_{template_name}_{copy_index}.runbook").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            index += 1
    (out / "node_catalog.json").write_text(json.dumps(list(catalog.values()), indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="generated/semantic_dummy")
    parser.add_argument("--copies-per-template", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    write_corpus(out, args.copies_per_template)
    print(f"wrote {len(TEMPLATES) * args.copies_per_template} runbooks to {out}")
    print(f"templates={len(TEMPLATES)} node_types={len(build_catalog())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
