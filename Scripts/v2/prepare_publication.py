import json
import hashlib
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()

SOURCE = ROOT / "Results/v2/independent_analysis"

DOC = ROOT / "Documentation/v2/publication"

FIG = ROOT / "Results/v2/publication_figures"

verification = json.loads(
    (SOURCE / "verification.json").read_text()
)

assert verification["all_verification_checks_passed"]

source_hashes = json.loads(
    (SOURCE / "source_hashes.json").read_text()
)

for file, expected in source_hashes.items():

    assert hashlib.sha256(
        Path(file).read_bytes()
    ).hexdigest() == expected

print("[PASS] Independent experimental evidence verified")

prediction = pd.read_csv(
    SOURCE / "prediction_comparison.csv"
)

vehicle = pd.read_csv(
    SOURCE / "vehicle_comparison.csv"
)

bootstrap = pd.read_csv(
    SOURCE / "prediction_bootstrap.csv"
)

labels = {
    "short_history": "Short-history baseline",
    "original_v1": "Proposed V1",
    "augmented_v2": "Augmented V2",
    "short_history_predictive": "Short-history baseline",
    "proposed_risk_aware": "Proposed V1",
    "v2_conservative": "Conservative V2"
}

colors = ["#64748B", "#176B87", "#D97706"]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

    print("[PASS] Figure generated:", name)

print("===== INDEPENDENT RESEARCH FIGURES =====")

families = [
    "pooled",
    "memoryless_dropouts",
    "shared_bursts"
]

models = [
    "short_history",
    "original_v1",
    "augmented_v2"
]

fig, ax = plt.subplots(figsize=(10, 5))

positions = np.arange(len(families))

for j, model in enumerate(models):

    values = [
        prediction.loc[
            (prediction.model == model)
            & (prediction.fault_family == family),
            "average_precision"
        ].iloc[0] * 100
        for family in families
    ]

    bars = ax.bar(
        positions + (j - 1) * 0.24,
        values,
        width=0.24,
        label=labels[model],
        color=colors[j]
    )

    ax.bar_label(bars, fmt="%.1f", padding=3)

ax.set_xticks(
    positions,
    ["All scenarios", "Memoryless", "Shared bursts"]
)

ax.set_ylabel("Average precision (%)")

ax.set_ylim(0, 55)

ax.legend(frameon=False)

save_figure(fig, "11_v2_independent_prediction")

policies = [
    "short_history_predictive",
    "proposed_risk_aware",
    "v2_conservative"
]

ordered = vehicle.set_index("policy").loc[policies]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, field, ylabel in [
    (
        axes[0],
        "mean_route_progress",
        "Mean route progress (%)"
    ),
    (
        axes[1],
        "mean_fallback_rate",
        "Mean fallback frames (%)"
    )
]:

    bars = ax.bar(
        ["Baseline", "V1", "V2"],
        ordered[field] * 100,
        color=colors
    )

    ax.bar_label(bars, fmt="%.1f", padding=3)

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)

save_figure(fig, "12_vehicle_progress_and_fallback")

fig, ax = plt.subplots(figsize=(9, 4.8))

point = bootstrap.ap_difference.to_numpy() * 100

lower = bootstrap.ci_lower.to_numpy() * 100
upper = bootstrap.ci_upper.to_numpy() * 100

positions = np.arange(len(bootstrap))

ax.errorbar(
    point,
    positions,
    xerr=[point - lower, upper - point],
    fmt="o",
    color="#176B87",
    capsize=5
)

ax.axvline(0, color="black", linestyle="--", alpha=0.6)

ax.set_yticks(
    positions,
    [
        f"{labels[row.proposed]} vs {labels[row.baseline]}"
        for row in bootstrap.itertuples()
    ]
)

ax.set_xlabel(
    "Average precision difference (percentage points)"
)

ax.set_title(
    "Exploratory paired 95% intervals — six routes"
)

save_figure(fig, "13_independent_confidence_intervals")

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Baseline", "V1", "V2"],
    ordered.mean_trial_p95_latency_ms,
    color=colors
)

ax.bar_label(bars, fmt="%.1f", padding=3)

ax.axhline(
    100,
    linestyle="--",
    color="#B91C1C",
    label="100 ms simulation control interval"
)

ax.set_ylabel("Mean trial p95 round-trip latency (ms)")

ax.set_ylim(0, max(
    120, ordered.mean_trial_p95_latency_ms.max() * 1.2
))

ax.legend(frameon=False)

save_figure(fig, "14_vehicle_latency")

print("===== LITERATURE DISCOVERY =====")

queries = [
    "autonomous vehicle sensor failure prediction recovery",
    "runtime assurance Dynamic Simplex autonomous driving",
    "sensor fault recurrence prediction risk aware recovery",
    "fault tolerant autonomous driving safety availability"
]

session = requests.Session()

session.headers.update({
    "User-Agent": "AcademicResearchLiteratureAudit/1.0"
})

records = []
search_log = []

for query in queries:

    entry = {"query": query}

    try:

        response = session.get(
            "https://api.crossref.org/works",
            params={
                "query.bibliographic": query,
                "rows": 10,
                "filter": "from-pub-date:2023-01-01"
            },
            timeout=20
        )

        entry["http_status"] = response.status_code

        if response.status_code == 200:

            items = response.json()["message"]["items"]

            entry["returned_records"] = len(items)

            for item in items:

                date = item.get(
                    "published", {}
                ).get("date-parts", [[]])[0]

                records.append({
                    "query": query,
                    "title": " ".join(
                        item.get("title", [])
                    ),
                    "year": date[0] if date else "",
                    "venue": " ".join(
                        item.get("container-title", [])
                    ),
                    "publisher": item.get("publisher", ""),
                    "doi": item.get("DOI", ""),
                    "url": item.get("URL", ""),
                    "review_status": "not_screened"
                })

    except requests.RequestException as exc:

        entry["error"] = str(exc)

    search_log.append(entry)

    print(entry)

columns = [
    "query", "title", "year", "venue",
    "publisher", "doi", "url", "review_status"
]

literature = pd.DataFrame(records, columns=columns)

if not literature.empty:

    literature = literature.drop_duplicates(
        subset=["doi", "title"]
    )

literature.to_csv(
    DOC / "literature_candidates.csv",
    index=False
)

primary = {
    "arxiv_id": "2302.09750",
    "url": "https://arxiv.org/abs/2302.09750",
    "source_repository":
        "https://github.com/BaitingLuo/Dynamic_Simplex"
}

try:

    response = session.get(
        "https://export.arxiv.org/api/query",
        params={"id_list": "2302.09750"},
        timeout=20
    )

    primary["http_status"] = response.status_code

    if response.status_code == 200:

        feed = ET.fromstring(response.text)

        ns = {"atom": "http://www.w3.org/2005/Atom"}

        entry = feed.find("atom:entry", ns)

        if entry is not None:

            primary["title"] = " ".join(
                entry.findtext(
                    "atom:title", "", ns
                ).split()
            )

            primary["authors"] = [
                author.findtext("atom:name", "", ns)
                for author in entry.findall("atom:author", ns)
            ]

except (requests.RequestException, ET.ParseError) as exc:

    primary["error"] = str(exc)

search_report = {
    "retrieval_date": datetime.now(
        timezone.utc
    ).isoformat(),
    "queries": search_log,
    "unique_candidates": len(literature),
    "primary_reference": primary,
    "full_text_review_completed": False,
    "novelty_verified": False
}

(DOC / "literature_search_log.json").write_text(
    json.dumps(search_report, indent=2)
)

print("===== PREPARING MANUSCRIPT EVIDENCE =====")

pooled = prediction[
    prediction.fault_family == "pooled"
].set_index("model")

v1 = ordered.loc["proposed_risk_aware"]
v2 = ordered.loc["v2_conservative"]
short = ordered.loc["short_history_predictive"]

ap1 = pooled.loc[
    "original_v1", "average_precision"
]

ap2 = pooled.loc[
    "augmented_v2", "average_precision"
]

ap_short = pooled.loc[
    "short_history", "average_precision"
]

draft = f"""# History-Aware Sensor Failure Recurrence Prediction
# and Risk-Aware Recovery for Autonomous Vehicles

## Manuscript evidence draft

### Abstract

This study investigates history-aware sensor failure recurrence
prediction and risk-aware sensor restoration within a CARLA-based
autonomous vehicle safety supervisor. The framework monitors camera,
LiDAR and radar telemetry, predicts recurrence risk and controls
sensor quarantine and restoration. An augmented predictor and
multi-objective recovery policies are evaluated against implemented
short-history and original history-aware baselines.

The extended independent study comprises six route scenarios,
18 closed-loop simulation trials and 6,441 matched prediction
targets. The original history-aware predictor achieved pooled
average precision of {ap1:.4f}, compared with {ap_short:.4f}
for the short-history baseline and {ap2:.4f} for the augmented
predictor. The augmented predictor did not improve independent
ranking performance despite improved development validation.

The original supervisor reduced premature restoration counts
from {int(short.premature)} to {int(v1.premature)} but completed
fewer routes and increased sensor withholding. The conservative
augmented supervisor further reduced restoration opportunities
and achieved substantially lower route progress.

The results establish implementation feasibility and quantify
the safety-availability trade-off under synthetic telemetry
faults. They do not establish real-world safety certification
or superiority over the complete original Dynamic Simplex
architecture.

## Candidate research contributions

1. Causal per-sensor recurrence memory and multi-sensor
   prediction from observable telemetry.

2. Risk-gated post-failure restoration using explicit sensor
   quarantine and restricted vehicle operating modes.

3. Controlled comparison of static and adaptive recovery
   policies with multi-objective sensitivity analysis.

4. Independent paired CARLA experiments and statistical
   examination of safety, availability and latency trade-offs.

5. Reproducible research dashboard incorporating recorded
   model inference, fault injection, live monitoring and replay.

These are implemented contributions. Their literature novelty
requires full-text comparison with prior work.

## Limitations

- Synthetic telemetry-level faults rather than independently
  measured physical sensor failures.
- Limited independent route scenarios.
- Unsuccessful augmented predictor generalization.
- No adaptive V2 policy met all development constraints.
- Excessive sensor withholding and restricted operation.
- Original Dynamic Simplex end-to-end reproduction blocked by
  unavailable pretrained dependencies.
- Waypoint-based simulated control rather than a complete
  perception-driven autonomy stack.
- Mean latency does not establish hard real-time guarantees.
- Zero collision events does not establish equal safety.
- Bootstrap intervals with six independent routes are exploratory.

## Final selected recovery system

Original V1 history-aware recovery supervisor.

The V2 configuration is retained as an experimental extension,
not a proven superior replacement.

## Reference verification

Primary reproduction reference:
https://arxiv.org/abs/2302.09750

Associated source repository:
https://github.com/BaitingLuo/Dynamic_Simplex

Additional literature candidates are recorded in
literature_candidates.csv and require manual full-text screening.

## Submission status

Evidence prepared. Novelty certification, final manuscript
editing, guide approval and peer review remain outstanding.
"""

(DOC / "manuscript_evidence_draft.md").write_text(draft)

claims = pd.DataFrame([
    [
        "History-aware prediction implemented",
        "Supported",
        "Source, checkpoints and inference tests"
    ],
    [
        "V2 superior independent prediction",
        "Not supported",
        "Independent AP comparison"
    ],
    [
        "V1 improves premature restoration count",
        "Supported in tested scenarios",
        "Paired vehicle trial comparison"
    ],
    [
        "Better overall vehicle availability",
        "Not established",
        "Route completion and fallback metrics"
    ],
    [
        "Superior original Dynamic Simplex performance",
        "Not established",
        "Full reproduction unavailable"
    ],
    [
        "Real-world safety guaranteed",
        "Not supported",
        "Simulation-only evidence"
    ],
    [
        "Novelty established",
        "Pending",
        "Full-text literature screening required"
    ]
], columns=[
    "claim", "evidence_status", "basis"
])

claims.to_csv(
    DOC / "research_claims_matrix.csv",
    index=False
)

assert len(list(FIG.glob("*.png"))) == 4
assert len(list(FIG.glob("*.pdf"))) == 4
assert len(list(FIG.glob("*.svg"))) == 4

for file, expected in source_hashes.items():

    assert hashlib.sha256(
        Path(file).read_bytes()
    ).hexdigest() == expected

report = {
    "new_publication_figures": 4,
    "exported_figure_files": 12,
    "literature_candidates": len(literature),
    "manuscript_evidence_draft_created": True,
    "research_claims_matrix_created": True,
    "original_evidence_unchanged": True,
    "full_text_literature_review_pending": True,
    "novelty_verified": False,
    "peer_review_completed": False,
    "implementation_checks_passed": True
}

(DOC / "publication_readiness.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print("STEP 49 PUBLICATION EVIDENCE PREPARATION COMPLETED")
