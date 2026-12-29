"""Generate realistic multi-page 10-K Annual Report PDFs locally via PyMuPDF.

Creates 6 structured PDFs (`Apple_2024_10K.pdf`, `Apple_2025_10K.pdf`,
`Microsoft_2024_10K.pdf`, `Microsoft_2025_10K.pdf`, `NVIDIA_2024_10K.pdf`,
`NVIDIA_2025_10K.pdf`) in `data/raw_pdfs/` with page-level headers, narrative
sections, and financial summary tables consistent with `data/financials.db`.
Users may also drop official SEC Form 10-K PDFs directly into `data/raw_pdfs/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src.config import PROJECT_ROOT
from src.ingestion.seed_sqlite import ANNUAL_METRICS, compute_derived_row

RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"

PAGE_CSS = """
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1a202c; }
h1 { font-size: 16pt; color: #0f2942; margin-bottom: 4pt; border-bottom: 1.5px solid #0f2942; padding-bottom: 4pt; }
h2 { font-size: 12.5pt; color: #1e4976; margin-top: 8pt; margin-bottom: 4pt; }
.meta { font-size: 9pt; color: #4a5568; margin-bottom: 10pt; }
p { margin-bottom: 8pt; text-align: left; }
ul { margin-top: 4pt; margin-bottom: 8pt; padding-left: 16pt; }
li { margin-bottom: 4pt; }
table { width: 100%; border-collapse: collapse; margin-top: 8pt; margin-bottom: 10pt; font-size: 9.2pt; }
th { background-color: #0f2942; color: #ffffff; text-align: left; padding: 5pt 6pt; border: 1px solid #cbd5e0; }
td { padding: 4.5pt 6pt; border: 1px solid #cbd5e0; }
tr:nth-child(even) td { background-color: #f7fafc; }
"""


@dataclass(frozen=True)
class FilingBlueprint:
    filename: str
    company: str
    ticker: str
    fiscal_year: int
    period_end: str
    pages: tuple[tuple[str, str], ...]


def _build_financial_table_html(ticker: str, up_to_year: int) -> str:
    """Build an HTML summary table sourced directly from `seed_sqlite` constants."""
    rows_html = []
    for m in ANNUAL_METRICS:
        if m.ticker != ticker or m.fiscal_year > up_to_year:
            continue
        (
            _,
            _,
            fy,
            period_end,
            rev,
            gp,
            gm_pct,
            op_inc,
            opm_pct,
            ni,
            nm_pct,
            rd,
            rd_pct,
            yoy_pct,
        ) = compute_derived_row(m)
        rows_html.append(
            f"<tr>"
            f"<td>FY{fy} ({period_end})</td>"
            f"<td>${rev:,.0f}M</td>"
            f"<td>${gp:,.0f}M ({gm_pct:.2f}%)</td>"
            f"<td>${op_inc:,.0f}M ({opm_pct:.2f}%)</td>"
            f"<td>${ni:,.0f}M ({nm_pct:.2f}%)</td>"
            f"<td>${rd:,.0f}M ({rd_pct:.2f}%)</td>"
            f"<td>{yoy_pct:+.2f}%</td>"
            f"</tr>"
        )

    return (
        "<table>"
        "<thead><tr>"
        "<th>Fiscal Year</th>"
        "<th>Revenue</th>"
        "<th>Gross Profit (Margin)</th>"
        "<th>Operating Income (Margin)</th>"
        "<th>Net Income (Margin)</th>"
        "<th>R&amp;D Spend (% Rev)</th>"
        "<th>YoY Rev Growth</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )


def _blueprints() -> list[FilingBlueprint]:
    return [
        # ---------------- APPLE ----------------
        FilingBlueprint(
            filename="Apple_2024_10K.pdf",
            company="Apple Inc.",
            ticker="AAPL",
            fiscal_year=2024,
            period_end="September 28, 2024",
            pages=(
                (
                    "Part I - Item 1. Business Overview",
                    """
                    <p>Apple Inc. designs, manufactures, and markets smartphones, personal computers, tablets,
                    wearables, and accessories, and sells a growing portfolio of related Services across digital
                    content, cloud storage, AppleCare, and payment platforms. Our active installed base exceeded
                    2.2 billion devices globally during fiscal year 2024.</p>
                    <h2>Core Ecosystem &amp; Vertical Integration</h2>
                    <p>Apple integrates proprietary silicon, operating systems (iOS, macOS, iPadOS, watchOS), and
                    developer APIs to deliver seamless cross-device experiences. In FY2024, Services reached
                    $96,169 million in net sales, providing recurring, high-margin revenue stability that partially
                    offset regional hardware cyclicality.</p>
                    """,
                ),
                (
                    "Strategic Priorities: Apple Intelligence &amp; Custom Silicon",
                    """
                    <p>In June 2024, Apple introduced Apple Intelligence, a personal intelligence system deeply
                    integrated into iOS 18, iPadOS 18, and macOS Sequoia. The architecture prioritizes on-device
                    inference powered by Neural Engine cores in A-series and M-series Apple Silicon, complemented
                    by Private Cloud Compute servers running custom Apple silicon for heavier generative tasks.</p>
                    <ul>
                      <li><strong>Privacy-First AI:</strong> Cryptographic verification ensures user prompts sent to
                      Private Cloud Compute are never stored or accessible to Apple.</li>
                      <li><strong>Silicon Differentiation:</strong> Transitioning the Mac lineup to M3 and M4 silicon
                      improved performance-per-watt and tightened hardware-software margins.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Supply Chain &amp; Geopolitical Exposure",
                    """
                    <p>Substantially all of Apple's final assembly and component manufacturing is concentrated in
                    Asia, primarily mainland China, India, and Vietnam. Leading-edge custom silicon fabrication
                    depends heavily on a single third-party foundry partner, TSMC, in Taiwan.</p>
                    <ul>
                      <li><strong>Foundry &amp; Packaging Concentration:</strong> Any disruption to advanced 3nm or
                      sub-3nm wafer capacity could delay flagship iPhone or Mac launches.</li>
                      <li><strong>Greater China &amp; Tariff Risk:</strong> Macroeconomic softness, intensified local
                      smartphone competition, and potential bilateral import tariffs expose Greater China revenue
                      and gross margins to volatility.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Antitrust &amp; Regulatory Scrutiny",
                    """
                    <p>Apple faces heightened global antitrust and platform-regulation enforcement targeting App Store
                    commissions, default browser/search placement, and ecosystem interoperability.</p>
                    <ul>
                      <li><strong>European Union Digital Markets Act (DMA):</strong> Mandates alternative app
                      distribution channels and third-party payment mechanisms in the EEA, introducing fee-structure
                      uncertainty and security risks from sideloading.</li>
                      <li><strong>U.S. DOJ &amp; Global Litigation:</strong> Ongoing antitrust lawsuits scrutinize
                      iPhone ecosystem practices and licensing agreements, which could materially alter Services
                      take-rates or search distribution revenue.</li>
                    </ul>
                    """,
                ),
                (
                    "Part II - Item 7. MD&amp;A: FY2024 Financial Performance &amp; R&amp;D",
                    """
                    <p>Total net sales rose 2.02% year-over-year in FY2024 from $383,285 million to $391,035 million,
                    led by Services expansion ($96,169 million) and record Mac/iPad silicon refreshes. Gross margin
                    expanded to 46.21% ($180,683 million) due to favorable Services mix and cost efficiencies.</p>
                    <p>Research and development expenses increased to $31,370 million (8.02% of revenue), reflecting
                    increased headcount and compute infrastructure supporting Apple Intelligence foundation models
                    and next-generation custom silicon. Net income of $93,736 million reflected a one-time EU State
                    Aid tax charge in Q4 FY2024.</p>
                    """,
                ),
                (
                    "Part II - Item 8. Consolidated Financial Summary (FY2023-FY2024)",
                    f"""
                    <p>Summary of audited consolidated operating performance (in USD millions, except percentages):</p>
                    {_build_financial_table_html("AAPL", 2024)}
                    <p>Apple maintained disciplined capital returns through share repurchases and dividends while
                    investing in supply-chain geographic diversification across India and Southeast Asia.</p>
                    """,
                ),
            ),
        ),
        FilingBlueprint(
            filename="Apple_2025_10K.pdf",
            company="Apple Inc.",
            ticker="AAPL",
            fiscal_year=2025,
            period_end="September 27, 2025",
            pages=(
                (
                    "Part I - Item 1. Business Overview",
                    """
                    <p>In fiscal year 2025 (ended September 27, 2025), Apple accelerated its platform strategy around
                    ubiquitous personal intelligence and recurring digital Services. Total net sales reached
                    $416,161 million, representing a 6.43% year-over-year increase over FY2024.</p>
                    <h2>Hardware &amp; Services Flywheel</h2>
                    <p>Services net sales surpassed $109,158 million in FY2025, driven by App Store billing, iCloud+
                    subscriptions, advertising, and Apple Pay adoption. Hardware upgrade demand strengthened as
                    consumers adopted Apple Intelligence-capable iPhone and M4-powered Mac devices.</p>
                    """,
                ),
                (
                    "Strategic Priorities: Scaling Private Cloud Compute &amp; India Manufacturing",
                    """
                    <p>During FY2025, Apple expanded multi-lingual Apple Intelligence features globally and scaled
                    custom Apple silicon Private Cloud Compute clusters without materially inflating third-party
                    cloud rent expenses.</p>
                    <ul>
                      <li><strong>Supply Chain Resilience:</strong> Apple increased iPhone assembly share in India and
                      expanded component sourcing in Vietnam and the United States to mitigate single-country tariff
                      concentration.</li>
                      <li><strong>Custom Modem &amp; Connectivity Silicon:</strong> Continued vertical integration of
                      wireless and neural silicon reduces third-party licensing royalties over the medium term.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Geopolitical, Tariff &amp; Foundry Risks",
                    """
                    <p>Management highlights ongoing exposure to international trade policies, export restrictions,
                    and concentrated semiconductor fabrication.</p>
                    <ul>
                      <li><strong>Tariff &amp; Trade Policy Volatility:</strong> New or retaliatory tariffs on consumer
                      electronics imported from China or other Asian manufacturing hubs could compress hardware
                      gross margins or force retail price adjustments.</li>
                      <li><strong>Leading-Edge Silicon Bottlenecks:</strong> Reliance on TSMC for 3nm and upcoming
                      2nm nodes leaves Apple vulnerable to fab capacity constraints, natural disasters, or
                      geopolitical instability in the Taiwan Strait.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Regulatory Mandates &amp; AI Competition",
                    """
                    <p>Regulatory actions in the European Union, United States, Japan, and South Korea continue to
                    challenge App Store business rules, default search partnerships, and proprietary hardware
                    interfaces.</p>
                    <ul>
                      <li><strong>Services Revenue Concentration Risk:</strong> Adverse rulings regarding search engine
                      distribution agreements or DMA compliance penalties could negatively affect high-margin
                      Services growth.</li>
                      <li><strong>Generative AI Competition:</strong> Competitors investing heavily in cloud-scale
                      frontier models may pressure Apple to accelerate AI capabilities while preserving strict
                      on-device privacy guarantees.</li>
                    </ul>
                    """,
                ),
                (
                    "Part II - Item 7. MD&amp;A: Margin Expansion &amp; R&amp;D Acceleration",
                    """
                    <p>In FY2025, gross profit grew to $195,201 million (46.91% gross margin), while operating
                    income climbed to $133,050 million (31.97% operating margin). Net income rebounded 19.49%
                    year-over-year to $112,010 million (26.91% net margin), normalizing past FY2024's one-time EU
                    tax assessment.</p>
                    <p>R&amp;D spending rose 10.14% to $34,550 million (8.30% of revenue), dedicated to foundation
                    model optimization, silicon architecture, and next-generation spatial and wearable computing.</p>
                    """,
                ),
                (
                    "Part II - Item 8. Consolidated Financial Summary (FY2023-FY2025)",
                    f"""
                    <p>Summary of consolidated operating performance across FY2023-FY2025 (in USD millions):</p>
                    {_build_financial_table_html("AAPL", 2025)}
                    <p>Management continues targeting a net-cash-neutral balance sheet over time through steady
                    dividend increases and opportunistic open-market share repurchases.</p>
                    """,
                ),
            ),
        ),
        # ---------------- MICROSOFT ----------------
        FilingBlueprint(
            filename="Microsoft_2024_10K.pdf",
            company="Microsoft Corporation",
            ticker="MSFT",
            fiscal_year=2024,
            period_end="June 30, 2024",
            pages=(
                (
                    "Part I - Item 1. Business Overview",
                    """
                    <p>Microsoft Corporation develops and supports software, cloud infrastructure, devices, and
                    solutions across three segments: Productivity and Business Processes, Intelligent Cloud, and
                    More Personal Computing. For fiscal year 2024 (ended June 30, 2024), total revenue reached
                    $245,122 million, up 15.67% from FY2023.</p>
                    <h2>Enterprise Cloud &amp; AI Leadership</h2>
                    <p>Intelligent Cloud generated $105,391 million in FY2024 revenue, propelled by Azure cloud
                    consumption, hybrid server offerings, and surging enterprise demand for hosted generative AI
                    inference and fine-tuning workloads.</p>
                    """,
                ),
                (
                    "Strategic Priorities: Azure AI, Copilot &amp; OpenAI Partnership",
                    """
                    <p>Microsoft embedded generative AI Copilots across Microsoft 365, GitHub, Dynamics 365, and
                    Security suites while expanding Azure OpenAI Service availability across global data center
                    regions.</p>
                    <ul>
                      <li><strong>Copilot Monetization:</strong> Enterprise seats for Microsoft 365 Copilot and
                      GitHub Copilot drove higher average revenue per user (ARPU) and multi-year cloud commitments.</li>
                      <li><strong>Custom AI Silicon &amp; Infrastructure:</strong> Microsoft deployed Azure Maia AI
                      accelerators and Cobalt Arm CPUs alongside NVIDIA GPU clusters to diversify compute supply.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: AI CapEx, Capacity &amp; Chip Constraints",
                    """
                    <p>Rapidly scaling cloud and AI infrastructure requires multi-billion-dollar capital commitments
                    well ahead of customer revenue realization.</p>
                    <ul>
                      <li><strong>Data Center Capacity &amp; Power Bottlenecks:</strong> Limited availability of
                      high-performance GPUs, high-bandwidth memory, grid power interconnects, and specialized cooling
                      could constrain near-term Azure AI revenue growth.</li>
                      <li><strong>Depreciation Headwinds:</strong> Elevated investments in servers and AI clusters
                      increase cloud cost of revenue and depreciation expense, pressuring gross margins if AI
                      utilization lags expectations.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Cybersecurity &amp; Regulatory Oversight",
                    """
                    <p>As a critical provider of global enterprise identity, cloud infrastructure, and productivity
                    software, Microsoft is a high-value target for nation-state and ransomware threat actors.</p>
                    <ul>
                      <li><strong>Secure Future Initiative:</strong> Following high-profile security incidents,
                      Microsoft prioritized engineering resources toward zero-trust security hardening, potentially
                      slowing feature velocity in select legacy products.</li>
                      <li><strong>Antitrust &amp; AI Governance:</strong> Regulatory bodies in the U.S., UK, and EU
                      scrutinize cloud licensing practices, bundling of Teams, and Microsoft's strategic alignment
                      with OpenAI.</li>
                    </ul>
                    """,
                ),
                (
                    "Part II - Item 7. MD&amp;A: Operating Leverage &amp; R&amp;D Investment",
                    """
                    <p>Operating income grew 23.62% in FY2024 to $109,433 million, lifting operating margin from
                    41.77% in FY2023 to 44.64% in FY2024 through disciplined headcount management and commercial
                    cloud scale. Net income reached $88,136 million (35.96% net margin).</p>
                    <p>Research and development expenses totaled $29,510 million (12.04% of revenue), focused on
                    cloud platform architecture, Copilot orchestration, security engineering, and foundation model
                    research.</p>
                    """,
                ),
                (
                    "Part II - Item 8. Consolidated Financial Summary (FY2023-FY2024)",
                    f"""
                    <p>Summary of consolidated operating results (in USD millions, except percentages):</p>
                    {_build_financial_table_html("MSFT", 2024)}
                    <p>Microsoft balanced aggressive AI data center capital expenditures with ongoing dividends and
                    share repurchases backed by strong operating cash flow.</p>
                    """,
                ),
            ),
        ),
        FilingBlueprint(
            filename="Microsoft_2025_10K.pdf",
            company="Microsoft Corporation",
            ticker="MSFT",
            fiscal_year=2025,
            period_end="June 30, 2025",
            pages=(
                (
                    "Part I - Item 1. Business Overview",
                    """
                    <p>In fiscal year 2025 (ended June 30, 2025), Microsoft delivered $281,724 million in total
                    revenue, growing 14.93% year-over-year. Strong enterprise adoption of Azure cloud services,
                    AI workloads, and Microsoft 365 commercial seats drove double-digit top-line expansion.</p>
                    <h2>Segment Evolution &amp; Commercial Cloud</h2>
                    <p>Following segment reporting refinements in FY2025 that aligned commercial Microsoft 365 and
                    Copilot workloads under Productivity and Business Processes, Intelligent Cloud recorded $106,324
                    million in revenue anchored by Azure infrastructure and data platform growth.</p>
                    """,
                ),
                (
                    "Strategic Priorities: Autonomous Agents &amp; Sovereign Cloud",
                    """
                    <p>Microsoft expanded its AI stack from assistive Copilots to autonomous enterprise agents via
                    Copilot Studio and Azure AI Foundry, enabling customers to orchestrate multi-model workflows
                    grounded in organizational data.</p>
                    <ul>
                      <li><strong>Multi-Model Ecosystem:</strong> Azure AI Foundry added open-weight and frontier
                      models alongside OpenAI models, reducing single-model dependency.</li>
                      <li><strong>Global Footprint Expansion:</strong> New hyperscale regions and sovereign cloud
                      partnerships addressed European and public-sector data residency requirements.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Capital Intensity &amp; AI ROI Uncertainty",
                    """
                    <p>Microsoft's sustained surge in data center construction and AI hardware procurement creates
                    heightened capital intensity and return-on-investment execution risks.</p>
                    <ul>
                      <li><strong>Margin Compression from Infrastructure Scale:</strong> Rising depreciation on
                      short-lived GPU servers and higher energy costs slightly compressed gross margin percentage
                      from 69.76% in FY2024 to 68.82% in FY2025.</li>
                      <li><strong>Supply &amp; Power Constraints:</strong> Delays in substation permitting or
                      specialized liquid-cooled rack delivery can shift Azure revenue recognition across quarters.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: OpenAI Dependency, Competition &amp; Cyber Risk",
                    """
                    <p>Intense competition from hyperscale cloud rivals (AWS, Google Cloud) and emerging AI-native
                    software vendors challenges Microsoft's pricing power and customer retention.</p>
                    <ul>
                      <li><strong>Strategic Partner Alignment:</strong> Shifts in OpenAI's corporate governance,
                      compute exclusivity, or intellectual property terms could affect Microsoft's competitive
                      differentiation.</li>
                      <li><strong>Cybersecurity &amp; Regulatory Compliance:</strong> Zero-day vulnerabilities or
                      non-compliance with the EU AI Act and cloud competition mandates could result in fines or
                      reputational harm.</li>
                    </ul>
                    """,
                ),
                (
                    "Part II - Item 7. MD&amp;A: Operating Margin Resilience &amp; R&amp;D Spend",
                    """
                    <p>Despite heavier cloud depreciation, operating income rose 17.45% to $128,528 million,
                    expanding operating margin to 45.62% in FY2025 through operating expense discipline and high
                    software gross margins. Net income crossed $101,832 million (36.15% net margin).</p>
                    <p>Research and development investment increased 10.09% to $32,488 million (11.53% of revenue),
                    prioritizing Azure AI Foundry, custom silicon optimization, and Secure Future Initiative
                    platform protections.</p>
                    """,
                ),
                (
                    "Part II - Item 8. Consolidated Financial Summary (FY2023-FY2025)",
                    f"""
                    <p>Summary of consolidated operating results across FY2023-FY2025 (in USD millions):</p>
                    {_build_financial_table_html("MSFT", 2025)}
                    <p>Microsoft remains committed to pacing capital expenditures in alignment with contracted cloud
                    backlog and remaining performance obligations.</p>
                    """,
                ),
            ),
        ),
        # ---------------- NVIDIA ----------------
        FilingBlueprint(
            filename="NVIDIA_2024_10K.pdf",
            company="NVIDIA Corporation",
            ticker="NVDA",
            fiscal_year=2024,
            period_end="January 28, 2024",
            pages=(
                (
                    "Part I - Item 1. Business Overview",
                    """
                    <p>NVIDIA Corporation pioneered accelerated computing to tackle workloads beyond the reach of
                    general-purpose CPUs. In fiscal year 2024 (ended January 28, 2024), total revenue surged
                    125.85% year-over-year from $26,974 million to $60,922 million, marking a historic inflection
                    driven by generative AI infrastructure buildouts.</p>
                    <h2>Full-Stack Computing &amp; CUDA Moat</h2>
                    <p>NVIDIA combines GPUs, high-speed interconnects (NVLink, InfiniBand), and the CUDA software
                    platform with domain libraries (TensorRT, cuDNN, NIM), creating a deeply entrenched developer
                    ecosystem across cloud service providers and enterprises.</p>
                    """,
                ),
                (
                    "Strategic Priorities: Hopper Architecture &amp; Data Center Expansion",
                    """
                    <p>Data Center segment revenue more than tripled to $47,525 million in FY2024, propelled by
                    demand for the NVIDIA Hopper (H100) Tensor Core GPU architecture and HGX systems.</p>
                    <ul>
                      <li><strong>Annual Product Cadence:</strong> Management shifted to an annual data center
                      architecture cadence to stay ahead of surging model parameter counts and inference latency
                      demands.</li>
                      <li><strong>Software &amp; Enterprise AI:</strong> NVIDIA AI Enterprise recurring software
                      licenses began scaling as Fortune 500 enterprises moved from pilots to production RAG and
                      fine-tuning deployments.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: U.S. Export Controls &amp; Foundry Dependence",
                    """
                    <p>NVIDIA operates a fabless business model and faces severe geopolitical and supply-chain
                    concentration risks.</p>
                    <ul>
                      <li><strong>U.S. Export Controls on China:</strong> Expanded U.S. government licensing
                      requirements in October 2023 restricted shipments of A100, H100, A800, and H800 accelerators
                      to China and other restricted jurisdictions, sharply reducing China Data Center revenue share.</li>
                      <li><strong>TSMC &amp; CoWoS Packaging Bottlenecks:</strong> Advanced wafer fabrication and
                      Chip-on-Wafer-on-Substrate (CoWoS) advanced packaging rely almost exclusively on TSMC, alongside
                      concentrated HBM3 memory supply.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Customer Concentration &amp; Custom Silicon",
                    """
                    <p>A substantial portion of NVIDIA's Data Center revenue originates from a small group of major
                    cloud service providers and consumer internet companies.</p>
                    <ul>
                      <li><strong>Hyperscaler Custom ASICs:</strong> Major cloud customers are designing proprietary
                      in-house AI accelerators (e.g., TPUs, Trainium, Maia), which could capture internal training
                      or inference workloads over time.</li>
                      <li><strong>Demand Visibility &amp; Inventory Cycles:</strong> Rapid transitions between GPU
                      generations create supply-commitment and inventory-obsolescence exposure if hyperscaler capex
                      pauses.</li>
                    </ul>
                    """,
                ),
                (
                    "Part II - Item 7. MD&amp;A: Exceptional Margin Expansion &amp; R&amp;D",
                    """
                    <p>Gross margin jumped from 56.93% in FY2023 to 72.72% ($44,301 million) in FY2024 as high-margin
                    Data Center systems dominated the product mix. Operating income surged nearly eight-fold to
                    $32,972 million (54.12% operating margin), and net income reached $29,760 million.</p>
                    <p>R&amp;D expenditures grew to $8,675 million (14.24% of revenue) to fund the next-generation
                    Blackwell architecture, NVLink switching fabrics, and CUDA software libraries.</p>
                    """,
                ),
                (
                    "Part II - Item 8. Consolidated Financial Summary (FY2023-FY2024)",
                    f"""
                    <p>Summary of consolidated operating performance (in USD millions, except percentages):</p>
                    {_build_financial_table_html("NVDA", 2024)}
                    <p>Strong free cash flow generation enabled $9.5 billion in share repurchases during FY2024
                    while funding long-term wafer and HBM supply commitments.</p>
                    """,
                ),
            ),
        ),
        FilingBlueprint(
            filename="NVIDIA_2025_10K.pdf",
            company="NVIDIA Corporation",
            ticker="NVDA",
            fiscal_year=2025,
            period_end="January 26, 2025",
            pages=(
                (
                    "Part I - Item 1. Business Overview",
                    """
                    <p>In fiscal year 2025 (ended January 26, 2025), NVIDIA delivered record total revenue of
                    $130,497 million, an extraordinary 114.20% year-over-year increase over FY2024. Data Center
                    revenue reached $115,186 million, establishing AI factories as a foundational global compute
                    category.</p>
                    <h2>Rack-Scale AI Infrastructure</h2>
                    <p>NVIDIA evolved from selling discrete GPUs to delivering rack-scale systems such as GB200 NVL72,
                    integrating Grace CPUs, Blackwell GPUs, fifth-generation NVLink, liquid cooling architectures,
                    and Spectrum-X Ethernet networking.</p>
                    """,
                ),
                (
                    "Strategic Priorities: Blackwell Ramp, Inference &amp; Sovereign AI",
                    """
                    <p>FY2025 marked the initial production ramp of the Blackwell architecture alongside sustained
                    demand for Hopper H200 systems across training, post-training reasoning, and low-latency
                    inference workloads.</p>
                    <ul>
                      <li><strong>Reasoning &amp; Test-Time Compute:</strong> Multi-step reasoning models increased
                      inference token compute intensity, driving demand for Blackwell's FP4 tensor capabilities.</li>
                      <li><strong>Sovereign AI &amp; Enterprise Verticals:</strong> National governments, telecom
                      operators, and industrial robotics/autonomous vehicle teams expanded diversified demand beyond
                      U.S. hyperscalers.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Export Restrictions &amp; Blackwell Execution",
                    """
                    <p>Regulatory headwinds and complex next-generation manufacturing ramps represent primary
                    operational risks entering FY2026.</p>
                    <ul>
                      <li><strong>Tightened U.S. Export Controls &amp; AI Diffusion Rules:</strong> Additional U.S.
                      export restrictions further constrained advanced AI chip sales into China and introduced global
                      compute-cap tiers that require complex compliance tracking.</li>
                      <li><strong>Blackwell Yield &amp; Rack-Scale Complexity:</strong> Transitioning to dual-die
                      Blackwell packages, CoWoS-L advanced packaging, and liquid-cooled NVL72 racks caused initial
                      engineering yield adjustments and temporary margin pressure during early ramp quarters.</li>
                    </ul>
                    """,
                ),
                (
                    "Part I - Item 1A. Risk Factors: Hyperscaler Concentration &amp; Competition",
                    """
                    <p>Direct and indirect purchases by a handful of large cloud providers remained highly
                    concentrated in FY2025.</p>
                    <ul>
                      <li><strong>In-House Cloud Accelerators &amp; AMD/Custom Competition:</strong> Cloud providers
                      continue scaling internal ASICs for inference cost optimization, while rival GPU vendors compete
                      aggressively on open-source software stacks.</li>
                      <li><strong>Supply Commitment Exposure:</strong> Multi-billion-dollar non-cancellable
                      purchase obligations for HBM3e memory and foundry capacity could reduce profitability if AI
                      infrastructure spending moderates abruptly.</li>
                    </ul>
                    """,
                ),
                (
                    "Part II - Item 7. MD&amp;A: Record Profitability &amp; R&amp;D Velocity",
                    """
                    <p>Gross profit climbed to $97,858 million in FY2025 (74.99% gross margin), even while absorbing
                    Blackwell initial ramp costs. Operating income reached $81,453 million (62.42% operating
                    margin), and net income surged 144.89% year-over-year to $72,880 million (55.85% net margin).</p>
                    <p>Research and development investment accelerated 48.86% to $12,914 million (9.90% of revenue),
                    funding post-Blackwell architectures (Rubin), NVLink interconnects, Omniverse physical AI, and
                    CUDA-X vertical libraries.</p>
                    """,
                ),
                (
                    "Part II - Item 8. Consolidated Financial Summary (FY2023-FY2025)",
                    f"""
                    <p>Summary of consolidated operating performance across FY2023-FY2025 (in USD millions):</p>
                    {_build_financial_table_html("NVDA", 2025)}
                    <p>NVIDIA returned substantial excess cash via share repurchases while preserving liquidity to
                    secure leading-edge semiconductor capacity and software ecosystem expansion.</p>
                    """,
                ),
            ),
        ),
    ]


def generate_pdfs(output_dir: Path = RAW_PDF_DIR) -> list[Path]:
    """Render each FilingBlueprint to a clean multi-page PDF via PyMuPDF."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_paths: list[Path] = []

    for bp in _blueprints():
        doc = pymupdf.open()
        total_pages = len(bp.pages)

        for idx, (section_title, body_html) in enumerate(bp.pages, start=1):
            page = doc.new_page(width=595, height=842)  # A4 portrait
            rect = pymupdf.Rect(42, 42, 553, 785)
            html = f"""
            <style>{PAGE_CSS}</style>
            <body>
              <h1>{bp.company} ({bp.ticker}) - FY{bp.fiscal_year} Form 10-K Briefing</h1>
              <div class="meta">
                Fiscal Year Ended {bp.period_end} | {section_title} | Document: {bp.filename}
              </div>
              <h2>{section_title}</h2>
              {body_html}
            </body>
            """
            page.insert_htmlbox(rect, html)

            footer_text = f"{bp.company} ({bp.ticker}) | FY{bp.fiscal_year} Form 10-K | Page {idx} of {total_pages}"
            page.insert_text(
                (42, 815),
                footer_text,
                fontsize=8.5,
                color=(0.35, 0.4, 0.48),
            )

        out_path = output_dir / bp.filename
        doc.save(out_path)
        doc.close()
        generated_paths.append(out_path)

    return generated_paths


if __name__ == "__main__":
    paths = generate_pdfs()
    print(f"Generated {len(paths)} sample 10-K PDFs in {RAW_PDF_DIR}:")
    for p in paths:
        print(f" - {p.name}")
