"""
app.py — TVM Agent: Agentic AI for Aspiring Actuaries
======================================================
Streamlit Community Cloud deployment target.

Features:
  - Natural language FM query interface (Claude-powered agent)
  - Equation of value timeline visualizer
  - PV, FV, PMT, N solvers
  - Interest rate conversions (i, d, δ, i^(m), d^(m))
  - Force of interest calculations
  - Amortization schedules
  - Outstanding balance (prospective method)
  - Equation of value problems
"""

import asyncio
import json
import math
import os
import re
import time

import anthropic
import streamlit as st

from tvm_tools import (
    solve_pv, solve_fv, solve_pmt, solve_n,
    convert_interest_rate,
    amortization_schedule, outstanding_balance, interest_paid_between,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="TVM Agent · Actuarial FM",
    page_icon="⟨ψ⟩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* Base palette */
  :root {
    --bg:        #0d1117;
    --surface:   #161b22;
    --border:    #21262d;
    --amber:     #d4a017;
    --amber-dim: #8a6800;
    --text:      #e6edf3;
    --muted:     #7d8590;
    --green:     #3fb950;
    --red:       #f85149;
    --blue:      #58a6ff;
    --mono:      'JetBrains Mono', 'Fira Code', 'Courier New', monospace;
  }

  /* Global */
  .stApp { background: var(--bg); color: var(--text); }
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Hide default streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

  /* Header strip */
  .tvm-header {
    border-bottom: 1px solid var(--amber);
    padding-bottom: 0.75rem;
    margin-bottom: 1.5rem;
  }
  .tvm-header h1 {
    font-family: var(--mono);
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--amber);
    letter-spacing: -0.5px;
    margin: 0;
  }
  .tvm-header .subtitle {
    color: var(--muted);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 2px;
  }

  /* Chat bubbles */
  .chat-user {
    background: #1c2128;
    border-left: 3px solid var(--amber);
    border-radius: 0 6px 6px 0;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.92rem;
  }
  .chat-agent {
    background: #0f1923;
    border-left: 3px solid var(--blue);
    border-radius: 0 6px 6px 0;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.92rem;
    line-height: 1.65;
  }
  .chat-tool {
    background: #0d1a0d;
    border-left: 3px solid var(--green);
    border-radius: 0 6px 6px 0;
    padding: 0.5rem 1rem;
    margin: 0.25rem 0;
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--green);
  }

  /* Result cards */
  .result-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin-top: 0.5rem;
  }
  .result-card .label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 2px;
  }
  .result-card .value {
    font-family: var(--mono);
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--amber);
  }
  .result-card .sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 4px;
  }

  /* Sidebar sections */
  .sidebar-section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
  }
  .sidebar-section h4 {
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--amber);
    margin: 0 0 0.5rem 0;
  }

  /* Amortization table */
  .amort-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 0.8rem;
  }
  .amort-table th {
    color: var(--amber);
    border-bottom: 1px solid var(--amber-dim);
    padding: 4px 8px;
    text-align: right;
    font-weight: 600;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .amort-table th:first-child { text-align: center; }
  .amort-table td {
    padding: 4px 8px;
    text-align: right;
    border-bottom: 1px solid #1a2230;
    color: var(--text);
  }
  .amort-table td:first-child { text-align: center; color: var(--muted); }
  .amort-table tr:hover td { background: #161b22; }
  .amort-table tr.highlight td { color: var(--green); }

  /* Input overrides */
  .stTextInput input, .stTextArea textarea, .stNumberInput input, .stSelectbox select {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
  }
  .stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--amber) !important;
    box-shadow: 0 0 0 2px rgba(212,160,23,0.15) !important;
  }

  /* Button overrides */
  .stButton button {
    background: var(--amber) !important;
    color: #0d1117 !important;
    border: none !important;
    font-weight: 700 !important;
    font-family: var(--mono) !important;
    letter-spacing: 0.04em;
    border-radius: 4px !important;
  }
  .stButton button:hover {
    background: #f0b820 !important;
  }

  /* Timeline SVG container */
  .timeline-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    margin-top: 0.75rem;
    overflow-x: auto;
  }

  /* Tag pills */
  .pill {
    display: inline-block;
    background: var(--amber-dim);
    color: var(--amber);
    border-radius: 3px;
    padding: 1px 6px;
    font-size: 0.7rem;
    font-family: var(--mono);
    margin-right: 4px;
  }

  /* Formula block */
  .formula {
    font-family: var(--mono);
    background: #070d14;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.4rem 0.75rem;
    font-size: 0.82rem;
    color: var(--blue);
    margin: 0.5rem 0;
    display: inline-block;
  }

  /* Streamlit tabs */
  .stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .stTabs [data-baseweb="tab"] {
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
  }
  .stTabs [aria-selected="true"] {
    color: var(--amber) !important;
    border-bottom-color: var(--amber) !important;
  }
</style>
""", unsafe_allow_html=True)

# ── Tool registry ─────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "solve_pv",
        "description": "Present value of a single future cash flow. PV = FV·v^n where v=1/(1+i).",
        "input_schema": {
            "type": "object",
            "properties": {
                "fv": {"type": "number", "description": "Future amount (positive)"},
                "i":  {"type": "number", "description": "Effective interest rate per period as decimal (e.g. 0.08 for 8%)"},
                "n":  {"type": "integer", "description": "Number of periods"},
            },
            "required": ["fv", "i", "n"],
        },
    },
    {
        "name": "solve_fv",
        "description": "Future value of a single present cash flow. FV = PV·(1+i)^n.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pv": {"type": "number", "description": "Present amount (positive)"},
                "i":  {"type": "number", "description": "Effective interest rate per period as decimal"},
                "n":  {"type": "integer", "description": "Number of periods"},
            },
            "required": ["pv", "i", "n"],
        },
    },
    {
        "name": "solve_pmt",
        "description": "Level payment for a loan or annuity-immediate. PMT = PV / a(n,i). Also returns total paid and total interest.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pv": {"type": "number", "description": "Loan amount or annuity present value"},
                "i":  {"type": "number", "description": "Effective interest rate per period as decimal"},
                "n":  {"type": "integer", "description": "Number of payment periods"},
            },
            "required": ["pv", "i", "n"],
        },
    },
    {
        "name": "solve_n",
        "description": "Number of periods for PV to grow to FV. n = ln(FV/PV) / ln(1+i).",
        "input_schema": {
            "type": "object",
            "properties": {
                "pv": {"type": "number", "description": "Present value (positive)"},
                "fv": {"type": "number", "description": "Target future value (> pv)"},
                "i":  {"type": "number", "description": "Effective interest rate per period as decimal (must be > 0)"},
            },
            "required": ["pv", "fv", "i"],
        },
    },
    {
        "name": "convert_interest_rate",
        "description": (
            "Convert between interest rate forms: effective annual (i), "
            "annual discount rate (d), force of interest/delta (δ), "
            "nominal convertible m-thly (i^(m)), nominal discount m-thly (d^(m)). "
            "All conversions route through effective annual i."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "rate":      {"type": "number", "description": "Rate as decimal (e.g. 0.12 for 12%)"},
                "from_type": {"type": "string", "enum": ["i","d","delta","i^m","d^m"], "description": "Source rate type"},
                "to_type":   {"type": "string", "enum": ["i","d","delta","i^m","d^m"], "description": "Target rate type"},
                "frequency": {"type": "integer", "description": "m (compounding frequency) required for i^m or d^m", "default": 1},
            },
            "required": ["rate", "from_type", "to_type"],
        },
    },
    {
        "name": "amortization_schedule",
        "description": "Full period-by-period amortization schedule. Returns PMT, total interest, total paid, and each period's payment/interest/principal/balance.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pv":  {"type": "number", "description": "Loan principal"},
                "i":   {"type": "number", "description": "Annual effective rate as decimal"},
                "n":   {"type": "integer", "description": "Number of periods"},
                "pmt": {"type": "number", "description": "Override payment amount (optional)"},
            },
            "required": ["pv", "i", "n"],
        },
    },
    {
        "name": "outstanding_balance",
        "description": "Outstanding loan balance after k payments using the prospective method. B_k = PMT · a(n-k, i).",
        "input_schema": {
            "type": "object",
            "properties": {
                "pv": {"type": "number", "description": "Original loan amount"},
                "i":  {"type": "number", "description": "Annual effective rate as decimal"},
                "n":  {"type": "integer", "description": "Total number of payments"},
                "k":  {"type": "integer", "description": "Number of payments already made"},
                "pmt":{"type": "number", "description": "Override payment (optional)"},
            },
            "required": ["pv", "i", "n", "k"],
        },
    },
    {
        "name": "interest_paid_between",
        "description": "Interest paid between payments k1+1 and k2 inclusive. Also returns principal paid and balances at k1 and k2.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pv": {"type": "number", "description": "Original loan amount"},
                "i":  {"type": "number", "description": "Annual effective rate as decimal"},
                "n":  {"type": "integer", "description": "Total number of payments"},
                "k1": {"type": "integer", "description": "Start period (exclusive)"},
                "k2": {"type": "integer", "description": "End period (inclusive)"},
                "pmt":{"type": "number", "description": "Override payment (optional)"},
            },
            "required": ["pv", "i", "n", "k1", "k2"],
        },
    },
]

TOOL_FN_MAP = {
    "solve_pv": solve_pv,
    "solve_fv": solve_fv,
    "solve_pmt": solve_pmt,
    "solve_n": solve_n,
    "convert_interest_rate": convert_interest_rate,
    "amortization_schedule": amortization_schedule,
    "outstanding_balance": outstanding_balance,
    "interest_paid_between": interest_paid_between,
}

SYSTEM_PROMPT = """\
You are an expert financial mathematics engine for actuarial students preparing for SOA Exam FM.

You have access to precise Python tools for all TVM calculations. ALWAYS use them — never compute by hand.

Core rules:
1. Interest rates: ALWAYS pass as decimals (0.08 for 8%). If user says "8%", convert to 0.08 before tool calls.
2. Use SOA FM notation in explanations: PV, FV, PMT, a(n,i), ä(n,i), v=1/(1+i), δ, i^(m), d^(m).
3. Format monetary results clearly. Show formulas used.
4. For equation of value problems: identify the comparison date, move all cash flows to it, then solve.
5. Force of interest δ = ln(1+i). Use convert_interest_rate with to_type="delta".
6. For multi-part questions, call tools in sequence and synthesize the final answer.
7. If the query involves nominal rates (e.g. "12% compounded monthly"), first convert to effective before TVM calcs.
8. Always state units (years, months) and compounding basis in your answer.

When showing rate conversions, always show:
- The formula used
- The intermediate effective annual rate
- The final converted rate as both decimal and percentage

Be precise, concise, and pedagogically clear for an actuarial exam context.
"""

# ── Anthropic client ──────────────────────────────────────────────────────────

@st.cache_resource
def get_client():
    api_key = os.environ.get("ANTHROPIC_API_KEY") or st.secrets.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return None
    return anthropic.Anthropic(api_key=api_key)


def call_tool(name: str, inputs: dict) -> dict:
    fn = TOOL_FN_MAP.get(name)
    if not fn:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**inputs)
    except Exception as e:
        return {"error": str(e)}


def run_agent(query: str, history: list) -> tuple[str, list]:
    """Run the TVM agent with tool use. Returns (final_text, tool_calls_log)."""
    client = get_client()
    if not client:
        return "❌ ANTHROPIC_API_KEY not set.", []

    messages = []
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": query})

    tool_log = []
    max_iter = 10

    for _ in range(max_iter):
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Collect assistant content
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            text = "".join(b.text for b in response.content if hasattr(b, "text"))
            return text, tool_log

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    inputs = dict(block.input)
                    result = call_tool(block.name, inputs)
                    tool_log.append({
                        "tool": block.name,
                        "inputs": inputs,
                        "result": result,
                    })
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })
            messages.append({"role": "user", "content": tool_results})
        else:
            break

    return "[Max iterations reached]", tool_log


# ── Timeline SVG ──────────────────────────────────────────────────────────────

def render_timeline_svg(pv=None, fv=None, pmt=None, n=None, i=None, cf_times=None, cf_amounts=None):
    """Render a cash-flow timeline as SVG."""
    W, H = 700, 180
    MARGIN_L, MARGIN_R = 60, 60
    AXIS_Y = 110
    ARROW_Y = AXIS_Y - 5

    n_periods = n if n and n > 0 else 5
    n_periods = min(n_periods, 20)

    svg_parts = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;max-width:{W}px;font-family:JetBrains Mono,monospace">',
        # axis line
        f'<line x1="{MARGIN_L}" y1="{AXIS_Y}" x2="{W-MARGIN_R}" y2="{AXIS_Y}" '
        f'stroke="#d4a017" stroke-width="2"/>',
        # arrow head
        f'<polygon points="{W-MARGIN_R},{AXIS_Y} {W-MARGIN_R-10},{AXIS_Y-5} {W-MARGIN_R-10},{AXIS_Y+5}" fill="#d4a017"/>',
        # "t" label
        f'<text x="{W-MARGIN_R+8}" y="{AXIS_Y+5}" fill="#d4a017" font-size="13" font-style="italic">t</text>',
    ]

    timeline_w = W - MARGIN_L - MARGIN_R - 15
    tick_spacing = timeline_w / max(n_periods, 1)

    # draw ticks
    for k in range(n_periods + 1):
        x = MARGIN_L + k * tick_spacing
        svg_parts.append(
            f'<line x1="{x:.1f}" y1="{AXIS_Y-6}" x2="{x:.1f}" y2="{AXIS_Y+6}" '
            f'stroke="#7d8590" stroke-width="1.5"/>'
        )
        svg_parts.append(
            f'<text x="{x:.1f}" y="{AXIS_Y+22}" fill="#7d8590" font-size="11" text-anchor="middle">{k}</text>'
        )

    # PV arrow (down at t=0)
    if pv is not None:
        x0 = MARGIN_L
        svg_parts += [
            f'<line x1="{x0:.1f}" y1="{AXIS_Y-8}" x2="{x0:.1f}" y2="{AXIS_Y-55}" '
            f'stroke="#f85149" stroke-width="2" stroke-dasharray="4,2"/>',
            f'<polygon points="{x0:.1f},{AXIS_Y-8} {x0-5:.1f},{AXIS_Y-22} {x0+5:.1f},{AXIS_Y-22}" fill="#f85149"/>',
            f'<text x="{x0:.1f}" y="{AXIS_Y-60}" fill="#f85149" font-size="11" text-anchor="middle" font-weight="600">PV</text>',
            f'<text x="{x0:.1f}" y="{AXIS_Y-45}" fill="#f85149" font-size="10" text-anchor="middle">{pv:,.0f}</text>',
        ]

    # FV arrow (up at t=n)
    if fv is not None:
        xn = MARGIN_L + n_periods * tick_spacing
        svg_parts += [
            f'<line x1="{xn:.1f}" y1="{AXIS_Y+8}" x2="{xn:.1f}" y2="{AXIS_Y+55}" '
            f'stroke="#3fb950" stroke-width="2" stroke-dasharray="4,2"/>',
            f'<polygon points="{xn:.1f},{AXIS_Y+8} {xn-5:.1f},{AXIS_Y+22} {xn+5:.1f},{AXIS_Y+22}" fill="#3fb950"/>',
            f'<text x="{xn:.1f}" y="{AXIS_Y+70}" fill="#3fb950" font-size="11" text-anchor="middle" font-weight="600">FV</text>',
            f'<text x="{xn:.1f}" y="{AXIS_Y+82}" fill="#3fb950" font-size="10" text-anchor="middle">{fv:,.0f}</text>',
        ]

    # PMT arrows (up at t=1 to t=n)
    if pmt is not None and n_periods > 0:
        for k in range(1, n_periods + 1):
            xk = MARGIN_L + k * tick_spacing
            svg_parts += [
                f'<line x1="{xk:.1f}" y1="{AXIS_Y+8}" x2="{xk:.1f}" y2="{AXIS_Y+45}" '
                f'stroke="#58a6ff" stroke-width="1.5"/>',
                f'<polygon points="{xk:.1f},{AXIS_Y+8} {xk-4:.1f},{AXIS_Y+20} {xk+4:.1f},{AXIS_Y+20}" fill="#58a6ff"/>',
            ]
        mid_k = n_periods // 2
        xm = MARGIN_L + mid_k * tick_spacing
        svg_parts.append(
            f'<text x="{xm:.1f}" y="{AXIS_Y+62}" fill="#58a6ff" font-size="11" '
            f'text-anchor="middle">PMT = {pmt:,.2f} × {n_periods}</text>'
        )

    # i label
    if i is not None:
        svg_parts.append(
            f'<text x="{MARGIN_L + timeline_w/2:.1f}" y="18" fill="#d4a017" '
            f'font-size="12" text-anchor="middle">i = {i*100:.4g}% per period</text>'
        )

    # legend
    legend_items = [
        ("#f85149", "PV (outflow)"),
        ("#3fb950", "FV (inflow)"),
        ("#58a6ff", "PMT"),
    ]
    lx = W - MARGIN_R - 130
    for idx, (color, label) in enumerate(legend_items):
        ly = 10 + idx * 16
        svg_parts += [
            f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{color}" rx="2"/>',
            f'<text x="{lx+14}" y="{ly+9}" fill="#7d8590" font-size="10">{label}</text>',
        ]

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


# ── Amort table HTML ──────────────────────────────────────────────────────────

def amort_table_html(schedule: list, highlight_k: int = None) -> str:
    rows = []
    for row in schedule:
        hl = ' class="highlight"' if row["period"] == highlight_k else ""
        rows.append(
            f'<tr{hl}>'
            f'<td>{row["period"]}</td>'
            f'<td>{row["payment"]:,.2f}</td>'
            f'<td>{row["interest"]:,.2f}</td>'
            f'<td>{row["principal"]:,.2f}</td>'
            f'<td>{row["balance"]:,.2f}</td>'
            f'</tr>'
        )
    return f"""
    <table class="amort-table">
      <thead><tr>
        <th>Period</th><th>Payment</th><th>Interest</th><th>Principal</th><th>Balance</th>
      </tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>"""


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-section">
          <h4>⟨ψ⟩ TVM Agent</h4>
          <div style="font-size:0.78rem;color:#7d8590;line-height:1.6">
            Agentic AI for Aspiring Actuaries<br>
            SOA Exam FM · Financial Mathematics
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="sidebar-section">
          <h4>Quick Prompts</h4>
        </div>
        """, unsafe_allow_html=True)

        prompts = [
            ("PV", "What is the PV of ₹50,000 in 5 years at 7% effective?"),
            ("FV", "Accumulate ₹20,000 for 10 years at 8% effective."),
            ("PMT", "Annual PMT on a ₹500,000 loan at 9% over 5 years."),
            ("N", "How many years to double at 6% effective?"),
            ("Rate Conv", "Convert nominal 12% p.a. monthly to annual effective."),
            ("Force δ", "Find the force of interest equivalent to 8% effective."),
            ("Amort", "Full amortization: ₹200,000 at 7% over 4 years."),
            ("Balance", "₹800,000 at 7.5% over 15 years. Balance after 8 payments?"),
            ("EoV", "Equation of value: ₹1000 now + ₹2000 in 3 years = X in 5 years at 6%."),
            ("d^m", "Convert 9% effective to d^(4) (nominal discount quarterly)."),
        ]

        for tag, prompt in prompts:
            if st.button(f"[{tag}]  {prompt[:42]}...", key=f"qp_{tag}", use_container_width=True):
                st.session_state.pending_prompt = prompt

        st.markdown("---")
        st.markdown("""
        <div class="sidebar-section">
          <h4>Rate Types (SOA FM)</h4>
          <div style="font-size:0.76rem;color:#7d8590;line-height:1.9;font-family:monospace">
            <span style="color:#d4a017">i</span>     — effective annual<br>
            <span style="color:#d4a017">d</span>     — annual discount<br>
            <span style="color:#d4a017">δ</span>     — force of interest<br>
            <span style="color:#d4a017">i^(m)</span> — nominal, m-thly<br>
            <span style="color:#d4a017">d^(m)</span> — nominal discount
          </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🗑 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.tool_logs = []
            st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()

    st.markdown("""
    <div class="tvm-header">
      <h1>⟨ψ⟩ TVM Agent</h1>
      <div class="subtitle">SOA Exam FM · Financial Mathematics · Agentic AI for Aspiring Actuaries</div>
    </div>
    """, unsafe_allow_html=True)

    # Tabs
    tab_chat, tab_calc, tab_amort, tab_ref = st.tabs([
        "💬  Agent Chat", "🔢  Direct Calculators", "📋  Amortization", "📐  Reference"
    ])

    # ── Session state ─────────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "tool_logs" not in st.session_state:
        st.session_state.tool_logs = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # ── Tab 1: Agent Chat ─────────────────────────────────────────────────────
    with tab_chat:
        # Check API key
        client_ok = get_client() is not None
        if not client_ok:
            st.error("**ANTHROPIC_API_KEY not configured.** Add it to `.streamlit/secrets.toml` or as an environment variable.")

        # Chat history
        for i, msg in enumerate(st.session_state.messages):
            role = msg["role"]
            content = msg["content"] if isinstance(msg["content"], str) else ""
            if role == "user" and content:
                st.markdown(f'<div class="chat-user">👤 {content}</div>', unsafe_allow_html=True)
            elif role == "assistant" and content:
                st.markdown(f'<div class="chat-agent">{content}</div>', unsafe_allow_html=True)

        # Tool log expander for last exchange
        if st.session_state.tool_logs:
            with st.expander(f"🔧 Tool calls ({len(st.session_state.tool_logs[-1])} in last exchange)", expanded=False):
                for tc in st.session_state.tool_logs[-1]:
                    inp_str = json.dumps(tc["inputs"], separators=(",", ":"))
                    res_str = json.dumps(tc["result"], separators=(",", ":"))[:300]
                    st.markdown(
                        f'<div class="chat-tool">→ {tc["tool"]}({inp_str})<br>← {res_str}</div>',
                        unsafe_allow_html=True
                    )

        # Input
        pending = st.session_state.pop("pending_prompt", None) if "pending_prompt" in st.session_state else None
        query = st.chat_input("Ask any FM question — PV, FV, PMT, rate conversions, force of interest, equation of value…")

        if pending and not query:
            query = pending

        if query and client_ok:
            st.markdown(f'<div class="chat-user">👤 {query}</div>', unsafe_allow_html=True)

            with st.spinner("Computing…"):
                history = []
                for msg in st.session_state.messages:
                    if isinstance(msg["content"], str):
                        history.append(msg)
                answer, tool_calls = run_agent(query, history)

            st.markdown(f'<div class="chat-agent">{answer}</div>', unsafe_allow_html=True)

            st.session_state.messages.append({"role": "user", "content": query})
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.tool_logs.append(tool_calls)

            if tool_calls:
                with st.expander(f"🔧 Tool calls ({len(tool_calls)})", expanded=False):
                    for tc in tool_calls:
                        inp_str = json.dumps(tc["inputs"], separators=(",", ":"))
                        res_str = json.dumps(tc["result"], separators=(",", ":"))[:300]
                        st.markdown(
                            f'<div class="chat-tool">→ {tc["tool"]}({inp_str})<br>← {res_str}</div>',
                            unsafe_allow_html=True
                        )

    # ── Tab 2: Direct Calculators ─────────────────────────────────────────────
    with tab_calc:
        col_left, col_right = st.columns([1, 1], gap="large")

        with col_left:
            st.markdown("### Time Value of Money")

            calc_type = st.selectbox("Solve for", ["PV — Present Value", "FV — Future Value", "PMT — Payment", "N — Periods"])

            if "PV" in calc_type:
                fv = st.number_input("FV (Future Value)", value=50000.0, step=1000.0, format="%.2f")
                i_pct = st.number_input("Interest Rate i (% p.a.)", value=7.0, step=0.1, format="%.4f")
                n = st.number_input("n (periods)", value=5, step=1, min_value=1)
                if st.button("Solve PV →", use_container_width=True):
                    res = solve_pv(fv=fv, i=i_pct/100, n=int(n))
                    if "result" in res:
                        pv_val = res["result"]["pv"]
                        st.markdown(f"""
                        <div class="result-card">
                          <div class="label">Present Value</div>
                          <div class="value">{pv_val:,.2f}</div>
                          <div class="sub">FV · v<sup>n</sup> = {fv:,.0f} · (1.{int(i_pct*100):04d})⁻{int(n)}</div>
                        </div>""", unsafe_allow_html=True)
                        svg = render_timeline_svg(pv=pv_val, fv=fv, n=int(n), i=i_pct/100)
                        st.markdown(f'<div class="timeline-wrap">{svg}</div>', unsafe_allow_html=True)
                    else:
                        st.error(res.get("error", "Error"))

            elif "FV" in calc_type:
                pv = st.number_input("PV (Present Value)", value=10000.0, step=1000.0, format="%.2f")
                i_pct = st.number_input("Interest Rate i (% p.a.)", value=8.0, step=0.1, format="%.4f")
                n = st.number_input("n (periods)", value=10, step=1, min_value=1)
                if st.button("Solve FV →", use_container_width=True):
                    res = solve_fv(pv=pv, i=i_pct/100, n=int(n))
                    if "result" in res:
                        fv_val = res["result"]["fv"]
                        st.markdown(f"""
                        <div class="result-card">
                          <div class="label">Future Value</div>
                          <div class="value">{fv_val:,.2f}</div>
                          <div class="sub">PV · (1+i)<sup>n</sup> = {pv:,.0f} · (1+{i_pct/100:.4f})<sup>{int(n)}</sup></div>
                        </div>""", unsafe_allow_html=True)
                        svg = render_timeline_svg(pv=pv, fv=fv_val, n=int(n), i=i_pct/100)
                        st.markdown(f'<div class="timeline-wrap">{svg}</div>', unsafe_allow_html=True)
                    else:
                        st.error(res.get("error", "Error"))

            elif "PMT" in calc_type:
                pv = st.number_input("Loan / PV", value=500000.0, step=10000.0, format="%.2f")
                i_pct = st.number_input("Interest Rate i (% p.a.)", value=9.0, step=0.1, format="%.4f")
                n = st.number_input("n (periods)", value=5, step=1, min_value=1)
                if st.button("Solve PMT →", use_container_width=True):
                    res = solve_pmt(pv=pv, i=i_pct/100, n=int(n))
                    if "result" in res:
                        r = res["result"]
                        st.markdown(f"""
                        <div class="result-card">
                          <div class="label">Level Payment (PMT)</div>
                          <div class="value">{r['pmt']:,.2f}</div>
                          <div class="sub">
                            Total paid: {r['total_paid']:,.2f} &nbsp;|&nbsp;
                            Total interest: {r['total_interest']:,.2f}
                          </div>
                        </div>""", unsafe_allow_html=True)
                        svg = render_timeline_svg(pv=pv, pmt=r["pmt"], n=int(n), i=i_pct/100)
                        st.markdown(f'<div class="timeline-wrap">{svg}</div>', unsafe_allow_html=True)
                    else:
                        st.error(res.get("error", "Error"))

            elif "N" in calc_type:
                pv = st.number_input("PV", value=10000.0, step=1000.0, format="%.2f")
                fv = st.number_input("FV (target)", value=20000.0, step=1000.0, format="%.2f")
                i_pct = st.number_input("Interest Rate i (% p.a.)", value=6.0, step=0.1, format="%.4f")
                if st.button("Solve N →", use_container_width=True):
                    res = solve_n(pv=pv, fv=fv, i=i_pct/100)
                    if "result" in res:
                        n_val = res["result"]["n"]
                        st.markdown(f"""
                        <div class="result-card">
                          <div class="label">Number of Periods</div>
                          <div class="value">{n_val:.4f}</div>
                          <div class="sub">n = ln(FV/PV) / ln(1+i) = ln({fv/pv:.4f}) / ln({1+i_pct/100:.4f})</div>
                        </div>""", unsafe_allow_html=True)
                        svg = render_timeline_svg(pv=pv, fv=fv, n=int(math.ceil(n_val)), i=i_pct/100)
                        st.markdown(f'<div class="timeline-wrap">{svg}</div>', unsafe_allow_html=True)
                    else:
                        st.error(res.get("error", "Error"))

        with col_right:
            st.markdown("### Interest Rate Conversion")

            rate_in = st.number_input("Input Rate (as %)", value=12.0, step=0.1, format="%.4f")
            from_type = st.selectbox("From type", ["i^m", "i", "d", "delta", "d^m"], index=0)
            to_type = st.selectbox("To type", ["i", "i^m", "d", "delta", "d^m"], index=0)
            freq = st.number_input("m (frequency, for i^m or d^m)", value=12, step=1, min_value=1)

            if st.button("Convert Rate →", use_container_width=True):
                res = convert_interest_rate(
                    rate=rate_in/100,
                    from_type=from_type,
                    to_type=to_type,
                    frequency=int(freq),
                )
                if "result" in res:
                    r = res["result"]
                    converted_pct = r["rate"] * 100
                    eff_pct = r["effective_annual_i"] * 100
                    st.markdown(f"""
                    <div class="result-card">
                      <div class="label">Converted Rate ({to_type})</div>
                      <div class="value">{converted_pct:.6f}%</div>
                      <div class="sub">= {r['rate']:.8f} decimal &nbsp;|&nbsp; via effective annual i = {eff_pct:.6f}%</div>
                    </div>""", unsafe_allow_html=True)

                    # Show conversion chain
                    type_labels = {
                        "i": "Effective Annual i",
                        "d": "Annual Discount d",
                        "delta": "Force of Interest δ",
                        "i^m": f"Nominal i^({int(freq)})",
                        "d^m": f"Nominal d^({int(freq)})",
                    }
                    st.markdown(f"""
                    <div style="margin-top:1rem;font-size:0.82rem;color:#7d8590;font-family:monospace;line-height:2">
                      {type_labels.get(from_type, from_type)} = {rate_in:.4f}%<br>
                      ↓ convert to effective annual<br>
                      <span style="color:#d4a017">i = {eff_pct:.6f}%</span><br>
                      ↓ convert to target<br>
                      {type_labels.get(to_type, to_type)} = <span style="color:#3fb950">{converted_pct:.6f}%</span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.error(res.get("error", "Error"))

            st.markdown("---")
            st.markdown("### Force of Interest (δ)")
            i_for_delta = st.number_input("Effective Annual Rate i (%)", value=8.0, step=0.1, format="%.4f", key="delta_i")
            if st.button("Compute δ →", use_container_width=True):
                res = convert_interest_rate(rate=i_for_delta/100, from_type="i", to_type="delta")
                if "result" in res:
                    delta_val = res["result"]["rate"]
                    st.markdown(f"""
                    <div class="result-card">
                      <div class="label">Force of Interest δ</div>
                      <div class="value">{delta_val*100:.6f}%</div>
                      <div class="sub">δ = ln(1+i) = ln(1+{i_for_delta/100:.4f}) = {delta_val:.8f}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("### Outstanding Balance")
            ob_pv   = st.number_input("Loan PV", value=800000.0, step=10000.0, format="%.2f", key="ob_pv")
            ob_i    = st.number_input("Rate i (%)", value=7.5, step=0.1, format="%.4f", key="ob_i")
            ob_n    = st.number_input("Total periods n", value=15, step=1, min_value=1, key="ob_n")
            ob_k    = st.number_input("After k payments", value=8, step=1, min_value=0, key="ob_k")
            if st.button("Compute Balance →", use_container_width=True):
                res = outstanding_balance(pv=ob_pv, i=ob_i/100, n=int(ob_n), k=int(ob_k))
                if "result" in res:
                    r = res["result"]
                    st.markdown(f"""
                    <div class="result-card">
                      <div class="label">Balance after payment {int(ob_k)}</div>
                      <div class="value">{r['balance']:,.2f}</div>
                      <div class="sub">PMT = {r['pmt']:,.2f} &nbsp;|&nbsp; {r['remaining_periods']} periods remaining<br>
                      B_{int(ob_k)} = PMT · a({r['remaining_periods']}, {ob_i/100:.4f})</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.error(res.get("error", "Error"))

    # ── Tab 3: Amortization ───────────────────────────────────────────────────
    with tab_amort:
        st.markdown("### Amortization Schedule")

        col_a, col_b = st.columns([1, 2], gap="large")
        with col_a:
            am_pv  = st.number_input("Loan Principal (PV)", value=500000.0, step=10000.0, format="%.2f")
            am_i   = st.number_input("Annual Effective Rate (%)", value=9.0, step=0.1, format="%.4f")
            am_n   = st.number_input("Number of Periods (n)", value=5, step=1, min_value=1, max_value=360)
            am_hl  = st.number_input("Highlight Period (0 = none)", value=0, step=1, min_value=0)
            run_am = st.button("Generate Schedule →", use_container_width=True)

        if run_am:
            res = amortization_schedule(pv=am_pv, i=am_i/100, n=int(am_n))
            if "result" in res:
                r = res["result"]
                with col_b:
                    st.markdown(f"""
                    <div style="display:flex;gap:1rem;margin-bottom:1rem;flex-wrap:wrap">
                      <div class="result-card" style="flex:1;min-width:120px">
                        <div class="label">PMT</div>
                        <div class="value" style="font-size:1.1rem">{r['pmt']:,.2f}</div>
                      </div>
                      <div class="result-card" style="flex:1;min-width:120px">
                        <div class="label">Total Paid</div>
                        <div class="value" style="font-size:1.1rem">{r['total_paid']:,.2f}</div>
                      </div>
                      <div class="result-card" style="flex:1;min-width:120px">
                        <div class="label">Total Interest</div>
                        <div class="value" style="font-size:1.1rem;color:#f85149">{r['total_interest']:,.2f}</div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    hl = int(am_hl) if int(am_hl) > 0 else None
                    table_html = amort_table_html(r["schedule"], highlight_k=hl)
                    st.markdown(f'<div style="overflow-x:auto;max-height:500px;overflow-y:auto">{table_html}</div>',
                                unsafe_allow_html=True)

                    # interest vs principal chart
                    periods = [row["period"] for row in r["schedule"]]
                    interests = [row["interest"] for row in r["schedule"]]
                    principals = [row["principal"] for row in r["schedule"]]

                    import streamlit as _st
                    chart_data = {"Period": periods, "Interest": interests, "Principal": principals}
                    import pandas as pd
                    df = pd.DataFrame(chart_data).set_index("Period")
                    st.markdown("<div style='margin-top:1rem'><b style='color:#d4a017;font-size:0.8rem'>INTEREST vs PRINCIPAL SPLIT</b></div>", unsafe_allow_html=True)
                    st.bar_chart(df, color=["#f85149", "#58a6ff"])
            else:
                st.error(res.get("error", "Error"))

    # ── Tab 4: Reference ──────────────────────────────────────────────────────
    with tab_ref:
        col_r1, col_r2 = st.columns(2, gap="large")

        with col_r1:
            st.markdown("### SOA FM Core Formulae")
            formulas = [
                ("Present Value (single CF)", "PV = FV · v^n,  v = 1/(1+i)"),
                ("Future Value (single CF)", "FV = PV · (1+i)^n"),
                ("Annuity-immediate PV", "a(n,i) = (1 - v^n) / i"),
                ("Annuity-due PV", "ä(n,i) = (1 - v^n) / d,  d = i·v"),
                ("Level PMT", "PMT = PV / a(n,i)"),
                ("Outstanding balance (prospective)", "B_k = PMT · a(n-k, i)"),
                ("Interest in k-th payment", "I_k = B_{k-1} · i"),
                ("Principal in k-th payment", "PR_k = PMT - I_k"),
                ("Force of interest", "δ = ln(1+i)"),
                ("Effective from force", "i = e^δ − 1"),
                ("Nominal → effective", "(1 + i^(m)/m)^m = 1+i"),
                ("Nominal discount → effective", "(1 − d^(m)/m)^m = v = 1/(1+i)"),
                ("Discount rate", "d = i·v = i/(1+i)"),
                ("Solving for n", "n = ln(FV/PV) / ln(1+i)"),
                ("Eq. of value", "Σ [CF_in · v^t] = Σ [CF_out · v^t]"),
            ]
            for label, formula in formulas:
                st.markdown(f"""
                <div style="margin-bottom:0.6rem">
                  <div style="font-size:0.72rem;color:#7d8590;text-transform:uppercase;letter-spacing:0.06em">{label}</div>
                  <div class="formula">{formula}</div>
                </div>""", unsafe_allow_html=True)

        with col_r2:
            st.markdown("### Rate Conversion Table")
            st.markdown("""
            <table class="amort-table">
              <thead><tr>
                <th style="text-align:left">From</th>
                <th style="text-align:left">To i (effective annual)</th>
              </tr></thead>
              <tbody>
                <tr><td style="text-align:left">d</td><td style="text-align:left">i = d / (1 − d)</td></tr>
                <tr><td style="text-align:left">δ</td><td style="text-align:left">i = e^δ − 1</td></tr>
                <tr><td style="text-align:left">i^(m)</td><td style="text-align:left">i = (1 + i^(m)/m)^m − 1</td></tr>
                <tr><td style="text-align:left">d^(m)</td><td style="text-align:left">i = (1 − d^(m)/m)^(−m) − 1</td></tr>
              </tbody>
            </table>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### Equation of Value Checklist")
            steps = [
                "Identify all cash flows with dates",
                "Choose a comparison/valuation date",
                "Move each CF: multiply by v^t (back) or (1+i)^t (forward)",
                "Set Σ inflows = Σ outflows at valuation date",
                "Solve for the unknown",
                "Sanity check: does the magnitude make sense?",
            ]
            for i, step in enumerate(steps, 1):
                st.markdown(f"""
                <div style="display:flex;gap:0.75rem;margin-bottom:0.5rem;align-items:flex-start">
                  <div style="background:#d4a017;color:#0d1117;border-radius:50%;width:22px;height:22px;
                              display:flex;align-items:center;justify-content:center;font-size:0.72rem;
                              font-weight:700;flex-shrink:0;font-family:monospace">{i}</div>
                  <div style="font-size:0.85rem;color:#e6edf3;padding-top:2px">{step}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### Common FRED Series")
            series = [
                ("DGS1", "1-Year Treasury"),
                ("DGS5", "5-Year Treasury"),
                ("DGS10", "10-Year Treasury"),
                ("DGS30", "30-Year Treasury"),
                ("FEDFUNDS", "Fed Funds Rate"),
                ("MORTGAGE30US", "30-Year Mortgage"),
                ("SOFR", "SOFR"),
            ]
            st.markdown('<div style="font-family:monospace;font-size:0.78rem;line-height:1.9;color:#7d8590">', unsafe_allow_html=True)
            for sid, desc in series:
                st.markdown(f'<span style="color:#d4a017">{sid:<16}</span> {desc}<br>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
