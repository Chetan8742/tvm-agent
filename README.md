# ⟨ψ⟩ TVM Agent — SOA Exam FM

**Agentic AI for Aspiring Actuaries · SSSIA Day 5**

An AI-powered financial mathematics agent built with Claude + Streamlit, covering the full SOA Exam FM TVM syllabus.

---

## Features

| Capability | Description |
|---|---|
| **Agent Chat** | Natural language FM queries — Claude calls Python tools, never computes by hand |
| **PV / FV / PMT / N** | Direct TVM solvers with cash-flow timeline visualizer |
| **Rate Conversions** | i, d, δ, i^(m), d^(m) — all SOA FM rate types |
| **Force of Interest** | δ = ln(1+i), with conversion chain shown |
| **Amortization** | Full period-by-period schedule + interest/principal chart |
| **Outstanding Balance** | Prospective method: B_k = PMT · a(n−k, i) |
| **Equation of Value** | Ask in natural language — agent identifies comparison date and solves |
| **Quick Prompts** | One-click example queries covering every topic |
| **Reference Tab** | SOA FM formula sheet + rate conversion table + EoV checklist |

---

## Deploy to Streamlit Community Cloud

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "TVM Agent"
git remote add origin https://github.com/YOUR_USERNAME/tvm-agent.git
git push -u origin main
```

### 2. Create App on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. **New app** → connect your GitHub repo
3. Main file: `app.py`
4. Python version: 3.11

### 3. Add Your API Key

In the Streamlit Cloud dashboard → **Secrets** tab:

```toml
ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

---

## Local Development

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit secrets.toml and add your ANTHROPIC_API_KEY
streamlit run app.py
```

---

## Architecture

```
app.py (Streamlit UI)
  ├── Claude API (claude-sonnet-4-6) — agent with tool_use
  │     ├── solve_pv / solve_fv / solve_pmt / solve_n
  │     ├── convert_interest_rate  (i, d, δ, i^m, d^m)
  │     ├── amortization_schedule
  │     ├── outstanding_balance
  │     └── interest_paid_between
  └── tvm_tools.py — pure Python FM math (no LLM)
```

The agent **never computes in its head** — every number comes from a tool call. This matches the Day 5 lesson on agentic patterns.

---

## Files

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `tvm_tools.py` | Pure Python FM math library (from Day 5) |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Dark theme + server config |
| `.streamlit/secrets.toml` | API key (do not commit) |

---

## Example Queries

```
What is the PV of ₹50,000 in 5 years at 7% effective?
Convert nominal 12% p.a. monthly to annual effective rate.
Find the force of interest equivalent to 8% effective.
Full amortization schedule: ₹200,000 at 7% over 4 years.
₹800,000 at 7.5% over 15 years — balance after 8 payments?
Equation of value: ₹1000 now + ₹2000 in 3 years = X in 5 years at 6%.
Annual PMT on a ₹500,000 loan at 9% over 5 years. Total interest?
Convert 9% effective to d^(4) (nominal discount quarterly).
How many years to double money at 6% effective?
```
