#  PROMETHEUS v4.1

<p align="center">
  <img src="https://img.shields.io/badge/status-sandbox-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/mode-paper%20trading%20only-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/python-3.10%2B-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/AI-Gemini%201.5%20Pro-purple?style=for-the-badge" />
</p>

<p align="center">
  <b>Quantitative Risk Architecture &amp; Agentic Allocation Engine</b>
</p>

> Γεφυρώνει την παραδοσιακή λογιστική εγκληματολογία με τη σύγχρονη **Agentic AI**
> για εντοπισμό χρηματοοικονομικής απάτης και βελτιστοποίηση χαρτοφυλακίου.

---

## Πίνακας Περιεχομένων

- [Overview](#-overview)
- [Core Pillars](#-core-pillars)
- [System Architecture](#-system-architecture)
  - [Layer 0 · Forensic Auditor](#layer-0--forensic-auditor)
  - [Layer 1 · Data Ingestion](#layer-1--data-ingestion-the-hunter)
  - [Layer 2 · Portfolio Optimizer](#layer-2--portfolio-optimizer-hrp)
  - [Layer 3 · Agentic Reasoning Node](#layer-3--agentic-reasoning-node)
- [Μαθηματικό Μοντέλο · Beneish M-Score](#-μαθηματικό-μοντέλο--beneish-m-score)
- [Security & Setup](#-security--setup)

---

##  Overview

Ο **PROMETHEUS v4.1** είναι ένας εξελιγμένος *Sandboxed* μηχανισμός ποσοτικής ανάλυσης, σχεδιασμένος για τρεις βασικούς σκοπούς:

1. **Ανίχνευση Απάτης** — Φιλτράρισμα τίτλων μέσω Beneish M-Score με δυναμικά τομεακά κατώφλια
2. **Βελτιστοποίηση Χαρτοφυλακίου** — Κατανομή κεφαλαίου μέσω Hierarchical Risk Parity (HRP)
3. **Agentic Έλεγχος** — Ποιοτική ανάλυση SEC filings (10-K/Q) μέσω Gemini 1.5 Pro

---

##  Core Pillars

| Pillar | Τεχνολογία | Λειτουργία |
|--------|-----------|------------|
| **Forensic Accounting Veto Gate** | Beneish M-Score | Αυτόματη απόρριψη τίτλων με ύποπτα λογιστικά μεγέθη |
| **Vectorized Data Ingestion** | Alpaca Market Data v2 | Μαζική άντληση δεδομένων για το σύμπαν S&P 500 |
| **Hierarchical Risk Parity (HRP)** | Recursive Bisection | Κατανομή κεφαλαίου χωρίς αντιστροφή πινάκων Markowitz |
| **Agentic Reasoning Node** | Gemini 1.5 Pro | Ποιοτικός έλεγχος SEC filings σε λογιστικές εξαιρέσεις |

---

## 🛠 System Architecture

```
INPUT  ──  Alpaca REST API  +  SEC EDGAR
                │
                ▼
  ┌─────────────────────────────┐
  │  Layer 0 · Forensic Auditor │  Beneish M-Score Veto Gate
  └──────────────┬──────────────┘
                 │ PASS
                 ▼
  ┌─────────────────────────────┐
  │  Layer 1 · Data Ingestion   │  5yr history, adjustment=all
  └──────────────┬──────────────┘
                 │
                 ▼
  ┌─────────────────────────────┐
  │  Layer 2 · HRP Optimizer    │  Ledoit-Wolf + Recursive Bisection
  └──────────────┬──────────────┘
                 │ (exceptions)
                 ▼
  ┌─────────────────────────────┐
  │  Layer 3 · Agentic Node     │  Gemini 1.5 Pro → 10-K/Q Review
  └──────────────┬──────────────┘
                 │
                 ▼
         ALLOCATION OUTPUT
```

---

### Layer 0 · Forensic Auditor

Το πρώτο και κρίσιμότερο φίλτρο του συστήματος. Βασίζεται σε **δυναμικά τομεακά κατώφλια** (Sector-Aware Thresholds) για να διαφοροποιεί growth companies από εκδηλωμένα cases απάτης.

| Sector Category | M-Score Threshold | Logic Override |
|-----------------|:-----------------:|----------------|
| Technology / Healthcare | `-0.85` | Growth Bypass αν Revenue Growth > 40% |
| Industrials / Energy / Other | `-1.78` | Αυστηρό Veto Gate |

> Για την αναλυτική φόρμουλα βλ. [Beneish M-Score](#-μαθηματικό-μοντέλο--beneish-m-score).

---

### Layer 1 · Data Ingestion (The Hunter)

Υβριδική υποδομή δεδομένων για μέγιστη ακρίβεια και κάλυψη:

| Πηγή | Τύπος Δεδομένων | Λεπτομέρεια |
|------|-----------------|-------------|
| **Alpaca REST API** | Pricing | 5+ έτη ιστορικού · `adjustment=all` |
| **SEC EDGAR** | Fundamentals | Cross-sectional δεδομένα · εξαλείφει survivorship bias |
| **Rate Limiter** | Pacing Control | 200 requests/min → αποτρέπει HTTP 429 faults |

---

### Layer 2 · Portfolio Optimizer (HRP)

Αντί για κλασική βελτιστοποίηση μέσης-διακύμανσης, εφαρμόζεται **Recursive Bisection** πάνω σε δενδρόγραμμα συσχετίσεων, αποφεύγοντας πλήρως την αστάθεια αντιστροφής πινάκων Markowitz.

**Τεχνικές Εφαρμογής:**

- **Shrinkage:** Ledoit-Wolf covariance shrinkage, βαθμονομημένο στο τρέχον οικονομικό καθεστώς
- **Volatility Caps** ανά τομέα:

| Sector | Max Volatility |
|--------|:--------------:|
| Technology | 45% |
| Energy / Financials | 35% |
| Staples | 20% |

---

### Layer 3 · Agentic Reasoning Node

Ενεργοποιείται σε περιπτώσεις **λογιστικών εξαιρέσεων** που δεν καταρρίπτονται από το Veto Gate του Layer 0 αλλά εμφανίζουν ανώμαλη συμπεριφορά στα fundamentals.

Χρησιμοποιεί το **Gemini 1.5 Pro** για:
- Ανάλυση SEC filings (10-K / 10-Q)
- Εντοπισμό ποιοτικών warning signs (γλωσσικά patterns, αλλαγές λογιστικής πολιτικής)
- Τελική σύσταση έγκρισης ή απόρριψης του τίτλου

---

## 📐 Μαθηματικό Μοντέλο · Beneish M-Score

Η πιθανοτική μέθοδος Beneish υπολογίζεται ως:

$$M = -4.84 + 0.92 \cdot DSRI + 0.52 \cdot GMI + 0.4 \cdot AQI + 0.89 \cdot SGI + 0.12 \cdot DEPI - 0.1 \cdot SGAI + 4.67 \cdot TATA - 0.33 \cdot LVGI$$

**Μεταβλητές:**

| Σύμβολο | Περιγραφή |
|---------|-----------|
| `DSRI` | Days Sales Receivable Index |
| `GMI` | Gross Margin Index |
| `AQI` | Asset Quality Index |
| `SGI` | Sales Growth Index |
| `DEPI` | Depreciation Index |
| `SGAI` | SG&A Expense Index |
| `TATA` | Total Accruals to Total Assets |
| `LVGI` | Leverage Index |

---

## Security & Setup

Το σύστημα είναι σχεδιασμένο με γνώμονα **απομόνωση διαπιστευτηρίων** και **προστασία κεφαλαίου**.

### Environment Variables

Αποθήκευση **όλων** των API κλειδιών σε αρχείο `.env` — εξαιρείται από Git μέσω `.gitignore`:

```env
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
GEMINI_API_KEY=your_key_here
```

```bash
# Προσθέστε στο .gitignore
echo ".env" >> .gitignore
```

### Paper Trading Lock

>  **CRITICAL:** Ο κώδικας απαγορεύει **ρητά** τη σύνδεση σε Live θύρες.
> Λειτουργεί **αποκλειστικά** σε Paper Trading mode.

| Mode | Port | Status |
|------|:----:|:------:|
| TWS Live | `7496` |  BLOCKED |
| Gateway Live | `4001` |  BLOCKED |
| TWS Paper | `7497` | ALLOWED |
| Gateway Paper | `4002` |  ALLOWED |

---

<p align="center">
  <sub>PROMETHEUS v4.1 · Sandboxed · Paper Trading Only · Not Financial Advice</sub>
</p>
