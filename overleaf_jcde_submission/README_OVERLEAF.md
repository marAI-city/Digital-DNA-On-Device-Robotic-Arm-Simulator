# Oxford JCDE Overleaf & ScholarOne Submission Package (V3.1 Compliant)

**Title:** Digital DNA: Sub-Kilobyte Dual-Timescale Neural Controllers for Real-Time Dexterous Robotic Manipulation  
**Journal:** *Journal of Computational Design and Engineering* (JCDE, Oxford University Press)  
**Peer-Review Model:** Single-blind (author identities, affiliations, emails, and ORCIDs are included on the Title Page)  

## ScholarOne Initial Submission Upload Order (JCDE Checklist V3.1, Section B.1)
Ready-to-upload files are placed in `../manuscript/`:
1. **`main.pdf`** — Main Document (single-column A4, 12pt, 1.5 spacing, right-aligned line numbers, Nomenclature, subfigures `(A)`/`(B)` centered below via LaTeX `subcaption`, APA 7th Author–Date citations + DOI references, Appendix after References).
2. **`Graphical_abstract.pdf`** — Mandatory Graphical Abstract (5:2 aspect ratio, `2500×1000` px @ 300 DPI graphic centered on A4 portrait PDF; `Graphical_abstract.png` included for production).
3. **`Highlights.docx`** — Mandatory Highlights (A4 portrait MS Word, 5 bullets, each $\le 15$ words and $\le 100$ characters).
4. **`JCDE submission checklist (JCDE-202X-XXX) V3.1.docx`** — Mandatory pre-filled MS Word Checklist (fill in author ORCIDs and confirm APC-paying author fields before uploading).
5. **Main Document Source File (`.zip`)** — Zip this entire `overleaf_jcde_submission/` folder (or export from Overleaf) as the source archive.
- **Cover Letter:** `cover_letter.pdf` (1-page executive letter for the ScholarOne Cover Letter field).
- **Post-Acceptance Ready:** `JCDE_Alt_Text.docx` (pre-filled official Alt Text template for conditional acceptance; remove `\linenumbers` in `main.tex` upon conditional acceptance).

## Overleaf Upload Instructions
1. Upload the entire `overleaf_jcde_submission/` folder directly to Overleaf (keep `figures/fig_1.png`, `fig_2_A.png` ... `fig_6_B.png` intact).
2. Replace the placeholder ORCID URLs on lines 72–88 of `main.tex` with each author's real ORCID iD (mandatory for Corresponding Authors).
3. Set Main Document to `main.tex` using default **pdfLaTeX** compiler and click **Recompile**.
