from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


OUT_DIR = Path("deliverables")
ACCENT = colors.HexColor("#2F6F73")
DARK = colors.HexColor("#1F2424")
MUTED = colors.HexColor("#5C6666")
LIGHT = colors.HexColor("#EDF3F2")
GRID = colors.HexColor("#C9D7D5")


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=DARK,
            spaceAfter=8,
            alignment=TA_CENTER,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "Heading1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=ACCENT,
            spaceBefore=10,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "Heading2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=DARK,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.6,
            leading=13.2,
            textColor=DARK,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=MUTED,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=DARK,
            leftIndent=10,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=14,
            textColor=DARK,
            alignment=TA_LEFT,
        ),
    }


def footer(canvas, doc) -> None:  # noqa: ANN001
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(inch, 0.55 * inch, "Reasoning RL From Scratch")
    canvas.drawRightString(7.5 * inch, 0.55 * inch, f"Page {doc.page}")
    canvas.restoreState()


def bullet_list(items: list[str], style: ParagraphStyle) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(item, style), leftIndent=12) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=16,
    )


def make_table(rows: list[list[str]], widths: list[float], small: bool = False) -> Table:
    style_map = styles()
    para_style = style_map["small"] if small else style_map["body"]
    table = Table(
        [[Paragraph(cell, para_style) for cell in row] for row in rows],
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, GRID),
                ("BOX", (0, 0), (-1, -1), 0.65, GRID),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ]
        )
    )
    return table


def build_cv_pdf(out_path: Path) -> None:
    s = styles()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        rightMargin=0.72 * inch,
        leftMargin=0.72 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="CV Bullets - Reasoning RL From Scratch",
    )
    story = [
        Paragraph("Reasoning Post-Training for Small Transformer LMs From Scratch", s["title"]),
        Paragraph(
            "CV-ready project summary and interview talking points",
            s["subtitle"],
        ),
        Paragraph("Recommended CV Bullets", s["h1"]),
        bullet_list(
            [
                "Built a from-scratch Transformer arithmetic reasoning pipeline with curriculum SFT, pass@k sampling evaluation, verifier rewards, KL-regularized RL, and multi-seed experiment tracking.",
                "Identified and corrected a mixed-digit arithmetic failure mode, improving held-out general addition accuracy from an 80.7% matched continuation control to 90.7% with KL-regularized RL.",
                "Developed reproducible analysis reports with error-slice metrics, qualitative failure cases, KL-beta sweeps, and reward diagnostics.",
            ],
            s["bullet"],
        ),
        Spacer(1, 8),
        Paragraph("Short Version", s["h1"]),
        Paragraph(
            "Developed a from-scratch small-Transformer reasoning project using curriculum SFT "
            "and KL-regularized RL, improving held-out arithmetic accuracy from 80.7% to "
            "90.7% with multi-seed validation and error-slice analysis.",
            s["callout"],
        ),
        Spacer(1, 8),
        Paragraph("Interview Talking Points", s["h1"]),
        bullet_list(
            [
                "The main insight was that curriculum SFT was necessary before RL became useful.",
                "Error slices revealed a specific weakness on mixed one-digit/two-digit and low-sum cases.",
                "Targeted mixed-digit data improved low-sum accuracy by about 21 points over a matched continuation control.",
                "KL-regularized RL improved greedy accuracy while preserving high pass@8 and parse rate.",
                "A copy-consistency reward was tested after qualitative analysis found operand corruption; it was useful diagnostically but did not robustly beat plain KL-RL across seeds.",
            ],
            s["bullet"],
        ),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_report_pdf(out_path: Path) -> None:
    s = styles()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        rightMargin=0.68 * inch,
        leftMargin=0.68 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.68 * inch,
        title="Short Report - Reasoning RL From Scratch",
    )
    story = [
        Paragraph("Reasoning RL From Scratch", s["title"]),
        Paragraph(
            "A short research report on curriculum SFT, KL-regularized RL, and failure analysis",
            s["subtitle"],
        ),
        Paragraph("Abstract", s["h1"]),
        Paragraph(
            "This project investigates how a small causal Transformer trained from scratch can acquire "
            "arithmetic reasoning ability through curriculum supervised finetuning and reinforcement "
            "learning. The central result is that targeted curriculum design and error-slice analysis "
            "matter more than applying RL immediately. A matched old-curriculum continuation reached "
            "80.7% general held-out addition accuracy, while targeted mixed-digit SFT plus KL-regularized "
            "RL reached 90.7% across three seeds.",
            s["body"],
        ),
        Paragraph("Research Question", s["h1"]),
        Paragraph(
            "When does reasoning-oriented post-training improve small language models, and when does it "
            "only teach answer formatting, template memorization, or brittle reward behavior?",
            s["body"],
        ),
        Paragraph("Method", s["h1"]),
        bullet_list(
            [
                "Implemented a compact causal Transformer LM, byte-level tokenizer, synthetic arithmetic datasets, checkpointing, and evaluation utilities.",
                "Built curriculum SFT across single-digit, no-carry, carry, mixed-digit, and general addition tasks.",
                "Added greedy accuracy, pass@8 sampling, parse rate, mean absolute error, and error-slice breakdowns.",
                "Ran REINFORCE-style RL and KL-regularized RL from the targeted SFT checkpoint.",
                "Exported qualitative failure cases to identify residual digit substitution and operand-copy errors.",
            ],
            s["bullet"],
        ),
        Paragraph("Headline Results", s["h1"]),
        make_table(
            [
                ["Method", "Seeds", "General", "sum < 100", "MAE", "Pass@8"],
                ["Old curriculum continuation", "3", "80.7% +/- 0.4%", "64.8% +/- 1.0%", "8.56", "81.0%"],
                ["Targeted mixed-digit SFT", "3", "87.7% +/- 1.3%", "85.4% +/- 0.8%", "1.29", "99.0%"],
                ["KL-regularized RL polish", "3", "90.7% +/- 0.8%", "86.4% +/- 1.4%", "0.96", "97.0%"],
                ["KL-RL + copy penalty", "3", "90.5% +/- 1.3%", "86.8% +/- 2.0%", "1.06", "96.3%"],
            ],
            [2.25 * inch, 0.55 * inch, 1.0 * inch, 1.1 * inch, 0.7 * inch, 0.8 * inch],
            small=True,
        ),
        Spacer(1, 6),
        Paragraph(
            "The robust headline is targeted mixed-digit SFT followed by KL-regularized RL: it improves "
            "general held-out accuracy by roughly 10 points over the matched old-curriculum continuation.",
            s["body"],
        ),
        Paragraph("Key Finding: Aggregate Accuracy Hid the Failure Mode", s["h1"]),
        Paragraph(
            "The early weighted curriculum appeared strong on broad accuracy, but breakdowns showed that "
            "the model struggled badly on low-sum and mixed one-digit/two-digit cases. Adding explicit "
            "mixed-digit buckets improved low-sum accuracy from 64.8% in the matched control to 85.4% "
            "across three seeds.",
            s["body"],
        ),
        Paragraph("RL Result", s["h1"]),
        Paragraph(
            "Pass@8 showed that the targeted SFT model often sampled correct answers even when greedy "
            "decoding failed. This made it a suitable starting point for reward-based polishing. "
            "KL-regularized RL improved greedy accuracy while preserving high parse rate and pass@8, "
            "whereas unregularized RL was less stable in sampling diversity.",
            s["body"],
        ),
        PageBreak(),
        Paragraph("Qualitative Failure Analysis", s["h1"]),
        make_table(
            [
                ["Prompt", "Target", "Old", "Targeted SFT", "KL-RL"],
                ["What is 62 + 3?", "65", "95", "65", "65"],
                ["What is 9 + 10?", "19", "98", "19", "19"],
                ["What is 2 + 53?", "55", "58", "45", "65"],
                ["What is 83 + 48?", "131", "141", "121", "121"],
            ],
            [2.0 * inch, 0.65 * inch, 0.65 * inch, 1.05 * inch, 0.75 * inch],
            small=True,
        ),
        Spacer(1, 6),
        Paragraph(
            "Targeted SFT fixed several format-corruption errors, but hard residual cases still show "
            "digit substitution or operand-copy mistakes. A copy-consistency reward was tested after "
            "this analysis. It reached 92.0% in one seed but averaged 90.5% across three seeds, so it "
            "is best interpreted as a useful diagnostic rather than the final method.",
            s["body"],
        ),
        Paragraph("Limitations", s["h1"]),
        bullet_list(
            [
                "The task is synthetic arithmetic, not open-domain reasoning.",
                "The model is intentionally small and CPU-friendly.",
                "Some adversarial mixed-digit prompts still fail due to digit substitution.",
                "Copy-consistency rewards require more work before they can be claimed as a robust improvement.",
            ],
            s["bullet"],
        ),
        Paragraph("Next Steps", s["h1"]),
        bullet_list(
            [
                "Add targeted adversarial mixed-digit data for the remaining failure cases.",
                "Test whether copy-consistency rewards become stronger when paired with targeted data.",
                "Scale model size or training length only after the local protocol stays stable under multi-seed validation.",
            ],
            s["bullet"],
        ),
        Paragraph("Conclusion", s["h1"]),
        Paragraph(
            "The project demonstrates a research-style loop: find a failure mode, design a targeted "
            "curriculum, compare against matched controls, validate across seeds, add RL carefully, "
            "and report limitations honestly. This makes the contribution stronger than simply training "
            "a larger model without diagnosis.",
            s["body"],
        ),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_cv_pdf(OUT_DIR / "cv_bullets.pdf")
    build_report_pdf(OUT_DIR / "short_project_report.pdf")
    print(f"wrote {OUT_DIR / 'cv_bullets.pdf'}")
    print(f"wrote {OUT_DIR / 'short_project_report.pdf'}")


if __name__ == "__main__":
    main()
