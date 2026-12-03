from __future__ import annotations

import base64
from datetime import datetime, timezone
from io import BytesIO
import re
import unicodedata
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    Image as ReportImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


DISCLAIMER = (
    "This report is informational. Detector outputs are evidence, not proof. "
    "Registry entries show that a fingerprint was registered, not who owns the content."
)
CAM_CAVEAT = (
    "Grad-CAM (ViT token-grid variant, last encoder layer) highlights regions that raised "
    "the detector's synthetic score. It is not proof of where a manipulation occurred."
)
AUDIO_CAVEAT = (
    "The audio detector targets synthetic speech only; it is not a lip-sync or face-swap detector."
)
VERDICT_MEANINGS = {
    "VERIFIED_AUTHENTIC": "A valid C2PA manifest matched its signer and manifest hashes in the registry.",
    "SIGNED_UNVERIFIED_SIGNER": "A valid C2PA signature was found, but a matching registry record was not.",
    "TAMPERED": "C2PA validation reported a signature or embedded-payload integrity problem.",
    "PROVENANCE_STRIPPED": "A perceptual fingerprint matched a registered record, but C2PA was absent.",
    "LIKELY_REAL": "The available detector evidence leans real; this is not a provenance guarantee.",
    "LIKELY_FAKE": "At least one available detector flagged synthetic-media evidence.",
    "UNCERTAIN": "Available detector evidence is uncertain or incomplete.",
    "INCONCLUSIVE": "The available evidence was not sufficient to reach a result.",
}

_styles = getSampleStyleSheet()
_styles.add(ParagraphStyle(name="AegisTitle", parent=_styles["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=6))
_styles.add(ParagraphStyle(name="AegisSection", parent=_styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=5))
_styles.add(ParagraphStyle(name="AegisBody", parent=_styles["BodyText"], fontName="Helvetica", fontSize=8.5, leading=11, spaceAfter=3))
_styles.add(ParagraphStyle(name="AegisSmall", parent=_styles["BodyText"], fontName="Helvetica", fontSize=7.5, leading=9))
_styles.add(ParagraphStyle(name="AegisTable", parent=_styles["BodyText"], fontName="Helvetica", fontSize=7.5, leading=9))


def sanitize_pdf_string(value: object, max_length: int = 2000, *, escape_markup: bool = True) -> str:
    text = "" if value is None else str(value)
    text = "".join(character for character in text if unicodedata.category(character) != "Cc")
    text = text[:max_length].encode("latin-1", errors="replace").decode("latin-1")
    return escape(text) if escape_markup else text


def _p(value: object, style: str = "AegisBody", max_length: int = 2000) -> Paragraph:
    return Paragraph(sanitize_pdf_string(value, max_length), _styles[style])


def _table(rows: list[list[object]], widths=None) -> Table:
    cooked = [
        [
            cell if isinstance(cell, (Paragraph, Flowable, Table)) else _p(cell, "AegisTable")
            for cell in row
        ]
        for row in rows
    ]
    table = Table(cooked, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#182230")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _fmt_utc(timestamp: object) -> str:
    try:
        value = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return "unavailable"
    return value.strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_display_name(filename: object) -> str:
    ascii_name = sanitize_pdf_string(filename, 60, escape_markup=False)
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "", ascii_name)[:60].strip()
    return safe_name or "none"


def _pdf_image(encoded: object, width: float, height: float):
    if not isinstance(encoded, str):
        return _p("unavailable", "AegisSmall")
    try:
        raw = base64.b64decode(encoded, validate=True)
        image = ReportImage(BytesIO(raw), width=width, height=height, kind="proportional")
        image.hAlign = "CENTER"
        return image
    except (ValueError, OSError):
        return _p("unavailable", "AegisSmall")


class _ScoreBars(Flowable):
    def __init__(self, scores: list[float], threshold: float | None):
        super().__init__()
        self.scores = scores
        self.threshold = threshold
        self.width = 170 * mm
        self.height = max(12 * mm, len(scores) * 7 * mm)

    def draw(self):
        canvas = self.canv
        for index, value in enumerate(self.scores):
            y = self.height - (index + 1) * 7 * mm + 1.5 * mm
            safe_score = min(max(float(value), 0.0), 1.0)
            canvas.setFillColor(colors.HexColor("#dbe4ee"))
            canvas.rect(30 * mm, y, 100 * mm, 3 * mm, fill=1, stroke=0)
            canvas.setFillColor(colors.HexColor("#22a6a1"))
            canvas.rect(30 * mm, y, 100 * mm * safe_score, 3 * mm, fill=1, stroke=0)
            canvas.setFillColor(colors.HexColor("#1f2937"))
            canvas.setFont("Helvetica", 7)
            canvas.drawString(0, y, sanitize_pdf_string(f"Frame {index + 1}", 30, escape_markup=False))
            canvas.drawString(132 * mm, y, sanitize_pdf_string(f"{safe_score:.3f}", 20, escape_markup=False))
            if self.threshold is not None:
                marker = 30 * mm + 100 * mm * min(max(self.threshold, 0.0), 1.0)
                canvas.setStrokeColor(colors.HexColor("#b45309"))
                canvas.setLineWidth(0.7)
                canvas.line(marker, y - 0.5 * mm, marker, y + 3.5 * mm)


class _AudioTimeline(Flowable):
    def __init__(self, windows: list[dict], duration: float, threshold: float, margin: float):
        super().__init__()
        self.windows = windows
        self.duration = max(duration, 0.001)
        self.threshold = threshold
        self.margin = margin
        self.width = 170 * mm
        self.height = 15 * mm

    def draw(self):
        canvas = self.canv
        canvas.setFillColor(colors.HexColor("#e2e8f0"))
        canvas.rect(0, 7 * mm, self.width, 4 * mm, fill=1, stroke=0)
        for window in self.windows:
            try:
                start = max(float(window["start"]), 0.0)
                end = min(float(window["end"]), self.duration)
                score = min(max(float(window["score"]), 0.0), 1.0)
            except (KeyError, TypeError, ValueError):
                continue
            if end <= start:
                continue
            if score >= self.threshold + self.margin:
                color = colors.HexColor("#e87979")
            elif score >= self.threshold - self.margin:
                color = colors.HexColor("#f5c46b")
            else:
                color = colors.HexColor("#65c59a")
            canvas.setFillColor(color)
            canvas.rect(start / self.duration * self.width, 7 * mm, (end - start) / self.duration * self.width, 4 * mm, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor("#334155"))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(0, 2 * mm, "lower score")
        canvas.drawCentredString(self.width / 2, 2 * mm, "uncertain")
        canvas.drawRightString(self.width, 2 * mm, "higher synthetic-speech score")


def _registry_rows(report: dict) -> list[list[object]]:
    evidence = report.get("evidence") or {}
    record = evidence.get("registry_record") or {}
    rows: list[list[object]] = [["Registry field", "Server-observed value"]]
    if record:
        for label, key in (
            ("Creator", "creator_address"),
            ("Falcon key hash", "falcon_key_hash"),
            ("Manifest hash", "manifest_hash"),
            ("Perceptual hash", "phash_hex"),
        ):
            value = record.get(key)
            if value:
                rows.append([label, str(value)])
        if record.get("timestamp") is not None:
            rows.append(["Registration time", _fmt_utc(record["timestamp"])])
    else:
        rows.append(["Registry record", report.get("result", {}).get("registry_status", "unavailable")])

    tx_hash = evidence.get("tx_hash")
    if isinstance(tx_hash, str) and re.fullmatch(r"0x[0-9a-fA-F]{64}", tx_hash):
        url = f"https://amoy.polygonscan.com/tx/{tx_hash}"
        rows.append(["Transaction", Paragraph(
            f'<link href="{sanitize_pdf_string(url, 160)}">View transaction on PolygonScan Amoy</link>',
            _styles["AegisTable"],
        )])
    address = evidence.get("contract_address")
    if isinstance(address, str) and re.fullmatch(r"0x[0-9a-fA-F]{40}", address):
        url = f"https://amoy.polygonscan.com/address/{address}"
        rows.append(["Registry contract", Paragraph(
            f'<link href="{sanitize_pdf_string(url, 160)}">View contract on PolygonScan Amoy</link>',
            _styles["AegisTable"],
        )])
    return rows


def _visual_section(story: list, result: dict, explanation: dict | None):
    visual = result.get("visual") or {}
    if visual.get("status") != "ran":
        return
    story.append(_p("Visual evidence", "AegisSection"))
    frame_scores = visual.get("frame_scores")
    if isinstance(frame_scores, list) and frame_scores:
        story.append(_ScoreBars(frame_scores, visual.get("threshold_used")))
    if not explanation or not explanation.get("items"):
        story.append(_p("Grad-CAM visual evidence unavailable for this report.", "AegisSmall"))
        return
    for item in explanation["items"]:
        timestamp = item.get("timestamp")
        title = "Image" if timestamp is None else f"Video frame at {_format_time(timestamp)}"
        story.append(_p(title, "AegisSmall"))
        side_by_side = Table(
            [[
                _pdf_image(item.get("crop_jpeg_b64"), 76 * mm, 48 * mm),
                _pdf_image(item.get("overlay_jpeg_b64"), 76 * mm, 48 * mm),
            ]],
            colWidths=[82 * mm, 82 * mm],
            hAlign="LEFT",
        )
        side_by_side.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BOX", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
        ]))
        story.append(side_by_side)
        story.append(_p(
            f"Score: {item.get('score', 'unavailable')} · crop: {item.get('crop_kind', 'unavailable')}",
            "AegisSmall",
        ))
        if item.get("crop_kind") == "center":
            story.append(_p("No face detected; centre crop used.", "AegisSmall"))
        if item.get("no_positive_evidence"):
            story.append(_p("No positive Grad-CAM evidence was returned for this item.", "AegisSmall"))
        story.append(Spacer(1, 3 * mm))
    story.append(_p(explanation.get("caveat") or CAM_CAVEAT, "AegisSmall"))


def _format_time(seconds: object) -> str:
    try:
        total = max(int(float(seconds)), 0)
    except (TypeError, ValueError, OverflowError):
        total = 0
    return f"{total // 60}:{total % 60:02d}"


def _audio_section(story: list, result: dict, duration: float | None):
    if result.get("media_type") != "video":
        return
    audio = result.get("audio") or {}
    story.append(_p("Audio evidence", "AegisSection"))
    if audio.get("status") == "ran":
        windows = audio.get("windows") or []
        if windows:
            story.append(_AudioTimeline(
                windows,
                duration or max((float(window.get("end", 0)) for window in windows), default=0.001),
                float(audio.get("threshold_used", 0.5)),
                float(audio.get("uncertain_margin", 0.15)),
            ))
        story.append(_p(
            f"Windows analyzed: {audio.get('chunks_analyzed', len(windows))}; "
            f"silent windows skipped: {audio.get('windows_skipped_silent', 0)}.",
            "AegisSmall",
        ))
    else:
        story.append(_p(f"Audio detector status: {audio.get('status', 'unavailable')}.", "AegisSmall"))
    story.append(_p(AUDIO_CAVEAT, "AegisSmall"))


def _methodology_rows(methodology: dict, result: dict) -> list[list[object]]:
    vision = methodology.get("vision") or {}
    audio = methodology.get("audio") or {}
    metrics = vision.get("metrics") or {}
    test_video = metrics.get("test_video") or {}
    frame_test = metrics.get("test_frame") or {}
    rows: list[list[object]] = [
        ["Methodology item", "Details"],
        ["Visual model", vision.get("model_id", "unavailable")],
        ["Visual model revision", vision.get("revision") or "not pinned in bundle metadata"],
        ["Visual threshold source", "aegis_meta.json validation thresholds"],
        ["Image threshold", (vision.get("thresholds") or {}).get("frame", "unavailable")],
        ["Video threshold", (vision.get("thresholds") or {}).get("video", "unavailable")],
        ["Video threshold/runtime match", (result.get("visual") or {}).get("threshold_validation_matches_runtime", "not applicable")],
        ["Visual test-frame sample size / AUC", f"{frame_test.get('n', 'unavailable')} / {frame_test.get('auc', 'unavailable')}"],
        ["Visual test-video sample size / AUC", f"{test_video.get('n', 'unavailable')} / {test_video.get('auc', 'unavailable')}"],
        ["Audio model", audio.get("model_id", "unavailable")],
        ["Audio model revision", audio.get("model_revision", "unavailable")],
        ["Audio threshold source", "audio_meta.json"],
        ["Audio threshold calibration", (result.get("audio") or {}).get("calibration_status", "not applicable")],
        ["Network", "Polygon Amoy is a testnet."],
        ["Upload and duration limits", "50 MB maximum; video duration is limited to 120 seconds."],
        ["Report integrity", "This PDF is unsigned and informational."],
    ]
    if (result.get("media_type") or "").lower() == "image":
        rows = [row for row in rows if row[0] != "Upload and duration limits"]
        rows.append(["Upload limit", "Images are limited to 15 MB."])
    return rows


def build_report_pdf(report: dict, explanation: dict | None) -> bytes:
    """Build an informational PDF in memory from server-computed report data."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=18 * mm,
        title="Aegis Media Authenticity Report",
        author="Aegis",
    )
    report_id = str(report.get("report_id", "unavailable"))
    result = report.get("result") or {}
    file_info = report.get("file") or {}
    evidence = report.get("evidence") or {}
    story: list = [
        _p("Aegis Media Authenticity Report", "AegisTitle"),
        _p(f"Report ID: {report_id} · Generated: {report.get('generated_at', 'unavailable')} UTC · App version: {report.get('app_version', 'unavailable')}", "AegisSmall"),
        _p("Summary", "AegisSection"),
    ]
    verdict = str(result.get("verdict", "INCONCLUSIVE"))
    meaning = VERDICT_MEANINGS.get(verdict, "The available evidence was not sufficient to reach a result.")
    story.extend([
        _p(f"Verdict: {verdict}"),
        _p(f"Diagnosis: {result.get('diagnosis') or 'not determined'}"),
        _p(meaning),
        _p(DISCLAIMER, "AegisSmall"),
        _p("File details", "AegisSection"),
    ])
    file_rows = [
        ["File field", "Server-observed value"],
        ["Display name", _safe_display_name(file_info.get("display_name"))],
        ["Media type", file_info.get("media_type", "unavailable")],
        ["Size in bytes", file_info.get("size", "unavailable")],
        ["Duration in seconds", file_info.get("duration_seconds", "not applicable")],
        ["SHA-256", file_info.get("sha256", "unavailable")],
        ["Perceptual hash", evidence.get("phash") or "unavailable"],
        ["C2PA manifest hash", evidence.get("manifest_hash") or "unavailable"],
    ]
    story.append(_table(file_rows, [42 * mm, 128 * mm]))
    story.extend([
        _p("Layer results", "AegisSection"),
        _table([
            ["Layer", "Server result"],
            ["Layer 1 · C2PA", result.get("c2pa_status", "unavailable")],
            ["Layer 2 · Registry", result.get("registry_status", "unavailable")],
        ], [42 * mm, 128 * mm]),
        _table(_registry_rows(report), [42 * mm, 128 * mm]),
    ])
    signer = result.get("signer") or {}
    if signer or result.get("signer_trust"):
        signer_rows = [
            ["Signer field", "Server-observed value"],
            ["Signer trust", result.get("signer_trust") or "unavailable"],
            ["Issuer", signer.get("issuer") or "unavailable"],
            ["Common name", signer.get("common_name") or "unavailable"],
            ["Algorithm", signer.get("alg") or "unavailable"],
            ["Certificate serial", signer.get("cert_serial_number") or "unavailable"],
            ["Certificate fingerprint", signer.get("cert_sha256") or "unavailable"],
            ["Creator declares AI generated", result.get("declared_ai_generated") if result.get("declared_ai_generated") is not None else "not available"],
        ]
        story.append(_table(signer_rows, [55 * mm, 115 * mm]))
    if result.get("provenance_note"):
        story.append(_p(result["provenance_note"], "AegisSmall"))

    registration = report.get("registration")
    if isinstance(registration, dict):
        story.extend([
            _p("Testnet registration", "AegisSection"),
            _table([
                ["Registration field", "Server result"],
                ["Status", registration.get("status", "unavailable")],
                ["Network", registration.get("network", "unavailable")],
                ["Block number", registration.get("block_number", "unavailable")],
                ["Transaction hash", registration.get("tx_hash", "unavailable")],
                ["Manifest hash", registration.get("manifest_hash", "unavailable")],
                ["Falcon key hash", registration.get("falcon_key_hash", "unavailable")],
                ["Perceptual hash", registration.get("phash", "unavailable")],
            ], [55 * mm, 115 * mm]),
        ])

    visual = result.get("visual") or {}
    audio = result.get("audio") or {}
    if visual.get("status") == "ran" or audio.get("status") not in {"", "not_applicable", None}:
        story.append(_table([
            ["Layer 3 detector", "Status / score / threshold / calibration / model"],
            ["Visual", f"{visual.get('status', 'unavailable')} / {visual.get('score', 'unavailable')} / "
             f"{visual.get('threshold_used', 'unavailable')} / n/a / {evaluator_name(visual)}"],
            ["Audio", f"{audio.get('status', 'not applicable')} / {audio.get('score', 'unavailable')} / "
             f"{audio.get('threshold_used', 'unavailable')} / {audio.get('calibration_status', 'unavailable')} / "
             f"{audio.get('model_label', 'unavailable')}"],
        ], [38 * mm, 132 * mm]))
    elif result.get("c2pa_status") != "ABSENT" or result.get("on_chain_match"):
        story.append(_p("Layer 3: Not needed: resolved by provenance layers.", "AegisSmall"))
    else:
        story.append(_p("Layer 3: unavailable; visual and audio detectors did not produce results.", "AegisSmall"))

    _visual_section(story, result, explanation)
    _audio_section(story, result, file_info.get("duration_seconds"))
    story.extend([
        _p("Reasoning", "AegisSection"),
        _p(result.get("reason", "No server reasoning was provided.")),
        _p(f"Triggered by: {', '.join(result.get('triggered_by') or []) or 'none'}", "AegisSmall"),
        _p("Methodology and limitations", "AegisSection"),
        _table(_methodology_rows(report.get("methodology") or {}, result), [55 * mm, 115 * mm]),
        Spacer(1, 4 * mm),
        _p(
            "Visual benchmark metrics come from the FaceForensics++ C23 evaluation metadata and do not "
            "predict performance on other generators, datasets, or compression levels. Audio calibration "
            "status of none or provisional means its threshold is not validated. Report generation re-uploads "
            "and re-analyzes the media.",
            "AegisSmall",
        ),
    ])

    def draw_footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(18 * mm, 9 * mm, sanitize_pdf_string(report_id, 80, escape_markup=False))
        canvas.drawRightString(
            A4[0] - 18 * mm,
            9 * mm,
            sanitize_pdf_string(f"Page {document.page}", 30, escape_markup=False),
        )
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return buffer.getvalue()


def evaluator_name(visual: dict) -> str:
    return str(visual.get("model_label") or "SigLIP-2 fine-tuned visual detector")
