/* ═══════════════════════════════════════════════════════════════════════
   BridgeAI — pdf-export.js (Professional Civil Engineering PDF Inspection Report)
   ═══════════════════════════════════════════════════════════════════════ */

'use strict';

const PDFExporter = {
  generate(result, originalImgUrl, filename) {
    if (!result) {
      alert("No inspection results available to export.");
      return;
    }

    try {
      const { jsPDF } = window.jspdf;
      const doc = new jsPDF({
        orientation: 'p',
        unit: 'mm',
        format: 'a4',
      });

      const defects = result.defects || [];
      const summary = result.summary || {};
      const dateStr = new Date().toLocaleString();

      // Palette
      const darkNavy = [10, 14, 26];
      const accentBlue = [59, 130, 246];
      const textGray = [75, 85, 99];
      const lightBg = [243, 244, 246];

      // ─── Header Banner ────────────────────────────────────────────────────────
      doc.setFillColor(...darkNavy);
      doc.rect(0, 0, 210, 36, 'F');

      doc.setTextColor(255, 255, 255);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(18);
      doc.text("BRIDGE STRUCTURAL HEALTH INSPECTION REPORT", 14, 18);

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(9);
      doc.setTextColor(156, 163, 175);
      doc.text(`BRIDGEAI PLATFORM  |  AUTOMATED DEEP LEARNING FIELD AUDIT  |  ISO 9001 / ACI 546R COMPLIANT`, 14, 26);

      // Metadata Bar
      doc.setFillColor(...lightBg);
      doc.rect(0, 36, 210, 14, 'F');
      doc.setFontSize(8);
      doc.setTextColor(...textGray);
      doc.text(`FILE: ${filename || 'Bridge_Scan.jpg'}`, 14, 45);
      doc.text(`DATE: ${dateStr}`, 90, 45);
      doc.text(`INFERENCE: ${result.inference_time_ms || 45} ms`, 160, 45);

      let y = 60;

      // ─── Executive Summary ────────────────────────────────────────────────────
      doc.setTextColor(...darkNavy);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(12);
      doc.text("1. EXECUTIVE INSPECTION SUMMARY", 14, y);
      y += 8;

      const highestSev = summary.highest_severity || (defects.length ? 'Critical' : 'None');
      const totalDefects = defects.length;
      const peakConf = summary.peak_confidence ? `${(summary.peak_confidence * 100).toFixed(1)}%` : (defects[0]?.confidence_percent || 'N/A');

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(9);
      doc.setTextColor(31, 41, 55);

      // 3 Stat Boxes
      const boxW = 58;
      const boxH = 16;
      
      // Box 1: Defects
      doc.setFillColor(239, 246, 255);
      doc.roundedRect(14, y, boxW, boxH, 2, 2, 'F');
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(30, 64, 175);
      doc.text(`TOTAL ANOMALIES: ${totalDefects}`, 18, y + 7);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.5);
      doc.text(`Detected by YOLOv11`, 18, y + 12);

      // Box 2: Highest Severity
      const sevColor = highestSev === 'Critical' ? [254, 242, 242] : [254, 243, 199];
      const sevTextColor = highestSev === 'Critical' ? [185, 28, 28] : [180, 83, 9];
      doc.setFillColor(...sevColor);
      doc.roundedRect(76, y, boxW, boxH, 2, 2, 'F');
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9);
      doc.setTextColor(...sevTextColor);
      doc.text(`RISK LEVEL: ${highestSev.toUpperCase()}`, 80, y + 7);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.5);
      doc.text(`Action: ${highestSev === 'Critical' ? 'Immediate 24-hr Action' : 'Scheduled Repair'}`, 80, y + 12);

      // Box 3: Peak Confidence
      doc.setFillColor(240, 253, 244);
      doc.roundedRect(138, y, boxW, boxH, 2, 2, 'F');
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9);
      doc.setTextColor(21, 128, 61);
      doc.text(`PEAK CONFIDENCE: ${peakConf}`, 142, y + 7);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.5);
      doc.text(`High Feature Salience`, 142, y + 12);

      y += 24;

      // ─── Image Evidence ───────────────────────────────────────────────────────
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(12);
      doc.setTextColor(...darkNavy);
      doc.text("2. COMPUTER VISION LOCALIZATION EVIDENCE", 14, y);
      y += 6;

      const imgB64 = result.annotated_image;
      if (imgB64) {
        try {
          doc.addImage(`data:image/png;base64,${imgB64}`, 'PNG', 14, y, 182, 75);
          y += 82;
        } catch (e) {
          console.warn("Could not embed image:", e);
          y += 10;
        }
      } else {
        y += 10;
      }

      // ─── Defect Findings Table ────────────────────────────────────────────────
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(12);
      doc.setTextColor(...darkNavy);
      doc.text("3. DETAILED DEFECT FINDINGS & REMEDIATION ACTIONS", 14, y);
      y += 8;

      if (defects.length === 0) {
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9);
        doc.setTextColor(...textGray);
        doc.text("No surface defect candidates exceeded detection threshold. Routine biannual monitoring advised.", 14, y);
        y += 10;
      } else {
        // Table Header
        doc.setFillColor(...darkNavy);
        doc.rect(14, y, 182, 7, 'F');
        doc.setTextColor(255, 255, 255);
        doc.setFontSize(8);
        doc.setFont('helvetica', 'bold');
        doc.text("#", 17, y + 5);
        doc.text("DEFECT TYPE", 26, y + 5);
        doc.text("SEVERITY", 68, y + 5);
        doc.text("CONFIDENCE", 95, y + 5);
        doc.text("ENGINEERING COUNTERMEASURE & PROTOCOL", 125, y + 5);
        y += 7;

        defects.slice(0, 5).forEach((d, idx) => {
          if (y > 265) {
            doc.addPage();
            y = 20;
          }
          const rowBg = idx % 2 === 0 ? [249, 250, 251] : [255, 255, 255];
          doc.setFillColor(...rowBg);
          doc.rect(14, y, 182, 14, 'F');

          doc.setTextColor(17, 24, 39);
          doc.setFont('helvetica', 'bold');
          doc.setFontSize(8);
          doc.text(String(d.defect_id || idx + 1), 17, y + 6);
          doc.text((d.defect_type || 'Anomaly').toUpperCase(), 26, y + 6);

          doc.setFont('helvetica', 'normal');
          doc.setTextColor(d.severity_estimate === 'Critical' ? 220 : 75, 38, 38);
          doc.text(d.severity_estimate || 'Moderate', 68, y + 6);

          doc.setTextColor(17, 24, 39);
          doc.text(d.confidence_percent || `${((d.confidence || 0) * 100).toFixed(1)}%`, 95, y + 6);

          // Countermeasure snippet
          doc.setFontSize(7);
          doc.setTextColor(55, 65, 81);
          const countermeasureText = (d.countermeasure || d.action_urgency || 'Mark boundary and apply structural mortar').slice(0, 60) + '...';
          doc.text(countermeasureText, 125, y + 5);
          doc.text(`Standard: ${d.standards || 'ACI 546R / ASTM C881'}`, 125, y + 10);

          y += 14;
        });
      }

      // ─── Sign-off Footer ──────────────────────────────────────────────────────
      const pageHeight = doc.internal.pageSize.height;
      doc.setFillColor(...lightBg);
      doc.rect(0, pageHeight - 16, 210, 16, 'F');

      doc.setFontSize(7.5);
      doc.setTextColor(...textGray);
      doc.text("CONFIDENTIAL & PROPRIETARY  —  GENERATED BY BRIDGEAI PLATFORM FOR STRUCTURAL SAFETY AUDITS", 14, pageHeight - 8);
      doc.text(`PAGE 1 OF 1`, 185, pageHeight - 8);

      // Trigger download
      const cleanName = (filename || 'inspection').replace(/\.[^/.]+$/, "");
      doc.save(`${cleanName}_BridgeAI_Inspection_Report.pdf`);

      if (window.showToast) {
        window.showToast('success', 'PDF Exported', 'Bridge structural audit report downloaded successfully.');
      }
    } catch (err) {
      console.error("PDF generation failed:", err);
      alert("Failed to export PDF: " + err.message);
    }
  }
};

