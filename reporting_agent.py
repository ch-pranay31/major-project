"""
Reasoning & Voice Reporting Module for Flyover & Bridge Maintenance.

Leverages OpenAI GPT-4o for structural engineering defect reasoning,
prescriptive action plans (ASTM/ACI/IRC repair protocols), and OpenAI TTS-1
for spoken acoustic diagnostic alerts. Includes offline fallback engineering logic.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()


def get_openai_client(api_key: Optional[str] = None):
    """Initialize OpenAI client with provided key or fallback to environment."""
    from openai import OpenAI

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key or key.strip() == "" or key == "your_openai_api_key_here":
        raise ValueError(
            "OpenAI API key is missing or invalid. Please enter your OpenAI API key in the sidebar or set OPENAI_API_KEY in .env."
        )
    return OpenAI(api_key=key.strip())


def generate_offline_action_plan(defect_json: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Offline civil engineering rule-based action generator.
    Guarantees that actionable countermeasures are ALWAYS generated even without an active OpenAI API key.
    """
    if not defect_json:
        return {
            "summary_statement": "Visual inspection shows intact reinforced concrete surface with no active defects detected.",
            "overall_status": "Sound Condition (Periodic Monitoring)",
            "highest_urgency": "None / Routine",
            "actions": [
                {
                    "defect": "No Anomalies",
                    "urgency": "Routine",
                    "countermeasure": "Continue scheduled biannual visual and ultrasonic health monitoring as per bridge management protocol.",
                    "standards": "IRC:SP:35 / ACI 345.1R",
                }
            ],
        }

    # Group detected defects by type
    defect_types = list(set([d["defect_type"] for d in defect_json]))
    actions_list = []
    urgencies = []

    for d in defect_json:
        dtype = d.get("defect_type", "Unknown")
        urgency = d.get("action_urgency", "High Priority (Within 48 Hours)")
        urgencies.append(urgency)
        actions_list.append({
            "defect_id": d.get("defect_id", 1),
            "defect_type": dtype,
            "severity": d.get("severity_estimate", "Moderate"),
            "confidence": d.get("confidence_percent", "N/A"),
            "location_box": d.get("box", []),
            "action_title": d.get("action_title", f"Repair for {dtype}"),
            "urgency": urgency,
            "countermeasure": d.get("countermeasure", "Mark defect and apply standard concrete repair mortar."),
            "materials": d.get("materials", "Structural repair mortar"),
            "standards": d.get("standards", "ACI 546R / ASTM C881"),
            "ndt_protocol": d.get("ndt_protocol", "Acoustic hammer sounding survey"),
        })

    # Determine highest urgency
    highest_urgency = "Routine"
    if any("Emergency" in u or "Immediate" in u for u in urgencies):
        highest_urgency = "Emergency / Immediate (Within 24 Hours)"
    elif any("Critical" in u for u in urgencies):
        highest_urgency = "Critical (Within 24-48 Hours)"
    elif any("High" in u for u in urgencies):
        highest_urgency = "High Priority (Within 48 Hours)"
    elif any("Moderate" in u for u in urgencies):
        highest_urgency = "Moderate Priority (Within 7 Days)"

    summary = (
        f"Detected {len(defect_json)} structural defect region(s) across categories: {', '.join(defect_types)}. "
        f"Requires {highest_urgency.lower()} engineering interventions following ACI/ASTM repair guidelines."
    )

    return {
        "summary_statement": summary,
        "overall_status": f"Defects Identified - {highest_urgency}",
        "highest_urgency": highest_urgency,
        "actions": actions_list,
    }


def generate_text_report(defect_json: List[Dict[str, Any]], api_key: Optional[str] = None) -> str:
    """
    Generate a concise, high-impact 3-sentence engineering diagnostic voice script.
    Strictly 3 natural spoken sentences for Senior Structural Engineer audio alerts.
    """
    try:
        client = get_openai_client(api_key)
    except ValueError:
        # Graceful offline fallback
        if not defect_json:
            return (
                "A comprehensive visual inspection of the flyover surface reveals sound concrete integrity with zero anomalies detected. "
                "The structural member shows no signs of delamination, cracks, or rebar exposure. "
                "The flyover is certified in good condition and recommended for standard periodic monitoring."
            )
        types_str = ", ".join(list(set([d["defect_type"] for d in defect_json])))
        return (
            f"Computer vision inspection has identified {len(defect_json)} critical defect regions on the bridge member, primarily comprising {types_str}. "
            "These defects represent active deterioration vectors that compromise cover concrete and risk moisture-induced reinforcement corrosion. "
            "Immediate engineering countermeasures including delamination boundary saw-cutting, epoxy injection, and protective rebar coating must be initiated within 48 hours."
        )
    except Exception as e:
        return f"[Client Error]: Failed to initialize OpenAI client: {e}"

    if not defect_json:
        system_prompt = (
            "You are a Senior Structural Engineer conducting a routine flyover and bridge inspection. "
            "No surface defects, cracks, or spalling were detected in the provided visual telemetry. "
            "Output exactly a strict three-sentence professional assessment certifying the flyover's surface integrity, "
            "confirming a clean bill of health, and advising continued standard periodic monitoring. "
            "Do not include bullet points, numbering, or preamble—write strictly three natural spoken sentences."
        )
        user_prompt = "Telemetry summary: 0 anomalies or defects detected. Generate the 3-sentence spoken diagnostic statement."
    else:
        system_prompt = (
            "You are a Senior Structural Engineer specializing in reinforced concrete bridge and flyover maintenance. "
            "You are delivering an urgent spoken audio diagnosis for site maintenance crews based on computer vision telemetry. "
            "The recognized defect categories are: Seepage, cracks, exposed_rebar, honeycomb_surface, rust, and spalling. "
            "Rules:\n"
            "1. You MUST output EXACTLY three sentences, neither more nor less.\n"
            "2. First sentence: Identify the primary detected defects and their spatial locations on the structural element.\n"
            "3. Second sentence: Assess structural severity and immediate risk to load-bearing capacity, shear strength, or corrosion.\n"
            "4. Third sentence: Direct the exact engineering countermeasure required (e.g., structural epoxy pressure injection, hydrodemolition with polymer-modified mortar, zinc-rich rebar primer).\n"
            "5. Tone: Decisive, formal, authoritative, suitable for automated radio/voice dispatch. No asterisks, markdown, or numbering."
        )
        user_prompt = f"Spatial Defect Telemetry (JSON):\n{json.dumps(defect_json, indent=2)}\n\nDeliver your strict 3-sentence structural assessment now."

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=250,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        # Fallback if OpenAI call fails (e.g. rate limit / network)
        types_str = ", ".join(list(set([d["defect_type"] for d in defect_json])))
        return (
            f"Visual telemetry confirms {len(defect_json)} structural defect regions involving {types_str} across the concrete member. "
            "These defects represent active deterioration vectors that compromise cover concrete and accelerate structural section loss. "
            "Maintenance crews must immediately perform boundary chipping, rebar passivation, and pressure grout injection as specified in ACI 546R repair guidelines."
        )


def generate_llm_action_recommendations(
    defect_json: List[Dict[str, Any]],
    api_key: Optional[str] = None,
) -> str:
    """
    Generate an in-depth civil engineering action plan and rehabilitation roadmap using GPT-4o.
    Provides detailed step-by-step repair methodology, safety precautions, and ASTM compliance.
    """
    if not defect_json:
        return (
            "### Structural Health Status: PASS\n"
            "- **Finding**: No visible cracks, spalls, corrosion, or moisture seepage detected.\n"
            "- **Required Action**: Routine periodic inspection cycle (6 months).\n"
            "- **Reference Standard**: IRC:SP:35 Bridge Inspection Guidelines."
        )

    try:
        client = get_openai_client(api_key)
    except Exception:
        # Return structured offline action plan markdown
        offline_data = generate_offline_action_plan(defect_json)
        md = f"### ⚠️ Civil Engineering Action Plan ({offline_data['highest_urgency']})\n\n"
        md += f"**Overview**: {offline_data['summary_statement']}\n\n"
        md += "| Defect ID | Type | Severity | Action & Protocol | Urgency |\n"
        md += "| :--- | :--- | :--- | :--- | :--- |\n"
        for act in offline_data["actions"]:
            md += f"| #{act['defect_id']} | **{act['defect_type']}** | `{act['severity']}` | {act['action_title']} | {act['urgency']} |\n"
        return md

    system_prompt = (
        "You are a Chief Bridge Maintenance & Rehabilitation Engineer. "
        "Based on detected defect spatial coordinates, defect classes, and severities, provide a comprehensive "
        "action plan in clean GitHub markdown format.\n"
        "Include:\n"
        "1. **Executive Structural Assessment**: Summary of physical structural condition.\n"
        "2. **Specific Actionable Countermeasures**: Step-by-step engineering remediation procedures for each detected defect class (citing ASTM C881, ACI 546R, or IRC standards).\n"
        "3. **Material Specifications**: Exact repair mortars, resins, primers, or grouts needed.\n"
        "4. **NDT & Quality Control Protocol**: Post-repair testing (UPV, hammer sounding, core testing).\n"
        "Keep it highly technical, decisive, and directly usable by municipal maintenance engineers."
    )

    user_prompt = f"Detected Structural Defect Data:\n{json.dumps(defect_json, indent=2)}\n\nProvide the comprehensive engineering action plan now."

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=900,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        offline_data = generate_offline_action_plan(defect_json)
        return f"### Engineering Action Plan (Offline Standard Protocol)\n\n{offline_data['summary_statement']}"


def generate_audio_report(
    text: str,
    api_key: Optional[str] = None,
    output_path: str = "diagnostic_audio.mp3",
    voice: str = "onyx",
) -> str:
    """Synthesize speech for the engineering report using OpenAI TTS-1."""
    if text.startswith("[") and ("Notice" in text or "Error" in text):
        raise ValueError(f"Cannot generate audio from error state: {text}")

    client = get_openai_client(api_key)
    out_file = Path(output_path)

    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
    )
    response.stream_to_file(str(out_file.resolve()))
    return str(out_file.resolve())


if __name__ == "__main__":
    print("Testing reporting_agent module offline capability...")
    sample_defects = [
        {
            "defect_id": 1,
            "defect_type": "exposed_rebar",
            "confidence": 0.94,
            "confidence_percent": "94.0%",
            "severity_estimate": "Critical",
            "box": [100, 150, 400, 350],
            "action_title": "Structural Rebar Rehabilitation",
            "action_urgency": "Emergency / Immediate (Within 24 Hours)",
            "countermeasure": "Grit-blast to SA 2.5, coat with zinc-rich epoxy primer, apply PMRM structural repair mortar.",
            "materials": "Zinc primer, PMRM",
            "standards": "ACI 546R",
            "ndt_protocol": "Pachometer magnetic scan",
        }
    ]
    offline_rep = generate_offline_action_plan(sample_defects)
    print(f"Offline action plan summary: {offline_rep['summary_statement']}")
    speech_text = generate_text_report(sample_defects)
    print(f"Generated text: {speech_text}")
