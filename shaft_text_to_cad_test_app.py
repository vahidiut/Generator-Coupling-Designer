import base64
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import requests
import streamlit as st


# =============================
# Engineering model
# =============================

@dataclass
class ShaftInput:
    life_hours: float
    rpm: float
    torque_nm: float
    safety_factor: float
    base_length_mm: float
    base_diameter_mm: float
    shaft_style: str
    material_name: str
    yield_strength_mpa: float
    ultimate_strength_mpa: float
    notes: str = ""


@dataclass
class ShaftOutput:
    life_cycles: float
    life_factor: float
    allowable_shear_mpa: float
    required_core_d_mm: float
    recommended_core_d_mm: float
    recommended_total_length_mm: float
    left_seat_d_mm: float
    right_seat_d_mm: float
    left_seat_len_mm: float
    center_len_mm: float
    right_seat_len_mm: float
    fillet_r_mm: float
    prompt: str


def round_up(value: float, step: float = 0.5) -> float:
    n = math.ceil(value / step)
    return round(n * step, 3)


def life_factor_from_cycles(cycles: float) -> float:
    if cycles <= 1e5:
        return 1.00
    if cycles <= 1e6:
        return 0.92
    if cycles <= 1e7:
        return 0.84
    if cycles <= 1e8:
        return 0.76
    return 0.70


def estimate_allowable_shear_mpa(
    yield_strength_mpa: float,
    ultimate_strength_mpa: float,
    safety_factor: float,
    life_factor: float,
) -> float:
    base_shear = min(0.30 * yield_strength_mpa, 0.18 * ultimate_strength_mpa)
    return base_shear * life_factor / safety_factor


def required_solid_shaft_diameter_mm(torque_nm: float, allowable_shear_mpa: float) -> float:
    torque_nmm = torque_nm * 1000.0
    d_cubed = (16.0 * torque_nmm) / (math.pi * allowable_shear_mpa)
    return d_cubed ** (1.0 / 3.0)


def build_design_prompt(inp: ShaftInput, rec: dict) -> str:
    default_shape = (
        f"Default shaft shape: {inp.shaft_style}, "
        f"base diameter about {inp.base_diameter_mm:.1f} mm, "
        f"base length about {inp.base_length_mm:.1f} mm."
    )

    return f"""
Create a clean mechanical CAD model of a shaft.

Engineering intent:
- Material: {inp.material_name}
- Target life: {inp.life_hours:.1f} hours
- Rotational speed: {inp.rpm:.1f} rpm
- Applied torque: {inp.torque_nm:.1f} N·m
- Safety factor: {inp.safety_factor:.2f}
- Recommended minimum core diameter: {rec['recommended_core_d_mm']:.1f} mm
- Recommended total length: {rec['recommended_total_length_mm']:.1f} mm
- Left seat diameter: {rec['left_seat_d_mm']:.1f} mm
- Right seat diameter: {rec['right_seat_d_mm']:.1f} mm
- Left seat length: {rec['left_seat_len_mm']:.1f} mm
- Center length: {rec['center_len_mm']:.1f} mm
- Right seat length: {rec['right_seat_len_mm']:.1f} mm
- Fillet radius around shoulders: {rec['fillet_r_mm']:.1f} mm

Use this base intent:
- {default_shape}
- Keep the shaft symmetric only if it matches the dimensions above.
- Make it a manufacturable stepped shaft with smooth shoulder transitions.
- Prioritize mechanical plausibility over artistic interpretation.
- Output one shaft only.
- No background scene, no annotations, no fixtures.

Additional user notes:
{inp.notes or 'None'}
""".strip()


def synthesize_shaft(inp: ShaftInput) -> ShaftOutput:
    life_cycles = inp.life_hours * inp.rpm * 60.0
    life_factor = life_factor_from_cycles(life_cycles)

    allowable_shear = estimate_allowable_shear_mpa(
        inp.yield_strength_mpa,
        inp.ultimate_strength_mpa,
        inp.safety_factor,
        life_factor,
    )

    required_d = required_solid_shaft_diameter_mm(inp.torque_nm, allowable_shear)
    recommended_core_d = max(round_up(required_d, 0.5), inp.base_diameter_mm)

    left_seat_d = round_up(recommended_core_d * 1.10, 0.5)
    right_seat_d = round_up(recommended_core_d * 1.20, 0.5)

    left_seat_len = round_up(recommended_core_d * 1.2, 1.0)
    center_len = round_up(max(inp.base_length_mm * 0.45, recommended_core_d * 3.0), 1.0)
    right_seat_len = round_up(recommended_core_d * 1.6, 1.0)

    total_length = round_up(left_seat_len + center_len + right_seat_len, 1.0)
    fillet_r = round_up(max(1.0, recommended_core_d * 0.04), 0.5)

    rec = {
        "recommended_core_d_mm": recommended_core_d,
        "recommended_total_length_mm": total_length,
        "left_seat_d_mm": left_seat_d,
        "right_seat_d_mm": right_seat_d,
        "left_seat_len_mm": left_seat_len,
        "center_len_mm": center_len,
        "right_seat_len_mm": right_seat_len,
        "fillet_r_mm": fillet_r,
    }

    prompt = build_design_prompt(inp, rec)

    return ShaftOutput(
        life_cycles=round(life_cycles, 2),
        life_factor=life_factor,
        allowable_shear_mpa=round(allowable_shear, 3),
        required_core_d_mm=round(required_d, 3),
        recommended_core_d_mm=recommended_core_d,
        recommended_total_length_mm=total_length,
        left_seat_d_mm=left_seat_d,
        right_seat_d_mm=right_seat_d,
        left_seat_len_mm=left_seat_len,
        center_len_mm=center_len,
        right_seat_len_mm=right_seat_len,
        fillet_r_mm=fillet_r,
        prompt=prompt,
    )


# =============================
# Local drawing generation
# =============================

def draw_dimension(ax, x1, x2, y, text, text_offset=3):
    ax.plot([x1, x1], [0, y], linewidth=0.8)
    ax.plot([x2, x2], [0, y], linewidth=0.8)
    ax.annotate(
        "",
        xy=(x1, y),
        xytext=(x2, y),
        arrowprops=dict(arrowstyle="<->", lw=0.8),
    )
    ax.text((x1 + x2) / 2, y + text_offset, text, ha="center", va="bottom", fontsize=9)


def draw_vertical_diameter(ax, x, d, label, side="left"):
    half = d / 2
    offset = 18 if side == "right" else -18
    text_x = x + offset
    ax.annotate(
        "",
        xy=(x, -half),
        xytext=(x, half),
        arrowprops=dict(arrowstyle="<->", lw=0.8),
    )
    ax.text(text_x, 0, label, ha="center", va="center", rotation=90, fontsize=9)


def create_shaft_drawing(inp: ShaftInput, out: ShaftOutput, output_dir: str = "outputs") -> dict:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = out_dir / "shaft_drawing.pdf"
    svg_path = out_dir / "shaft_drawing.svg"
    png_path = out_dir / "shaft_drawing.png"

    l1 = out.left_seat_len_mm
    l2 = out.center_len_mm
    l3 = out.right_seat_len_mm

    d1 = out.left_seat_d_mm
    d2 = out.recommended_core_d_mm
    d3 = out.right_seat_d_mm

    total_len = out.recommended_total_length_mm

    x0 = 0
    x1 = l1
    x2 = l1 + l2
    x3 = total_len

    fig, ax = plt.subplots(figsize=(14, 8))

    # Shaft outline
    for start, length, dia in [(x0, l1, d1), (x1, l2, d2), (x2, l3, d3)]:
        rect = Rectangle((start, -dia / 2), length, dia, fill=False, linewidth=1.5)
        ax.add_patch(rect)

    # Shoulder lines
    ax.plot([x1, x1], [-d1 / 2, d1 / 2], linewidth=1.2)
    ax.plot([x2, x2], [-d3 / 2, d3 / 2], linewidth=1.2)

    # Centerline
    ax.plot([x0 - 10, x3 + 10], [0, 0], linestyle="--", linewidth=0.8)

    # Dimensions - horizontal
    top_y1 = max(d1, d2, d3) / 2 + 20
    top_y2 = top_y1 + 18
    top_y3 = top_y2 + 18

    draw_dimension(ax, x0, x1, top_y1, f"{l1:.1f} mm")
    draw_dimension(ax, x1, x2, top_y1, f"{l2:.1f} mm")
    draw_dimension(ax, x2, x3, top_y1, f"{l3:.1f} mm")
    draw_dimension(ax, x0, x3, top_y2, f"Overall = {total_len:.1f} mm")
    draw_dimension(ax, x1, x2, top_y3, f"Core section = {l2:.1f} mm")

    # Diameters
    draw_vertical_diameter(ax, x0 + l1 / 2, d1, f"Ø{d1:.1f}", side="left")
    draw_vertical_diameter(ax, x1 + l2 / 2, d2, f"Ø{d2:.1f}", side="right")
    draw_vertical_diameter(ax, x2 + l3 / 2, d3, f"Ø{d3:.1f}", side="right")

    # Fillet note
    ax.text(x3 + 10, -max(d1, d2, d3) / 2 - 15, f"Fillet radius: R{out.fillet_r_mm:.1f} mm", fontsize=10)

    # Drawing notes
    note_y = -max(d1, d2, d3) / 2 - 35
    ax.text(x0, note_y, f"Material: {inp.material_name}", fontsize=10)
    ax.text(x0, note_y - 8, f"Torque: {inp.torque_nm:.1f} N·m", fontsize=10)
    ax.text(x0, note_y - 16, f"Speed: {inp.rpm:.1f} rpm", fontsize=10)
    ax.text(x0, note_y - 24, f"Target life: {inp.life_hours:.1f} h", fontsize=10)
    ax.text(x0, note_y - 32, f"Safety factor: {inp.safety_factor:.2f}", fontsize=10)

    # Title block
    title_x = total_len * 0.62
    title_y = -max(d1, d2, d3) / 2 - 55
    title_w = total_len * 0.35
    title_h = 35
    ax.add_patch(Rectangle((title_x, title_y), title_w, title_h, fill=False, linewidth=1.0))
    ax.text(title_x + 3, title_y + 26, "TITLE: Generated Shaft Drawing", fontsize=10, va="center")
    ax.text(title_x + 3, title_y + 18, f"STYLE: {inp.shaft_style}", fontsize=9, va="center")
    ax.text(title_x + 3, title_y + 10, "UNITS: mm", fontsize=9, va="center")
    ax.text(title_x + 3, title_y + 2, "VIEW: Side View", fontsize=9, va="bottom")

    ax.set_title("Shaft Technical Drawing", fontsize=16)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-25, total_len + 70)
    ax.set_ylim(-max(d1, d2, d3) / 2 - 95, max(d1, d2, d3) / 2 + 70)
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "pdf": str(pdf_path.resolve()),
        "svg": str(svg_path.resolve()),
        "png": str(png_path.resolve()),
    }


# =============================
# Zoo REST API
# =============================

def _auth_headers() -> dict:
    token = os.getenv("ZOO_API_TOKEN", "").strip()
    if not token:
        raise ValueError("ZOO_API_TOKEN is not set.")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _extract_status(obj) -> str:
    if isinstance(obj, dict):
        for key in ("status", "state"):
            if key in obj and obj[key] is not None:
                return str(obj[key]).lower()
    return str(obj).lower()


def _find_step_base64(obj):
    if not isinstance(obj, dict):
        return None

    if "step" in obj and isinstance(obj["step"], str):
        return obj["step"]

    outputs = obj.get("outputs")
    if isinstance(outputs, dict):
        for key in ("step", "source.step", "output.step"):
            if isinstance(outputs.get(key), str):
                return outputs[key]

        files = outputs.get("files")
        if isinstance(files, dict):
            for key in ("step", "source.step", "output.step"):
                if isinstance(files.get(key), str):
                    return files[key]

    result = obj.get("result")
    if isinstance(result, dict):
        if isinstance(result.get("step"), str):
            return result["step"]

        outputs = result.get("outputs")
        if isinstance(outputs, dict):
            for key in ("step", "source.step", "output.step"):
                if isinstance(outputs.get(key), str):
                    return outputs[key]

            files = outputs.get("files")
            if isinstance(files, dict):
                for key in ("step", "source.step", "output.step"):
                    if isinstance(files.get(key), str):
                        return files[key]

    return None


def _find_gltf_base64(obj):
    if not isinstance(obj, dict):
        return None

    outputs = obj.get("outputs")
    if isinstance(outputs, dict):
        for key in ("gltf", "source.gltf", "output.gltf"):
            if isinstance(outputs.get(key), str):
                return outputs[key]
    return None


def _decode_base64_padded(data: str) -> bytes:
    data = data.strip()
    missing = len(data) % 4
    if missing:
        data += "=" * (4 - missing)
    return base64.b64decode(data)


def call_zoo_text_to_cad(prompt: str, output_dir: str = "outputs") -> dict:
    try:
        headers = _auth_headers()

        create_url = "https://api.zoo.dev/ai/text-to-cad/step"
        create_payload = {"prompt": prompt}

        create_resp = requests.post(create_url, headers=headers, json=create_payload, timeout=120)

        if not create_resp.ok:
            return {
                "ok": False,
                "stage": "create",
                "status_code": create_resp.status_code,
                "message": create_resp.text,
            }

        created = create_resp.json()
        request_id = created.get("id")

        if not request_id:
            return {
                "ok": False,
                "stage": "create",
                "message": "No request ID returned.",
                "raw": created,
            }

        poll_url = f"https://api.zoo.dev/user/text-to-cad/{request_id}"
        latest = None

        for _ in range(60):
            poll_resp = requests.get(poll_url, headers=headers, timeout=60)

            if not poll_resp.ok:
                return {
                    "ok": False,
                    "stage": "poll",
                    "request_id": request_id,
                    "status_code": poll_resp.status_code,
                    "message": poll_resp.text,
                }

            latest = poll_resp.json()
            status_text = _extract_status(latest)

            if any(word in status_text for word in ["completed", "complete", "success", "finished"]):
                break

            if any(word in status_text for word in ["failed", "error"]):
                return {
                    "ok": False,
                    "stage": "poll",
                    "request_id": request_id,
                    "status": status_text,
                    "raw": latest,
                }

            time.sleep(10)
        else:
            return {
                "ok": False,
                "stage": "poll",
                "request_id": request_id,
                "message": "Timed out locally, but Zoo may still be working. Try again later with this request_id.",
                "raw": latest,
            }

        final_resp = requests.get(poll_url, headers=headers, timeout=60)

        if not final_resp.ok:
            return {
                "ok": False,
                "stage": "final_fetch",
                "request_id": request_id,
                "status_code": final_resp.status_code,
                "message": final_resp.text,
            }

        final_json = final_resp.json()
        step_base64 = _find_step_base64(final_json)
        gltf_base64 = _find_gltf_base64(final_json)

        if not step_base64:
            return {
                "ok": False,
                "stage": "decode",
                "request_id": request_id,
                "message": "Could not find STEP data in final response.",
                "raw": final_json,
            }

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        step_path = out_dir / "shaft_generated.step"
        step_bytes = _decode_base64_padded(step_base64)
        with open(step_path, "wb") as f:
            f.write(step_bytes)

        gltf_path = None
        if gltf_base64:
            gltf_path = out_dir / "shaft_generated.gltf"
            gltf_bytes = _decode_base64_padded(gltf_base64)
            with open(gltf_path, "wb") as f:
                f.write(gltf_bytes)

        return {
            "ok": True,
            "request_id": str(request_id),
            "step_file": str(step_path.resolve()),
            "gltf_file": str(gltf_path.resolve()) if gltf_path else None,
        }

    except Exception as e:
        return {
            "ok": False,
            "message": str(e),
        }


# =============================
# Streamlit UI
# =============================

st.set_page_config(page_title="Shaft Text-to-CAD Test", layout="wide")
st.title("Coupling Shaft Design")
st.caption("Engineering Design Project by Vahid under supervision of Dr.Shirazi")

with st.sidebar:
    st.subheader("")
    token_exists = bool(os.getenv("ZOO_API_TOKEN"))
    st.write(f"Ready to Design: {'Yes' if token_exists else 'No'}")
    send_to_api = st.checkbox("Design", value=False)
    st.info("Designing may takes more than two minutes")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Inputs")
    life_hours = st.number_input("Target Real Working life (hours)", min_value=1.0, value=20000.0, step=1000.0)
    rpm = st.number_input("Speed (rpm)", min_value=1.0, value=1800.0, step=100.0)
    torque_nm = st.number_input("Torque (N·m)", min_value=1.0, value=350.0, step=10.0)
    safety_factor = st.number_input("Safety factor", min_value=1.0, value=2.0, step=0.1)

    st.subheader("Default shaft shape")
    base_length_mm = st.number_input("Default overall length (mm)", min_value=10.0, value=220.0, step=5.0)
    base_diameter_mm = st.number_input("Default core diameter (mm)", min_value=1.0, value=30.0, step=0.5)
    shaft_style = st.selectbox(
        "Default style",
        [
            "simple straight shaft",
            "stepped shaft with two bearing seats",
            "motor-coupling shaft",
            "pulley shaft",
        ],
    )

with col2:
    st.subheader("Material")
    material_name = st.text_input("Material", value="1045 Steel")
    yield_strength_mpa = st.number_input("Yield strength (MPa)", min_value=1.0, value=530.0, step=10.0)
    ultimate_strength_mpa = st.number_input("Ultimate strength (MPa)", min_value=1.0, value=625.0, step=10.0)
    notes = st.text_area(
        "More Considerations:",
        value="Keep it easy to machine, with clean shoulders and realistic proportions.",
        height=150,
    )

if st.button("Calculate", type="primary"):
    inp = ShaftInput(
        life_hours=life_hours,
        rpm=rpm,
        torque_nm=torque_nm,
        safety_factor=safety_factor,
        base_length_mm=base_length_mm,
        base_diameter_mm=base_diameter_mm,
        shaft_style=shaft_style,
        material_name=material_name,
        yield_strength_mpa=yield_strength_mpa,
        ultimate_strength_mpa=ultimate_strength_mpa,
        notes=notes,
    )

    result = synthesize_shaft(inp)
    st.session_state["shaft_input"] = asdict(inp)
    st.session_state["shaft_result"] = asdict(result)

if "shaft_result" in st.session_state:
    st.divider()
    res = st.session_state["shaft_result"]
    inp_dict = st.session_state["shaft_input"]

    a, b, c = st.columns(3)
    a.metric("Required core diameter", f"{res['required_core_d_mm']} mm")
    b.metric("Recommended core diameter", f"{res['recommended_core_d_mm']} mm")
    c.metric("Recommended length", f"{res['recommended_total_length_mm']} mm")

    left, right = st.columns(2)

    with left:
        st.subheader("Calculated engineering output")
        st.json({k: v for k, v in res.items() if k != "prompt"})

    with right:
        st.subheader("Specifications of the Shaft")
        st.code(res["prompt"], language="text")

    st.subheader("Saved local files")
    temp_out_dir = Path(tempfile.gettempdir()) / "shaft_text_to_cad_test"
    temp_out_dir.mkdir(parents=True, exist_ok=True)

    result_path = temp_out_dir / "shaft_result.json"
    prompt_path = temp_out_dir / "shaft_prompt.txt"

    with result_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "inputs": st.session_state["shaft_input"],
                "result": st.session_state["shaft_result"],
            },
            f,
            indent=2,
        )

    prompt_path.write_text(res["prompt"], encoding="utf-8")

    st.write(f"Saved JSON: `{result_path}`")
    st.write(f"Saved prompt: `{prompt_path}`")

    inp_obj = ShaftInput(**inp_dict)
    out_obj = ShaftOutput(**res)
    drawing_files = create_shaft_drawing(inp_obj, out_obj, output_dir=str(temp_out_dir))

    st.subheader("Local drawing files")
    st.write(f"PDF drawing: `{drawing_files['pdf']}`")
    st.write(f"SVG drawing: `{drawing_files['svg']}`")
    st.write(f"PNG preview: `{drawing_files['png']}`")
    st.image(drawing_files["png"], caption="Generated shaft drawing preview", use_container_width=True)

    with open(drawing_files["pdf"], "rb") as f:
        st.download_button(
            "Download PDF Drawing",
            data=f,
            file_name="shaft_drawing.pdf",
            mime="application/pdf",
        )

    with open(drawing_files["svg"], "rb") as f:
        st.download_button(
            "Download SVG Drawing",
            data=f,
            file_name="shaft_drawing.svg",
            mime="image/svg+xml",
        )

    if send_to_api:
        with st.spinner("DESIGNING..."):
            api_response = call_zoo_text_to_cad(res["prompt"], output_dir=str(temp_out_dir))

        st.subheader("API response")
        st.json(api_response)

        if api_response.get("ok"):
            st.success("STEP file created successfully.")
            st.write(f"STEP file: `{api_response['step_file']}`")
            if api_response.get("gltf_file"):
                st.write(f"GLTF file: `{api_response['gltf_file']}`")

            with open(api_response["step_file"], "rb") as f:
                st.download_button(
                    "Download STEP File",
                    data=f,
                    file_name="shaft_generated.step",
                    mime="application/step",
                )

            if api_response.get("gltf_file"):
                with open(api_response["gltf_file"], "rb") as f:
                    st.download_button(
                        "Download GLTF File",
                        data=f,
                        file_name="shaft_generated.gltf",
                        mime="model/gltf+json",
                    )
        else:
            st.warning("API call did not complete successfully.")