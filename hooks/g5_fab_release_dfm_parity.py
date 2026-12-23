"""G5 Deterministic Fab-Release DFM, PCBA Parity & Mechanical Mating Hook (Zero Tunnel Vision).

Codifies battle-tested hardware tape-out lessons into 100% deterministic pure-Python gates
that catch defects invisible to conventional EDA DRC:
  1. BOM_POS_PARITY                : Exact 1:1 RefDes set match between BOM and Pick-and-Place CPL
                                     (prevents DNP parts like R8 leaking into SMT placement files)
  2. UNAUTHORIZED_VIA_IN_SMD_PAD   : Via center falling inside a masked SMD pad outside authorized BGA/EP VIPPO
  3. EP_PASTE_COVERAGE_OUT_OF_RANGE: Large thermal exposed-pad solder paste ratio outside [45%, 65%] window-pane
  4. STACKUP_GERBER_MISMATCH       : Gerber Job finished thickness drifting from declared stackup contract
  5. REGULATOR_COUT_EXCEEDS_LIMIT  : Summed nominal per-phase output capacitance violating datasheet COUT_MAX
  6. CONNECTOR_MATING_COLLISION    : Swept plug mating corridor colliding with THT pins, same-side parts, or screws
  7. ODB_EM_ROUNDTRIP_FAIL         : Production EDA (KiCad) ODB++ -> open-source EM passivity, hot-loop & isolation gate
  8. COMPONENT_POWER_OVERSTRESS    : Continuous/pulse power derating guard (e.g. dual parallel snubber resistors)
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

from schemas.hardware_ir import Via
from schemas.verification import VerificationStatus


class PadBox(BaseModel):
    """Axis-aligned 2D pad footprint box on a PCB layer."""

    refdes: str
    pad_number: str
    layer: Literal["F.Cu", "B.Cu", "THT"] = "F.Cu"
    x_min_mm: float
    y_min_mm: float
    x_max_mm: float
    y_max_mm: float
    is_masked_smd: bool = True
    is_tht: bool = False
    is_authorized_vippo: bool = False


class ThermalEPStencilCheck(BaseModel):
    """Thermal exposed-pad copper area vs total solder-paste aperture area."""

    refdes: str
    ep_copper_area_mm2: float = Field(gt=0.0)
    paste_aperture_area_mm2: float = Field(ge=0.0)


class RegulatorCoutSpec(BaseModel):
    """Single-phase regulator output-capacitance stability/inrush budget."""

    regulator_ref: str
    rail_label: str
    datasheet_max_uf: float = Field(gt=0.0)
    connected_caps_uf: dict[str, float] = Field(default_factory=dict)


class MountingHoleKeepout(BaseModel):
    """Mounting hole center + screw-head / standoff outer radius."""

    refdes: str
    x_mm: float
    y_mm: float
    screw_head_radius_mm: float = Field(default=2.5, gt=0.0)


class ConnectorMatingSpec(BaseModel):
    """Connector open mating face and outward plug-insertion direction."""

    refdes: str
    side: Literal["F.Cu", "B.Cu"]
    open_face_x_min_mm: float
    open_face_y_min_mm: float
    open_face_x_max_mm: float
    open_face_y_max_mm: float
    exit_direction: Literal["+X", "-X", "+Y", "-Y"]
    plug_sweep_mm: float = Field(default=6.0, gt=0.0)


class ODBEMRoundTripSpec(BaseModel):
    """G5.5 Production EDA (KiCad) ODB++ -> Open-Source EM Round-Trip Verification Contract."""

    eda_erc_errors: int = Field(ge=0)
    eda_drc_errors: int = Field(ge=0)
    unconnected_items: int = Field(ge=0)
    schematic_parity_errors: int = Field(ge=0)
    odb_exported: bool = True
    em_solver_name: str = "openEMS/Palace"
    max_singular_value: float
    max_reciprocity_error: float
    measured_hotloop_nh: float | None = None
    max_hotloop_nh: float | None = None
    measured_pri_sec_iso_db: float | None = None
    max_pri_sec_iso_db: float | None = None


class ComponentPowerDeratingCheck(BaseModel):
    """Pulse/continuous power derating guard (e.g. dual parallel 0805 snubber resistors)."""

    refdes: str
    dissipated_w: float = Field(ge=0.0)
    rated_w: float = Field(gt=0.0)
    max_derating_ratio: float = Field(default=0.75, gt=0.0, le=1.0)


class FabReleaseDFMFinding(BaseModel):
    code: Literal[
        "BOM_POS_PARITY",
        "UNAUTHORIZED_VIA_IN_SMD_PAD",
        "EP_PASTE_COVERAGE_OUT_OF_RANGE",
        "STACKUP_GERBER_MISMATCH",
        "REGULATOR_COUT_EXCEEDS_LIMIT",
        "CONNECTOR_MATING_COLLISION",
        "ODB_EM_ROUNDTRIP_FAIL",
        "COMPONENT_POWER_OVERSTRESS",
    ]
    severity: Literal["ERROR", "WARNING"] = "ERROR"
    board_id: str
    subject: str
    metric_value: float
    threshold: float
    message: str


class FabReleaseDFMReport(BaseModel):
    board_id: str
    passed: bool
    status: VerificationStatus = VerificationStatus.PASS
    checks_evaluated: int = 0
    findings: list[FabReleaseDFMFinding] = Field(default_factory=list)


def _all_finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def _box_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _connector_sweep_box(c: ConnectorMatingSpec) -> tuple[float, float, float, float]:
    eps = 0.05
    if c.exit_direction == "+X":
        return (c.open_face_x_max_mm + eps, c.open_face_y_min_mm, c.open_face_x_max_mm + c.plug_sweep_mm, c.open_face_y_max_mm)
    if c.exit_direction == "-X":
        return (c.open_face_x_min_mm - c.plug_sweep_mm, c.open_face_y_min_mm, c.open_face_x_min_mm - eps, c.open_face_y_max_mm)
    if c.exit_direction == "+Y":
        return (c.open_face_x_min_mm, c.open_face_y_max_mm + eps, c.open_face_x_max_mm, c.open_face_y_max_mm + c.plug_sweep_mm)
    return (c.open_face_x_min_mm, c.open_face_y_min_mm - c.plug_sweep_mm, c.open_face_x_max_mm, c.open_face_y_min_mm - eps)


def run_g5_fab_release_dfm_parity(
    board_id: str,
    *,
    bom_refs: set[str] | None = None,
    pos_refs: set[str] | None = None,
    pads: list[PadBox] | None = None,
    vias: list[Via] | None = None,
    ep_stencils: list[ThermalEPStencilCheck] | None = None,
    ep_paste_min_pct: float = 45.0,
    ep_paste_max_pct: float = 65.0,
    declared_thickness_mm: float | None = None,
    gerber_job_thickness_mm: float | None = None,
    thickness_tol_mm: float = 0.05,
    regulator_cout_specs: list[RegulatorCoutSpec] | None = None,
    connectors: list[ConnectorMatingSpec] | None = None,
    mounting_holes: list[MountingHoleKeepout] | None = None,
    odb_em_roundtrip: ODBEMRoundTripSpec | None = None,
    power_derating_checks: list[ComponentPowerDeratingCheck] | None = None,
) -> FabReleaseDFMReport:
    """Run all 8 deterministic fab-release PCBA, DFM, electrical-limit, mechanical & EM round-trip gates."""
    findings: list[FabReleaseDFMFinding] = []
    checks_evaluated = 0
    has_invalid = False

    # 1. BOM <-> POS (CPL) 1:1 RefDes Parity (catches DNP leaks or missing placements)
    if bom_refs is not None and pos_refs is not None:
        checks_evaluated += 1
        bom_only = sorted(bom_refs - pos_refs)
        pos_only = sorted(pos_refs - bom_refs)
        if bom_only or pos_only:
            findings.append(
                FabReleaseDFMFinding(
                    code="BOM_POS_PARITY",
                    board_id=board_id,
                    subject="BOM_vs_POS",
                    metric_value=float(len(bom_only) + len(pos_only)),
                    threshold=0.0,
                    message=(
                        f"[{board_id}] BOM/POS mismatch: bom_only={bom_only}, pos_only={pos_only}. "
                        "Mark DNP parts with exclude_from_bom + exclude_from_pos_files."
                    ),
                )
            )

    # 2. Unauthorized Via-in-SMD-Pad (VIPPO discipline)
    if pads and vias:
        checks_evaluated += 1
        valid_vias: list[Via] = []
        for v in vias:
            if _all_finite(v.x_mm, v.y_mm):
                valid_vias.append(v)
            else:
                has_invalid = True
        for pad in pads:
            if not _all_finite(pad.x_min_mm, pad.y_min_mm, pad.x_max_mm, pad.y_max_mm):
                has_invalid = True
                continue
            if not pad.is_masked_smd or pad.is_tht or pad.is_authorized_vippo:
                continue
            for v in valid_vias:
                if pad.x_min_mm <= v.x_mm <= pad.x_max_mm and pad.y_min_mm <= v.y_mm <= pad.y_max_mm:
                    findings.append(
                        FabReleaseDFMFinding(
                            code="UNAUTHORIZED_VIA_IN_SMD_PAD",
                            board_id=board_id,
                            subject=f"{pad.refdes}.{pad.pad_number}",
                            metric_value=1.0,
                            threshold=0.0,
                            message=(
                                f"[{board_id}] Unauthorized via ({v.x_mm:.2f}, {v.y_mm:.2f}) [{v.net_name}] inside "
                                f"non-BGA/non-EP SMD pad {pad.refdes}.{pad.pad_number}."
                            ),
                        )
                    )
                    break

    # 3. Thermal Exposed-Pad Stencil Window-Pane Ratio (45% - 65%)
    if ep_stencils:
        checks_evaluated += 1
        if not _all_finite(ep_paste_min_pct, ep_paste_max_pct):
            has_invalid = True
        else:
            for ep in ep_stencils:
                if not _all_finite(ep.ep_copper_area_mm2, ep.paste_aperture_area_mm2):
                    has_invalid = True
                    continue
                ratio_pct = 100.0 * ep.paste_aperture_area_mm2 / ep.ep_copper_area_mm2
                if not math.isfinite(ratio_pct):
                    has_invalid = True
                    continue
                if not (ep_paste_min_pct <= ratio_pct <= ep_paste_max_pct):
                    findings.append(
                        FabReleaseDFMFinding(
                            code="EP_PASTE_COVERAGE_OUT_OF_RANGE",
                            board_id=board_id,
                            subject=ep.refdes,
                            metric_value=round(ratio_pct, 2),
                            threshold=ep_paste_max_pct if ratio_pct > ep_paste_max_pct else ep_paste_min_pct,
                            message=(
                                f"[{board_id}] {ep.refdes} EP solder paste coverage is {ratio_pct:.1f}% "
                                f"(allowed window-pane range: {ep_paste_min_pct:.0f}%..{ep_paste_max_pct:.0f}%)."
                            ),
                        )
                    )

    # 4. Gerber Job vs Declared Stackup Thickness Reconciliation
    if declared_thickness_mm is not None and gerber_job_thickness_mm is not None:
        checks_evaluated += 1
        if not _all_finite(declared_thickness_mm, gerber_job_thickness_mm, thickness_tol_mm):
            has_invalid = True
        else:
            delta = abs(gerber_job_thickness_mm - declared_thickness_mm)
            if delta > thickness_tol_mm:
                findings.append(
                    FabReleaseDFMFinding(
                        code="STACKUP_GERBER_MISMATCH",
                        board_id=board_id,
                        subject="BoardThickness",
                        metric_value=round(gerber_job_thickness_mm, 3),
                        threshold=round(declared_thickness_mm, 3),
                        message=(
                            f"[{board_id}] Gerber Job thickness {gerber_job_thickness_mm:.3f} mm conflicts with "
                            f"declared fab spec {declared_thickness_mm:.3f} mm (|delta|={delta:.3f} > {thickness_tol_mm:.3f} mm)."
                        ),
                    )
                )

    # 5. Regulator Per-Phase Nominal Output Capacitance Budget
    if regulator_cout_specs:
        checks_evaluated += 1
    for reg in regulator_cout_specs or []:
        if not (math.isfinite(reg.datasheet_max_uf) and all(math.isfinite(v) for v in reg.connected_caps_uf.values())):
            has_invalid = True
            continue
        total_uf = round(sum(reg.connected_caps_uf.values()), 3)
        if not math.isfinite(total_uf):
            has_invalid = True
            continue
        if total_uf > reg.datasheet_max_uf:
            findings.append(
                FabReleaseDFMFinding(
                    code="REGULATOR_COUT_EXCEEDS_LIMIT",
                    board_id=board_id,
                    subject=f"{reg.regulator_ref}:{reg.rail_label}",
                    metric_value=total_uf,
                    threshold=reg.datasheet_max_uf,
                    message=(
                        f"[{board_id}] {reg.regulator_ref} ({reg.rail_label}) total nominal COUT={total_uf:.1f} uF "
                        f"exceeds primary-source datasheet limit {reg.datasheet_max_uf:.1f} uF ({reg.connected_caps_uf})."
                    ),
                )
            )

    # 6. Connector Swept Plug-Mating Corridor Collision Check
    if connectors:
        checks_evaluated += 1
        valid_mounting_holes: list[MountingHoleKeepout] = []
        for mh in mounting_holes or []:
            if _all_finite(mh.x_mm, mh.y_mm, mh.screw_head_radius_mm):
                valid_mounting_holes.append(mh)
            else:
                has_invalid = True
        valid_pads_for_conn: list[PadBox] = []
        for pad in pads or []:
            if _all_finite(pad.x_min_mm, pad.y_min_mm, pad.x_max_mm, pad.y_max_mm):
                valid_pads_for_conn.append(pad)
            else:
                has_invalid = True
        for conn in connectors:
            if not _all_finite(
                conn.open_face_x_min_mm,
                conn.open_face_y_min_mm,
                conn.open_face_x_max_mm,
                conn.open_face_y_max_mm,
                conn.plug_sweep_mm,
            ):
                has_invalid = True
                continue
            sweep = _connector_sweep_box(conn)
            for mh in valid_mounting_holes:
                r = mh.screw_head_radius_mm
                if _box_intersects(sweep, (mh.x_mm - r, mh.y_mm - r, mh.x_mm + r, mh.y_mm + r)):
                    findings.append(
                        FabReleaseDFMFinding(
                            code="CONNECTOR_MATING_COLLISION",
                            board_id=board_id,
                            subject=f"{conn.refdes}->{mh.refdes}",
                            metric_value=conn.plug_sweep_mm,
                            threshold=0.0,
                            message=(
                                f"[{board_id}] Connector {conn.refdes} ({conn.side}, exit {conn.exit_direction}) "
                                f"mating corridor collides with mounting-hole screw head {mh.refdes}."
                            ),
                        )
                    )
            hit_refs: set[str] = set()
            for pad in valid_pads_for_conn:
                if pad.refdes == conn.refdes or pad.refdes in hit_refs:
                    continue
                if not (pad.is_tht or pad.layer == conn.side):
                    continue
                if _box_intersects(sweep, (pad.x_min_mm, pad.y_min_mm, pad.x_max_mm, pad.y_max_mm)):
                    hit_refs.add(pad.refdes)
                    findings.append(
                        FabReleaseDFMFinding(
                            code="CONNECTOR_MATING_COLLISION",
                            board_id=board_id,
                            subject=f"{conn.refdes}->{pad.refdes}",
                            metric_value=conn.plug_sweep_mm,
                            threshold=0.0,
                            message=(
                                f"[{board_id}] Connector {conn.refdes} ({conn.side}, exit {conn.exit_direction}) "
                                f"mating corridor collides with {'THT pin' if pad.is_tht else 'same-side pad'} of {pad.refdes}."
                            ),
                        )
                    )

    # 7. G5.5 Production EDA (KiCad) ODB++ -> Open-Source EM Round-Trip Closure
    if odb_em_roundtrip is not None:
        checks_evaluated += 1
        rt = odb_em_roundtrip
        optional_metrics = [
            v
            for v in (
                rt.measured_hotloop_nh,
                rt.max_hotloop_nh,
                rt.measured_pri_sec_iso_db,
                rt.max_pri_sec_iso_db,
            )
            if v is not None
        ]
        if not (
            math.isfinite(rt.max_singular_value)
            and math.isfinite(rt.max_reciprocity_error)
            and all(math.isfinite(v) for v in optional_metrics)
        ):
            has_invalid = True
        else:
            eda_errs = rt.eda_erc_errors + rt.eda_drc_errors + rt.unconnected_items + rt.schematic_parity_errors
            if eda_errs > 0 or not rt.odb_exported:
                findings.append(
                    FabReleaseDFMFinding(
                        code="ODB_EM_ROUNDTRIP_FAIL",
                        board_id=board_id,
                        subject="KiCad_ERC_DRC_Parity",
                        metric_value=float(eda_errs),
                        threshold=0.0,
                        message=(
                            f"[{board_id}] Production EDA gate failed before ODB++ EM sign-off "
                            f"(ERC={rt.eda_erc_errors}, DRC={rt.eda_drc_errors}, Unconn={rt.unconnected_items}, "
                            f"Parity={rt.schematic_parity_errors}, odb_exported={rt.odb_exported})."
                        ),
                    )
                )
            if rt.max_singular_value > 1.001 or rt.max_reciprocity_error > 1e-6:
                findings.append(
                    FabReleaseDFMFinding(
                        code="ODB_EM_ROUNDTRIP_FAIL",
                        board_id=board_id,
                        subject=f"{rt.em_solver_name}_Passivity",
                        metric_value=round(rt.max_singular_value, 6),
                        threshold=1.001,
                        message=(
                            f"[{board_id}] ODB++ EM re-extraction ({rt.em_solver_name}) failed passivity/reciprocity "
                            f"(sigma_max={rt.max_singular_value:.6f}, rec_err={rt.max_reciprocity_error:.2e})."
                        ),
                    )
                )
            if rt.measured_hotloop_nh is not None and rt.max_hotloop_nh is not None:
                if rt.measured_hotloop_nh > rt.max_hotloop_nh:
                    findings.append(
                        FabReleaseDFMFinding(
                            code="ODB_EM_ROUNDTRIP_FAIL",
                            board_id=board_id,
                            subject="ODB_HotLoop_L",
                            metric_value=round(rt.measured_hotloop_nh, 3),
                            threshold=rt.max_hotloop_nh,
                            message=(
                                f"[{board_id}] Production ODB++ hot-loop inductance {rt.measured_hotloop_nh:.3f} nH "
                                f"> limit {rt.max_hotloop_nh:.3f} nH."
                            ),
                        )
                    )
            if rt.measured_pri_sec_iso_db is not None and rt.max_pri_sec_iso_db is not None:
                if rt.measured_pri_sec_iso_db > rt.max_pri_sec_iso_db:
                    findings.append(
                        FabReleaseDFMFinding(
                            code="ODB_EM_ROUNDTRIP_FAIL",
                            board_id=board_id,
                            subject="ODB_PriSec_Isolation",
                            metric_value=round(rt.measured_pri_sec_iso_db, 2),
                            threshold=rt.max_pri_sec_iso_db,
                            message=(
                                f"[{board_id}] Production ODB++ primary-to-secondary isolation "
                                f"{rt.measured_pri_sec_iso_db:.2f} dB exceeds ceiling {rt.max_pri_sec_iso_db:.2f} dB."
                            ),
                        )
                    )

    # 8. Component Continuous / Pulse Power Derating Check (e.g., SMPS RC Snubber Resistors)
    if power_derating_checks:
        checks_evaluated += 1
    for pc in power_derating_checks or []:
        if not _all_finite(pc.dissipated_w, pc.rated_w, pc.max_derating_ratio):
            has_invalid = True
            continue
        limit_w = pc.rated_w * pc.max_derating_ratio
        if pc.dissipated_w > limit_w:
            findings.append(
                FabReleaseDFMFinding(
                    code="COMPONENT_POWER_OVERSTRESS",
                    board_id=board_id,
                    subject=pc.refdes,
                    metric_value=round(pc.dissipated_w, 3),
                    threshold=round(limit_w, 3),
                    message=(
                        f"[{board_id}] {pc.refdes} dissipates {pc.dissipated_w:.3f} W > derated ceiling "
                        f"{limit_w:.3f} W ({pc.max_derating_ratio * 100:.0f}% of {pc.rated_w:.2f} W rating); "
                        "split into dual parallel pulse-rated resistors."
                    ),
                )
            )

    if has_invalid:
        status = VerificationStatus.INVALID
    elif checks_evaluated == 0:
        status = VerificationStatus.INCOMPLETE
    elif any(f.severity == "ERROR" for f in findings):
        status = VerificationStatus.FAIL
    else:
        status = VerificationStatus.PASS

    return FabReleaseDFMReport(
        board_id=board_id,
        passed=(status == VerificationStatus.PASS),
        status=status,
        checks_evaluated=checks_evaluated,
        findings=findings,
    )
