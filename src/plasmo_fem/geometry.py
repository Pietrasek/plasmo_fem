"""
Parametryczny generator geometrii i siatek 3D (OpenCASCADE / Netgen) dla pakietu `plasmo_fem`.

Wszystkie współrzędne wewnętrzne siatki wyrażone są w **nanometrach [nm]** w celu
zachowania optymalnego uwarunkowania geometrycznego jądra OpenCASCADE (tolerancje
~1e-7 w nm odpowiadają 1e-16 m). Przeliczanie na SI odbywa się przez `k0_nm = 2*pi/lambda_nm`.

Obsługiwane geometrie:
  1. `build_single_sphere_mesh`    — pojedyncza nanosfera ze sferyczną warstwą PML (walidacja Mie).
  2. `build_chain_mesh`            — łańcuch N nanosfer wzdłuż osi z z kartezjańską warstwą PML,
                                     strefą zagęszczenia w szczelinach i opcjonalną symetrią 1/4.
  3. `build_substrate_chain_mesh`  — łańcuch N nanosfer w otoczeniu SiO2 nad absorbującym podłożem
                                     krzemowym (Si) z warstwą dystansową h_spacer (Moduł K6).

Konwencja symetrii (1/4 geometrii — redukcja DOF ~4x):
  - `quarter_xy` (x >= 0, y >= 0):
      * Fala płaska T (k || +z, E || x):  x=0 PEC, y=0 PMC
      * Dipol podłużny L (p || z):        x=0 PMC, y=0 PMC
      * Dipol poprzeczny T (p || x):      x=0 PEC, y=0 PMC
  - `quarter_yz` (y >= 0, z >= 0, łańcuch wycentrowany w z=0):
      * Fala płaska L (k || +x, E || z):  y=0 PMC, z=0 PEC
  - `half_x` (x >= 0, geometria z podłożem na y <= y_sub):
      * Dipol podłużny L (p || z):        x=0 PMC
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import netgen.occ as occ
import ngsolve as ngs
import numpy as np

SymmetryMode = Literal["full", "quarter_xy", "quarter_yz", "half_x"]
AnchorMode = Literal["origin", "centered"]


@dataclass
class MeshBundle:
    """Kontener na siatkę 3D NGSolve oraz pełne metadane geometryczne i symetrii."""

    mesh: ngs.Mesh
    radius_nm: float
    n_spheres: int
    d_over_a: float
    sphere_centers_nm: np.ndarray
    sphere_materials: list[str]
    active_sphere_indices: list[int]
    sphere_symmetry_factors: dict[int, float]
    symmetry_mode: SymmetryMode
    symmetry_factor: float
    pml_type: Literal["radial", "cartesian"]
    pml_materials: list[str]
    pml_params: dict[str, object]
    monitor_boundary: Optional[str] = "monitor"
    outer_boundary: str = "outer"
    has_substrate: bool = False
    substrate_y_nm: Optional[float] = None
    spacer_thickness_nm: Optional[float] = None
    extra_meta: dict[str, object] = field(default_factory=dict)

    def apply_pml(self, alpha: complex = 1.5j) -> None:
        """
        Nakłada warstwę pochłaniającą PML na siatkę NGSolve w konwencji exp(-i*omega*t).

        Dla fali wychodzącej exp(+i*k*r) zespolone rozciągnięcie r_tilde = r + alpha*(r - R)
        wymaga Im(alpha) > 0, aby rozwiązanie wykładniczo zanikało w PML.
        """
        if complex(alpha).imag <= 0.0:
            raise ValueError(
                f"W konwencji exp(-i*omega*t) warstwa PML wymaga Im(alpha) > 0, "
                f"otrzymano alpha={alpha}."
            )
        if self.pml_type == "radial":
            origin = tuple(self.pml_params["origin"])
            rad = float(self.pml_params["rad"])
            pml_obj = ngs.pml.Radial(origin=origin, rad=rad, alpha=alpha)
        elif self.pml_type == "cartesian":
            mins = tuple(self.pml_params["mins"])
            maxs = tuple(self.pml_params["maxs"])
            pml_obj = ngs.pml.Cartesian(mins=mins, maxs=maxs, alpha=alpha)
        else:
            raise ValueError(f"Nieznany typ PML: {self.pml_type}")

        for mat_name in self.pml_materials:
            self.mesh.SetPML(pml_obj, mat_name)
        self.pml_params["alpha"] = complex(alpha)


def _symmetry_box(
    symmetry: SymmetryMode,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
    pad: float = 5.0,
) -> tuple[Optional[occ.Solid], float]:
    """Tworzy bryłę przycinającą dla zadanej symetrii z nazwanymi płaszczyznami symetrii."""
    if symmetry == "full":
        return None, 1.0
    if symmetry == "quarter_xy":
        box = occ.Box(occ.Pnt(0.0, 0.0, zmin - pad), occ.Pnt(xmax + pad, ymax + pad, zmax + pad))
        box.faces.Min(occ.X).name = "sym_x"
        box.faces.Min(occ.Y).name = "sym_y"
        return box, 4.0
    if symmetry == "quarter_yz":
        box = occ.Box(occ.Pnt(xmin - pad, 0.0, 0.0), occ.Pnt(xmax + pad, ymax + pad, zmax + pad))
        box.faces.Min(occ.Y).name = "sym_y"
        box.faces.Min(occ.Z).name = "sym_z"
        return box, 4.0
    if symmetry == "half_x":
        box = occ.Box(occ.Pnt(0.0, ymin - pad, zmin - pad), occ.Pnt(xmax + pad, ymax + pad, zmax + pad))
        box.faces.Min(occ.X).name = "sym_x"
        return box, 2.0
    raise ValueError(f"Nieznany tryb symetrii: '{symmetry}'.")


def build_single_sphere_mesh(
    radius_nm: float = 15.0,
    symmetry: SymmetryMode = "quarter_xy",
    h_metal_nm: Optional[float] = None,
    h_near_nm: Optional[float] = None,
    h_air_nm: Optional[float] = None,
    h_pml_nm: Optional[float] = None,
    r_near_nm: Optional[float] = None,
    r_mon_nm: float = 65.0,
    r_pml_in_nm: float = 110.0,
    r_pml_out_nm: float = 210.0,
    pml_alpha: complex = 1.2j,
    curve_order: int = 3,
    grading: float = 0.4,
) -> MeshBundle:
    """
    Buduje siatkę 3D pojedynczej nanosfery metalicznej ze sferyczną warstwą PML
    (złoty standard walidacji Mie i testów symetrii 1/4 vs pełne 3D).
    """
    a = float(radius_nm)
    h_metal = a / 5.0 if h_metal_nm is None else float(h_metal_nm)
    h_near = min(h_metal * 1.6, a / 2.5) if h_near_nm is None else float(h_near_nm)
    h_air = 22.0 if h_air_nm is None else float(h_air_nm)
    h_pml = 24.0 if h_pml_nm is None else float(h_pml_nm)
    r_near = max(2.0 * a, a + 12.0) if r_near_nm is None else float(r_near_nm)

    if not (a < r_near < r_mon_nm < r_pml_in_nm < r_pml_out_nm):
        raise ValueError(
            f"Wymagana hierarchia promieni a < r_near < r_mon < r_pml_in < r_pml_out, "
            f"otrzymano ({a}, {r_near}, {r_mon_nm}, {r_pml_in_nm}, {r_pml_out_nm})."
        )

    sph_m = occ.Sphere(occ.Pnt(0.0, 0.0, 0.0), a)
    sph_m.faces.name = "metal_bnd"
    sph_near = occ.Sphere(occ.Pnt(0.0, 0.0, 0.0), r_near)
    sph_mon = occ.Sphere(occ.Pnt(0.0, 0.0, 0.0), r_mon_nm)
    sph_mon.faces.name = "monitor"
    sph_pml_in = occ.Sphere(occ.Pnt(0.0, 0.0, 0.0), r_pml_in_nm)
    sph_pml_in.faces.name = "pml_inner"
    sph_pml_out = occ.Sphere(occ.Pnt(0.0, 0.0, 0.0), r_pml_out_nm)
    sph_pml_out.faces.name = "outer"

    cut_box, sym_factor = _symmetry_box(
        symmetry,
        -r_pml_out_nm, r_pml_out_nm,
        -r_pml_out_nm, r_pml_out_nm,
        -r_pml_out_nm, r_pml_out_nm,
    )

    if cut_box is not None:
        s_metal = sph_m * cut_box
        s_near = (sph_near - sph_m) * cut_box
        s_in = (sph_mon - sph_near) * cut_box
        s_mid = (sph_pml_in - sph_mon) * cut_box
        s_pml = (sph_pml_out - sph_pml_in) * cut_box
    else:
        s_metal = sph_m
        s_near = sph_near - sph_m
        s_in = sph_mon - sph_near
        s_mid = sph_pml_in - sph_mon
        s_pml = sph_pml_out - sph_pml_in

    s_metal.mat("metal_0")
    s_metal.maxh = h_metal
    s_near.mat("air_near")
    s_near.maxh = h_near
    s_in.mat("air_in")
    s_in.maxh = h_air
    s_mid.mat("air_out")
    s_mid.maxh = h_air
    s_pml.mat("pml")
    s_pml.maxh = h_pml

    shape = occ.Glue([s_metal, s_near, s_in, s_mid, s_pml])
    geo = occ.OCCGeometry(shape)
    ngmesh = geo.GenerateMesh(maxh=max(h_air, h_pml), grading=grading)
    mesh = ngs.Mesh(ngmesh)
    if curve_order > 1:
        mesh.Curve(curve_order)

    bundle = MeshBundle(
        mesh=mesh,
        radius_nm=a,
        n_spheres=1,
        d_over_a=0.0,
        sphere_centers_nm=np.array([[0.0, 0.0, 0.0]], dtype=float),
        sphere_materials=["metal_0"],
        active_sphere_indices=[0],
        sphere_symmetry_factors={0: sym_factor},
        symmetry_mode=symmetry,
        symmetry_factor=sym_factor,
        pml_type="radial",
        pml_materials=["pml"],
        pml_params={
            "origin": (0.0, 0.0, 0.0),
            "rad": float(r_pml_in_nm),
            "r_mon": float(r_mon_nm),
            "r_pml_out": float(r_pml_out_nm),
        },
        monitor_boundary="monitor",
        outer_boundary="outer",
    )
    bundle.apply_pml(alpha=pml_alpha)
    return bundle


def build_chain_mesh(
    n_spheres: int = 7,
    radius_nm: float = 15.0,
    d_over_a: float = 3.0,
    symmetry: SymmetryMode = "quarter_xy",
    anchor_mode: AnchorMode = "origin",
    h_metal_nm: Optional[float] = None,
    h_near_nm: Optional[float] = None,
    h_gap_nm: Optional[float] = None,
    h_air_nm: float = 28.0,
    h_pml_nm: float = 34.0,
    r_near_xy_nm: Optional[float] = None,
    pad_xy_nm: float = 95.0,
    pad_z_nm: float = 95.0,
    extra_z_neg_nm: float = 30.0,
    extra_z_pos_nm: float = 20.0,
    pml_thickness_nm: float = 85.0,
    pml_alpha: complex = 1.2j,
    include_monitor: bool = False,
    curve_order: int = 3,
    grading: float = 0.45,
) -> MeshBundle:
    """
    Buduje zoptymalizowaną pamięciowo siatkę 3D łańcucha N nanosfer wzdłuż osi z
    z kartezjańską warstwą PML i strefą zagęszczenia wokół łańcucha oraz szczelin.

    Parametry
    ---------
    n_spheres : int
        Liczba nanosfer w łańcuchu (np. N=7 lub N=10 dla K2/K3).
    radius_nm : float
        Promień pojedynczej nanosfery a [nm].
    d_over_a : float
        Stosunek odstępu środków do promienia (np. 3.0 lub 2.2).
    symmetry : {'quarter_xy', 'quarter_yz', 'half_x', 'full'}
        Tryb redukcji domeny symetrią PEC/PMC.
    anchor_mode : {'origin', 'centered'}
        'origin'   -> środki w z_l = l*d (idealne dla dipola w z = -(a+h)),
        'centered' -> środki symetrycznie względem z=0 (wymagane dla 'quarter_yz').
    """
    if n_spheres < 1:
        raise ValueError("Liczba nanosfer n_spheres musi być >= 1.")
    if n_spheres > 1 and d_over_a <= 2.02:
        raise ValueError(f"Sfery nachodzą na siebie lub stykają się: d/a = {d_over_a} <= 2.02.")
    if symmetry == "quarter_yz" and anchor_mode != "centered":
        raise ValueError("Symetria 'quarter_yz' (z >= 0) wymaga anchor_mode='centered'.")

    a = float(radius_nm)
    d = float(d_over_a) * a
    gap = max(d - 2.0 * a, 0.2 * a) if n_spheres > 1 else a

    if anchor_mode == "centered":
        z_centers = (np.arange(n_spheres, dtype=float) - 0.5 * (n_spheres - 1)) * d
    else:
        z_centers = np.arange(n_spheres, dtype=float) * d

    centers_3d = np.column_stack([np.zeros(n_spheres), np.zeros(n_spheres), z_centers])

    # Adaptacyjne rozmiary elementów (kontrola siatki w szczelinach dla d/a=2.2 i 3.0)
    h_metal = min(a / 3.5, max(gap / 2.2, a / 5.5)) if h_metal_nm is None else float(h_metal_nm)
    h_near = min(a / 2.2, max(gap / 1.8, a / 4.0)) if h_near_nm is None else float(h_near_nm)
    h_air = float(h_air_nm)
    h_pml = float(h_pml_nm)

    # Granice strefy zagęszczonej (near-field box), fizycznego obszaru powietrza i PML
    r_near_xy = max(1.55 * a, a + 8.0) if r_near_xy_nm is None else float(r_near_xy_nm)
    z_near_min = float(z_centers[0] - a - extra_z_neg_nm)
    z_near_max = float(z_centers[-1] + a + extra_z_pos_nm)

    x_air = float(pad_xy_nm)
    y_air = float(pad_xy_nm)
    z_air_min = z_near_min - float(pad_z_nm)
    z_air_max = z_near_max + float(pad_z_nm)

    t_pml = float(pml_thickness_nm)
    x_out = x_air + t_pml
    y_out = y_air + t_pml
    z_out_min = z_air_min - t_pml
    z_out_max = z_air_max + t_pml

    # Domena po przycięciu symetrią
    x_lo = 0.0 if symmetry in ("quarter_xy", "half_x") else -x_air
    y_lo = 0.0 if symmetry in ("quarter_xy", "quarter_yz") else -y_air
    z_lo = 0.0 if symmetry == "quarter_yz" else z_air_min

    x_out_lo = 0.0 if symmetry in ("quarter_xy", "half_x") else -x_out
    y_out_lo = 0.0 if symmetry in ("quarter_xy", "quarter_yz") else -y_out
    z_out_lo = 0.0 if symmetry == "quarter_yz" else z_out_min

    sym_factor = 4.0 if symmetry in ("quarter_xy", "quarter_yz") else (2.0 if symmetry == "half_x" else 1.0)

    # Budowa brył bazowych dla pudełek near / air / pml
    near_box = occ.Box(
        occ.Pnt(max(-r_near_xy, x_lo), max(-r_near_xy, y_lo), max(z_near_min, z_lo)),
        occ.Pnt(r_near_xy, r_near_xy, z_near_max),
    )
    air_box = occ.Box(occ.Pnt(x_lo, y_lo, z_lo), occ.Pnt(x_air, y_air, z_air_max))
    out_box = occ.Box(occ.Pnt(x_out_lo, y_out_lo, z_out_lo), occ.Pnt(x_out, y_out, z_out_max))

    # Nazwy brzegów zewnętrznych i płaszczyzn symetrii na out_box (przed operacjami boolowskimi)
    out_box.faces.Max(occ.X).name = "outer"
    out_box.faces.Max(occ.Y).name = "outer"
    out_box.faces.Max(occ.Z).name = "outer"
    if symmetry in ("quarter_xy", "half_x"):
        out_box.faces.Min(occ.X).name = "sym_x"
        air_box.faces.Min(occ.X).name = "sym_x"
        near_box.faces.Min(occ.X).name = "sym_x"
    else:
        out_box.faces.Min(occ.X).name = "outer"

    if symmetry in ("quarter_xy", "quarter_yz"):
        out_box.faces.Min(occ.Y).name = "sym_y"
        air_box.faces.Min(occ.Y).name = "sym_y"
        near_box.faces.Min(occ.Y).name = "sym_y"
    else:
        out_box.faces.Min(occ.Y).name = "outer"

    if symmetry == "quarter_yz":
        out_box.faces.Min(occ.Z).name = "sym_z"
        air_box.faces.Min(occ.Z).name = "sym_z"
        near_box.faces.Min(occ.Z).name = "sym_z"
    else:
        out_box.faces.Min(occ.Z).name = "outer"

    # Budowa sfer metalicznych (tylko te, które wpadają do zredukowanej domeny)
    sphere_solids: list[occ.Solid] = []
    sphere_materials: list[str] = []
    active_indices: list[int] = []
    sphere_sym_factors: dict[int, float] = {}

    for idx, zc in enumerate(z_centers):
        if symmetry == "quarter_yz" and (zc + a) <= 1e-6:
            continue
        sph = occ.Sphere(occ.Pnt(0.0, 0.0, float(zc)), a)
        sph.faces.name = f"metal_bnd_{idx}"
        s_cut = sph * near_box
        mat_name = f"metal_{idx}"
        s_cut.mat(mat_name)
        s_cut.maxh = h_metal
        sphere_solids.append(s_cut)
        sphere_materials.append(mat_name)
        active_indices.append(idx)
        # W symetrii quarter_yz sfera przecięta przez z=0 ma mnożnik 4,
        # natomiast sfera leżąca w pełni w z>0 ma parę lustrzaną w z<0 (mnożnik 2 na pojedynczą sferę, 4 łącznie dla pary).
        if symmetry == "quarter_yz":
            sphere_sym_factors[idx] = 4.0 if abs(zc) < 1e-6 else 2.0
        else:
            sphere_sym_factors[idx] = sym_factor

    # Odejmowanie sfer od near_box (z opcjonalną lokalną strefą zagęszczenia szczelin `air_gap`)
    spheres_union = sphere_solids[0]
    for s in sphere_solids[1:]:
        spheres_union = spheres_union + s

    solids_to_glue: list[occ.Solid] = list(sphere_solids)
    if h_gap_nm is not None and n_spheres > 1:
        r_gap = min(0.44 * a, r_near_xy - 1.5)
        z_cyl_0 = float(z_centers[0])
        h_cyl = float(z_centers[-1] - z_centers[0])
        gap_cyl = occ.Cylinder(occ.Pnt(0.0, 0.0, z_cyl_0), occ.Z, r=r_gap, h=h_cyl) * near_box
        gap_air = gap_cyl - spheres_union
        gap_air.mat("air_gap")
        gap_air.maxh = float(h_gap_nm)
        near_air = (near_box - gap_cyl) - spheres_union
        near_air.mat("air_near")
        near_air.maxh = h_near
        solids_to_glue.extend([gap_air, near_air])
    else:
        near_air = near_box - spheres_union
        near_air.mat("air_near")
        near_air.maxh = h_near
        solids_to_glue.append(near_air)

    # Opcjonalny monitor Poyntinga jako pudełko pośrednie wewnątrz air_box
    monitor_name: Optional[str] = None
    if include_monitor:
        m_xy = 0.55 * (r_near_xy + x_air)
        m_z_lo = 0.55 * (z_near_min + z_air_min) if symmetry != "quarter_yz" else 0.0
        m_z_hi = 0.55 * (z_near_max + z_air_max)
        mon_box = occ.Box(
            occ.Pnt(x_lo if x_lo == 0.0 else -m_xy, y_lo if y_lo == 0.0 else -m_xy, m_z_lo),
            occ.Pnt(m_xy, m_xy, m_z_hi),
        )
        for face in mon_box.faces:
            c = face.center
            if (symmetry in ("quarter_xy", "half_x") and abs(c.x) < 1e-5) or (
                symmetry in ("quarter_xy", "quarter_yz") and abs(c.y) < 1e-5
            ) or (symmetry == "quarter_yz" and abs(c.z) < 1e-5):
                continue
            face.name = "monitor"
        air_in = mon_box - near_box
        air_in.mat("air_in")
        air_in.maxh = h_air
        air_out = air_box - mon_box
        air_out.mat("air_out")
        air_out.maxh = h_air
        solids_to_glue.extend([air_in, air_out])
        monitor_name = "monitor"
    else:
        outer_air = air_box - near_box
        outer_air.mat("air")
        outer_air.maxh = h_air
        solids_to_glue.append(outer_air)

    pml_region = out_box - air_box
    pml_region.mat("pml")
    pml_region.maxh = h_pml
    solids_to_glue.append(pml_region)

    shape = occ.Glue(solids_to_glue)
    # Bezpieczne ponowne nazwanie płaszczyzn symetrii i brzegu zewnętrznego po Glue
    tol = 1e-3
    for face in shape.faces:
        bb = face.bounding_box
        pmin, pmax = bb[0], bb[1]
        if symmetry in ("quarter_xy", "half_x") and abs(pmin.x) < tol and abs(pmax.x) < tol:
            face.name = "sym_x"
        elif symmetry in ("quarter_xy", "quarter_yz") and abs(pmin.y) < tol and abs(pmax.y) < tol:
            face.name = "sym_y"
        elif symmetry == "quarter_yz" and abs(pmin.z) < tol and abs(pmax.z) < tol:
            face.name = "sym_z"
        elif (
            abs(pmin.x - x_out) < tol and abs(pmax.x - x_out) < tol
            or (x_out_lo < 0 and abs(pmin.x - x_out_lo) < tol and abs(pmax.x - x_out_lo) < tol)
            or abs(pmin.y - y_out) < tol and abs(pmax.y - y_out) < tol
            or (y_out_lo < 0 and abs(pmin.y - y_out_lo) < tol and abs(pmax.y - y_out_lo) < tol)
            or abs(pmin.z - z_out_max) < tol and abs(pmax.z - z_out_max) < tol
            or (z_out_lo < z_air_min and abs(pmin.z - z_out_lo) < tol and abs(pmax.z - z_out_lo) < tol)
        ):
            face.name = "outer"

    geo = occ.OCCGeometry(shape)
    ngmesh = geo.GenerateMesh(maxh=max(h_air, h_pml), grading=grading)
    mesh = ngs.Mesh(ngmesh)
    if curve_order > 1:
        mesh.Curve(curve_order)

    # Uwaga: w symetrii quarter/half ujemne granice mins = (-x_air, -y_air, -...) sprawiają,
    # że PML NIE rozciąga płaszczyzn symetrii x=0, y=0, z=0!
    pml_mins = (-x_air, -y_air, z_air_min if symmetry != "quarter_yz" else -z_air_max)
    pml_maxs = (x_air, y_air, z_air_max)

    bundle = MeshBundle(
        mesh=mesh,
        radius_nm=a,
        n_spheres=n_spheres,
        d_over_a=float(d_over_a),
        sphere_centers_nm=centers_3d,
        sphere_materials=sphere_materials,
        active_sphere_indices=active_indices,
        sphere_symmetry_factors=sphere_sym_factors,
        symmetry_mode=symmetry,
        symmetry_factor=sym_factor,
        pml_type="cartesian",
        pml_materials=["pml"],
        pml_params={
            "mins": pml_mins,
            "maxs": pml_maxs,
            "thickness": t_pml,
            "near_bounds": (r_near_xy, z_near_min, z_near_max),
        },
        monitor_boundary=monitor_name,
        outer_boundary="outer",
    )
    bundle.apply_pml(alpha=pml_alpha)
    return bundle


def build_substrate_chain_mesh(
    n_spheres: int = 5,
    radius_nm: float = 15.0,
    d_over_a: float = 3.0,
    h_spacer_nm: float = 10.0,
    symmetry: Literal["half_x", "full"] = "half_x",
    h_metal_nm: Optional[float] = None,
    h_near_nm: Optional[float] = None,
    h_host_nm: float = 26.0,
    h_sub_near_nm: Optional[float] = None,
    h_sub_nm: float = 16.0,
    h_pml_nm: float = 34.0,
    h_pml_sub_nm: Optional[float] = None,
    pad_xy_nm: float = 85.0,
    pad_z_nm: float = 85.0,
    sub_depth_nm: float = 65.0,
    sub_near_depth_nm: Optional[float] = None,
    extra_z_neg_nm: float = 28.0,
    pml_thickness_nm: float = 75.0,
    pml_alpha: complex = 1.2j,
    curve_order: int = 3,
    grading: float = 0.45,
) -> MeshBundle:
    """
    Buduje siatkę 3D łańcucha N nanosfer w dielektryku (SiO2) umieszczonego
    w odległości `h_spacer_nm` nad absorbującym podłożem półprzewodnikowym Si
    (interfejs na płaszczyźnie y = -(a + max(h_spacer_nm, 0.5))).

    Używa kartezjańskiej warstwy PML obejmującej zarówno górny dielektryk (`pml_host`),
    jak i dolne podłoże krzemowe (`pml_sub`), bez odbić na granicy warstw.
    Pozwala niezależnie kontrolować gęstość siatki w warstwie naskórkowej krzemu
    (`h_sub_near_nm`), objętości podłoża (`h_sub_nm`) oraz dolnym PML (`h_pml_sub_nm`).
    """
    a = float(radius_nm)
    d = float(d_over_a) * a
    z_centers = np.arange(n_spheres, dtype=float) * d
    centers_3d = np.column_stack([np.zeros(n_spheres), np.zeros(n_spheres), z_centers])

    # Minimalny dystans numeryczny 0.5 nm przy h_spacer=0 zapobiega zdegenerowanym czworościanom
    # przy styczności punktowej sfery z płaszczyzną podłoża (zachowując fizykę kontaktu bliskiego pola).
    h_eff = max(float(h_spacer_nm), 0.5)
    y_sub = -(a + h_eff)

    h_metal = a / 3.2 if h_metal_nm is None else float(h_metal_nm)
    h_near = a / 2.2 if h_near_nm is None else float(h_near_nm)
    h_sub_near = min(h_sub_nm, 5.0) if h_sub_near_nm is None else float(h_sub_near_nm)
    h_pml_sub = min(h_pml_nm, 20.0) if h_pml_sub_nm is None else float(h_pml_sub_nm)
    sub_near_depth = 1.5 * a if sub_near_depth_nm is None else float(sub_near_depth_nm)

    r_near_x = a + 7.0
    y_near_hi = a + 7.0
    y_near_lo = max(y_sub, -(a + 12.0))
    z_near_lo = float(z_centers[0] - a - extra_z_neg_nm)
    z_near_hi = float(z_centers[-1] + a + 18.0)

    x_air = float(pad_xy_nm)
    y_air_hi = float(pad_xy_nm)
    y_sub_lo = y_sub - float(sub_depth_nm)
    z_air_lo = z_near_lo - float(pad_z_nm)
    z_air_hi = z_near_hi + float(pad_z_nm)

    t_pml = float(pml_thickness_nm)
    x_out = x_air + t_pml
    y_out_hi = y_air_hi + t_pml
    y_out_lo = y_sub_lo - t_pml
    z_out_lo = z_air_lo - t_pml
    z_out_hi = z_air_hi + t_pml

    x_lo = 0.0 if symmetry == "half_x" else -x_air
    x_out_lo = 0.0 if symmetry == "half_x" else -x_out
    sym_factor = 2.0 if symmetry == "half_x" else 1.0

    # Górna część (dielektryk / SiO2, y >= y_sub)
    near_box = occ.Box(
        occ.Pnt(max(-r_near_x, x_lo), y_near_lo, z_near_lo),
        occ.Pnt(r_near_x, y_near_hi, z_near_hi),
    )
    host_box = occ.Box(occ.Pnt(x_lo, y_sub, z_air_lo), occ.Pnt(x_air, y_air_hi, z_air_hi))
    host_out = occ.Box(occ.Pnt(x_out_lo, y_sub, z_out_lo), occ.Pnt(x_out, y_out_hi, z_out_hi))

    # Dolna część (podłoże krzemowe Si, y <= y_sub) — warstwa przypowierzchniowa ~2.5*delta_I (~22.5 nm)
    sub_near = occ.Box(
        occ.Pnt(max(-r_near_x, x_lo), max(y_sub - sub_near_depth, y_sub_lo), z_near_lo),
        occ.Pnt(r_near_x, y_sub, z_near_hi),
    )
    sub_box = occ.Box(occ.Pnt(x_lo, y_sub_lo, z_air_lo), occ.Pnt(x_air, y_sub, z_air_hi))
    sub_out = occ.Box(occ.Pnt(x_out_lo, y_out_lo, z_out_lo), occ.Pnt(x_out, y_sub, z_out_hi))

    sphere_solids: list[occ.Solid] = []
    sphere_materials: list[str] = []
    sphere_sym_factors: dict[int, float] = {}
    for idx, zc in enumerate(z_centers):
        sph = occ.Sphere(occ.Pnt(0.0, 0.0, float(zc)), a)
        s_cut = sph * near_box if symmetry == "half_x" else sph
        mat_name = f"metal_{idx}"
        s_cut.mat(mat_name)
        s_cut.maxh = h_metal
        sphere_solids.append(s_cut)
        sphere_materials.append(mat_name)
        sphere_sym_factors[idx] = sym_factor

    spheres_union = sphere_solids[0]
    for s in sphere_solids[1:]:
        spheres_union = spheres_union + s

    near_host = near_box - spheres_union
    near_host.mat("host_near")
    near_host.maxh = h_near

    outer_host = host_box - near_box
    outer_host.mat("host")
    outer_host.maxh = h_host_nm

    pml_host = host_out - host_box
    pml_host.mat("pml_host")
    pml_host.maxh = h_pml_nm

    sub_near.mat("substrate_near")
    sub_near.maxh = h_sub_near

    outer_sub = sub_box - sub_near
    outer_sub.mat("substrate")
    outer_sub.maxh = h_sub_nm

    pml_sub = sub_out - sub_box
    pml_sub.mat("pml_sub")
    pml_sub.maxh = h_pml_sub

    shape = occ.Glue(
        list(sphere_solids) + [near_host, outer_host, pml_host, sub_near, outer_sub, pml_sub]
    )

    tol = 1e-3
    for face in shape.faces:
        bb = face.bounding_box
        pmin, pmax = bb[0], bb[1]
        if symmetry == "half_x" and abs(pmin.x) < tol and abs(pmax.x) < tol:
            face.name = "sym_x"
        elif (
            abs(pmin.x - x_out) < tol and abs(pmax.x - x_out) < tol
            or (x_out_lo < 0 and abs(pmin.x - x_out_lo) < tol and abs(pmax.x - x_out_lo) < tol)
            or abs(pmin.y - y_out_hi) < tol and abs(pmax.y - y_out_hi) < tol
            or abs(pmin.y - y_out_lo) < tol and abs(pmax.y - y_out_lo) < tol
            or abs(pmin.z - z_out_hi) < tol and abs(pmax.z - z_out_hi) < tol
            or abs(pmin.z - z_out_lo) < tol and abs(pmax.z - z_out_lo) < tol
        ):
            face.name = "outer"

    geo = occ.OCCGeometry(shape)
    ngmesh = geo.GenerateMesh(maxh=max(h_host_nm, h_pml_nm), grading=grading)
    mesh = ngs.Mesh(ngmesh)
    if curve_order > 1:
        mesh.Curve(curve_order)

    bundle = MeshBundle(
        mesh=mesh,
        radius_nm=a,
        n_spheres=n_spheres,
        d_over_a=float(d_over_a),
        sphere_centers_nm=centers_3d,
        sphere_materials=sphere_materials,
        active_sphere_indices=list(range(n_spheres)),
        sphere_symmetry_factors=sphere_sym_factors,
        symmetry_mode=symmetry,
        symmetry_factor=sym_factor,
        pml_type="cartesian",
        pml_materials=["pml_host", "pml_sub"],
        pml_params={
            "mins": (-x_air, y_sub_lo, z_air_lo),
            "maxs": (x_air, y_air_hi, z_air_hi),
            "thickness": t_pml,
        },
        monitor_boundary=None,
        outer_boundary="outer",
        has_substrate=True,
        substrate_y_nm=y_sub,
        spacer_thickness_nm=float(h_spacer_nm),
    )
    bundle.apply_pml(alpha=pml_alpha)
    return bundle
