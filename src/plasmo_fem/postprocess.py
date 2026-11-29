"""
Moduł postprocessingu fizycznego dla wyników 3D FEM (`plasmo_fem`).

Oblicza wszystkie wielkości elektromagnetyczne i kwantowo-optyczne zdefiniowane w pracy:
  1. Przekroje czynne i sprawności rozpraszania/absorpcji/ekstynkcji:
       - Q_abs (całka objętościowa strat Joule'a w metalu),
       - Q_ext (objętościowe twierdzenie optyczne),
       - Q_sca_vol = Q_ext - Q_abs oraz niezależny strumień Poyntinga Q_sca_poynting
         przez zamkniętą powierzchnię monitorową `monitor`.
  2. Rozkład mocy absorbowanej na poszczególne nanosfery P_abs_l (l = 0..N-1)
     oraz dopasowanie wykładnicze długości propagacji L_prop z zaniku P_abs_l ~ exp(-z_l / L_prop).
  3. Mapy 2D wzmocnienia pola |E|/|E_0| (z automatycznym odbiciem lustrzanym z domeny 1/4
     do pełnego przekroju x in [-L, L] lub y in [-L, L] dla czytelnej wizualizacji hot-spotów!).
  4. Parametry sprzężenia emitera kwantowego (Moduł K3):
       - Całkowity czynnik Purcella F_tot (metodą całki wzajemności Lorentza oraz punktową),
       - Dekompozycja F_abs (straty omowe + energia prowadzona w łańcuchu) oraz F_rad = F_tot - F_abs,
       - Sprawność sprzężenia beta_guided = P_chain(l >= 1) / P_tot oraz beta_nonrad = P_abs / P_tot,
       - Efektywne sprzężenie między dwoma emiterami J_AB / gamma_0 i Gamma_AB / gamma_0.
  5. Diagnostyka warstwy PML: profil radialny |E_sc(r)| oraz nachylenie fazy d(arg E)/dr > 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import ngsolve as ngs
import numpy as np

from .solver import FEMSolution, eval_analytic_dipole_field_np


@dataclass(frozen=True)
class ScatteringMetrics:
    """Przekroje czynne i sprawności dla pobudzenia falą płaską."""

    Q_ext: float
    Q_sca_vol: float
    Q_abs: float
    Q_sca_poynting: Optional[float]
    sigma_ext_nm2: float
    sigma_sca_nm2: float
    sigma_abs_nm2: float
    energy_balance_rel_diff: Optional[float]


@dataclass(frozen=True)
class EmitterMetrics:
    """Wielkości elektrodynamiczne i kwantowe dla emitera dipolowego przy nanołańcuchu."""

    F_tot: float
    F_tot_point: Optional[float]
    F_abs: float
    F_rad: float
    quantum_efficiency: float
    F_abs_per_sphere: np.ndarray
    beta_guided: float
    beta_nonrad: float
    J_AB: Optional[float] = None
    Gamma_AB: Optional[float] = None


def compute_scattering_metrics(sol: FEMSolution) -> ScatteringMetrics:
    """
    Oblicza Q_ext, Q_abs, Q_sca (objętościowo i opcjonalnie ze strumienia Poyntinga)
    dla rozwiązania fali płaskiej w sformułowaniu pola rozproszonego.

    Dla łańcucha N nanosfer sprawności Q są unormowane do sumarycznego pola geometrycznego
    N * pi * a^2 (dla N=1 daje standardową definicję Mie sigma / (pi * a^2)).
    """
    if sol.formulation != "scattered_plane_wave":
        raise ValueError("`compute_scattering_metrics` wymaga rozwiązania `scattered_plane_wave`.")

    bundle = sol.bundle
    mesh = bundle.mesh
    n_bg = float(np.sqrt(sol.eps_bg))
    k0 = sol.k0_nm
    sym = bundle.symmetry_factor
    metal_dom = mesh.Materials("|".join(bundle.sphere_materials))

    # 1. Absorpcja objętościowa (straty Joule'a w metalu)
    abs_int = float(
        np.real(ngs.Integrate(sol.E_tot_cf * ngs.Conj(sol.E_tot_cf), mesh, definedon=metal_dom))
    )
    sigma_abs = sym * (k0 / n_bg) * sol.eps_metal.imag * abs_int

    # 2. Ekstynkcja objętościowa (twierdzenie optyczne / praca pola padającego na prądzie polaryzacji)
    ext_int = complex(
        ngs.Integrate(
            (sol.eps_metal - sol.eps_bg) * (sol.E_tot_cf * ngs.Conj(sol.E_inc_cf)),
            mesh,
            definedon=metal_dom,
        )
    )
    sigma_ext = sym * (k0 / n_bg) * float(np.imag(ext_int))
    sigma_sca_vol = sigma_ext - sigma_abs

    geom_area = float(bundle.n_spheres * np.pi * (bundle.radius_nm**2))

    # 3. Niezależny strumień Poyntinga przez powierzchnię monitorową (jeśli obecna)
    q_sca_poynt: Optional[float] = None
    ebal_diff: Optional[float] = None
    if bundle.monitor_boundary and bundle.monitor_boundary in set(mesh.GetBoundaries()):
        E_vol = ngs.BoundaryFromVolumeCF(sol.E_sc)
        curlE_vol = ngs.BoundaryFromVolumeCF(ngs.curl(sol.E_sc))
        n_vec = ngs.specialcf.normal(3)
        # Środek geometryczny układu sfer jako punkt odniesienia dla wektora zewnętrznego
        c_mid = np.mean(bundle.sphere_centers_nm, axis=0)
        r_vec = ngs.CF((ngs.x - float(c_mid[0]), ngs.y - float(c_mid[1]), ngs.z - float(c_mid[2])))
        n_out = ngs.IfPos(n_vec * r_vec, n_vec, -n_vec)
        cross_term = ngs.Cross(E_vol, ngs.Conj(curlE_vol))
        flux = complex(
            ngs.Integrate(
                cross_term * n_out,
                mesh,
                definedon=mesh.Boundaries(bundle.monitor_boundary),
            )
        )
        sigma_sca_poynt = sym * (-1.0 / (k0 * n_bg)) * float(np.imag(flux))
        q_sca_poynt = sigma_sca_poynt / geom_area
        if abs(sigma_sca_vol) > 1e-12:
            ebal_diff = abs(sigma_sca_poynt - sigma_sca_vol) / abs(sigma_sca_vol)

    return ScatteringMetrics(
        Q_ext=sigma_ext / geom_area,
        Q_sca_vol=sigma_sca_vol / geom_area,
        Q_abs=sigma_abs / geom_area,
        Q_sca_poynting=q_sca_poynt,
        sigma_ext_nm2=sigma_ext,
        sigma_sca_nm2=sigma_sca_vol,
        sigma_abs_nm2=sigma_abs,
        energy_balance_rel_diff=ebal_diff,
    )


def compute_sphere_absorption_profile(sol: FEMSolution) -> np.ndarray:
    """
    Oblicza moc absorbowaną (w jednostkach proporcjonalnych do int_l Im(eps_m)*|E_tot|^2 dV)
    dla każdej z N nanosfer z osobna, z pełnym uwzględnieniem symetrii 1/4 / 1/2.
    """
    bundle = sol.bundle
    mesh = bundle.mesh
    n_spheres = bundle.n_spheres
    p_abs = np.zeros(n_spheres, dtype=float)

    for idx, mat_name in zip(bundle.active_sphere_indices, bundle.sphere_materials):
        mult = bundle.sphere_symmetry_factors[idx]
        val = float(
            np.real(
                ngs.Integrate(
                    sol.E_tot_cf * ngs.Conj(sol.E_tot_cf),
                    mesh,
                    definedon=mesh.Materials(mat_name),
                    order=2 * sol.order + 2,
                )
            )
        )
        p_abs[idx] = mult * sol.eps_metal.imag * val

    # Dla symetrii quarter_yz (odbicie z -> -z) uzupełniamy drugą połowę łańcucha lustrzanie
    if bundle.symmetry_mode == "quarter_yz":
        for idx in range(n_spheres):
            mirror = n_spheres - 1 - idx
            if p_abs[idx] == 0.0 and p_abs[mirror] > 0.0:
                p_abs[idx] = p_abs[mirror]

    return p_abs


def compute_substrate_absorption(sol: FEMSolution) -> float:
    """
    Oblicza całkowitą moc absorbowaną w fizycznym obszarze podłoża krzemowego
    (substrate_near + substrate, bez PML) w tych samych jednostkach co `compute_sphere_absorption_profile`.
    """
    if not sol.bundle.has_substrate or sol.eps_substrate is None:
        return 0.0
    mesh = sol.bundle.mesh
    mats = [m for m in ("substrate_near", "substrate") if m in set(mesh.GetMaterials())]
    if not mats:
        return 0.0
    sub_dom = mesh.Materials("|".join(mats))
    val = float(
        np.real(ngs.Integrate(sol.E_tot_cf * ngs.Conj(sol.E_tot_cf), mesh, definedon=sub_dom))
    )
    return float(sol.bundle.symmetry_factor * sol.eps_substrate.imag * val)


def compute_emitter_metrics(
    sol: FEMSolution,
    emitter_B_pos_nm: Optional[tuple[float, float, float]] = None,
) -> EmitterMetrics:
    """
    Oblicza pełny zestaw metryk Modułu K3 dla rozwiązania `scattered_dipole`:
      - F_tot (z całki wzajemności Lorentza — wysoka dokładność, brak szumu punktowego),
      - F_tot_point (bezpośrednia ewaluacja E_sc(r_d) jako krzyżowa weryfikacja),
      - F_abs i podział na każdą sferę F_abs_per_sphere,
      - F_rad = F_tot - F_abs oraz sprawność kwantowa QE = F_rad / F_tot,
      - beta_guided = sum_{l>=1} F_abs_l / F_tot (udział mocy przekazanej dalej wzdłuż łańcucha),
      - opcjonalnie J_AB / gamma_0 i Gamma_AB / gamma_0 w pozycji drugiego emitera B.
    """
    if sol.formulation != "scattered_dipole":
        raise ValueError("`compute_emitter_metrics` wymaga rozwiązania `scattered_dipole`.")

    bundle = sol.bundle
    mesh = bundle.mesh
    k_bg = sol.k0_nm * float(np.sqrt(sol.eps_bg))
    sym = bundle.symmetry_factor
    metal_dom = mesh.Materials("|".join(bundle.sphere_materials))
    pref_vol = 3.0 / (8.0 * np.pi * sol.eps_bg * (k_bg**3))

    # 1. F_tot z całki wzajemności Lorentza
    recip_int = sym * complex(
        ngs.Integrate(
            (sol.eps_metal - sol.eps_bg) * (sol.E_inc_cf * sol.E_tot_cf),
            mesh,
            definedon=metal_dom,
            order=2 * sol.order + 2,
        )
    )
    F_tot = float(1.0 + pref_vol * float(np.imag(recip_int)))

    # 2. Krzyżowa kontrola: bezpośrednia ewaluacja E_sc w punkcie dipola r_d
    F_tot_pt: Optional[float] = None
    if sol.dipole_pos_nm is not None and sol.dipole_unit_vec is not None and sol.E_sc is not None:
        xd, yd, zd = sol.dipole_pos_nm
        # Mikroskopijne przesunięcie (1e-4 nm) do wnętrza ćwiartki x>=0, y>=0
        px = max(xd, 1e-4) if bundle.symmetry_mode in ("quarter_xy", "half_x") else xd
        py = max(yd, 1e-4) if bundle.symmetry_mode in ("quarter_xy", "quarter_yz") else yd
        try:
            mp = mesh(px, py, zd)
            e_sc_val = np.asarray(sol.E_sc(mp), dtype=complex)
            p_dot_e = complex(np.dot(np.asarray(sol.dipole_unit_vec), e_sc_val))
            F_tot_pt = float(1.0 + (1.5 / (k_bg**3)) * float(np.imag(p_dot_e)))
        except Exception:
            F_tot_pt = None

    # 3. Absorpcja w poszczególnych sferach (znormalizowana do P_0)
    raw_abs = compute_sphere_absorption_profile(sol)
    F_abs_per_sphere = pref_vol * raw_abs
    F_abs = float(np.sum(F_abs_per_sphere))
    F_rad = float(max(F_tot - F_abs, 0.0))
    qe = float(F_rad / F_tot) if F_tot > 0.0 else 0.0

    # 4. Sprawność sprzężenia beta_guided (energia przekazana poza pierwszą sferę l >= 1)
    if bundle.n_spheres > 1 and F_tot > 0.0:
        beta_guided = float(np.sum(F_abs_per_sphere[1:]) / F_tot)
    else:
        beta_guided = 0.0
    beta_nonrad = float(F_abs / F_tot) if F_tot > 0.0 else 0.0

    # 5. Efektywne sprzężenie między dwoma emiterami A i B (J_AB, Gamma_AB)
    J_AB: Optional[float] = None
    Gamma_AB: Optional[float] = None
    if emitter_B_pos_nm is not None and sol.dipole_pos_nm is not None and sol.E_sc is not None:
        xb, yb, zb = emitter_B_pos_nm
        pxb = max(xb, 1e-4) if bundle.symmetry_mode in ("quarter_xy", "half_x") else xb
        pyb = max(yb, 1e-4) if bundle.symmetry_mode in ("quarter_xy", "quarter_yz") else yb
        try:
            e_sc_b = np.asarray(sol.E_sc(mesh(pxb, pyb, zb)), dtype=complex)
            e_dip_b = eval_analytic_dipole_field_np(
                (pxb, pyb, zb), sol.dipole_pos_nm, sol.k0_nm, sol.eps_bg, sol.polarization
            )
            e_tot_b = e_dip_b + e_sc_b
            p_vec = np.asarray(sol.dipole_unit_vec, dtype=float)
            p_dot_eb = complex(np.dot(p_vec, e_tot_b))
            Gamma_AB = float((1.5 / (k_bg**3)) * float(np.imag(p_dot_eb)))
            J_AB = float(-0.5 * (1.5 / (k_bg**3)) * float(np.real(p_dot_eb)))
        except Exception:
            J_AB, Gamma_AB = None, None

    return EmitterMetrics(
        F_tot=F_tot,
        F_tot_point=F_tot_pt,
        F_abs=F_abs,
        F_rad=F_rad,
        quantum_efficiency=qe,
        F_abs_per_sphere=F_abs_per_sphere,
        beta_guided=beta_guided,
        beta_nonrad=beta_nonrad,
        J_AB=J_AB,
        Gamma_AB=Gamma_AB,
    )


def fit_propagation_length_um(
    z_centers_nm: np.ndarray,
    intensity_profile: np.ndarray,
    start_index: int = 1,
    end_index: Optional[int] = None,
) -> tuple[float, float]:
    """
    Dopasowuje długość propagacji L_prop [um] z wykładniczego zaniku mocy (intensywności):
        I(z) = I_0 * exp(-z / L_prop)   <=>   ln I(z) = const - z / L_prop.

    Domyślnie pomija pierwszą sferę (index 0, zdominowaną przez bezpośrednie pole bliskie
    emitera) oraz ostatnią sferę (index N-1, z możliwym odbiciem brzegowym na końcu łańcucha,
    jeśli N >= 5).

    Zwraca: (L_prop_um, R2_fit).
    """
    z = np.asarray(z_centers_nm, dtype=float)
    y = np.asarray(intensity_profile, dtype=float)
    n = len(z)
    if end_index is None:
        end_index = n - 1 if n >= 5 else n
    sl = slice(start_index, end_index)
    z_fit = z[sl]
    y_fit = y[sl]

    valid = y_fit > 0.0
    z_fit = z_fit[valid]
    y_fit = y_fit[valid]
    if len(z_fit) < 2:
        return float("nan"), 0.0

    log_y = np.log(y_fit)
    slope, intercept = np.polyfit(z_fit, log_y, 1)
    y_pred = slope * z_fit + intercept
    ss_res = float(np.sum((log_y - y_pred) ** 2))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    if slope >= -1e-12:
        return float("inf"), float(r2)
    L_prop_nm = -1.0 / slope
    return float(L_prop_nm * 1e-3), float(r2)


def analyze_chain_decay(
    z_centers_nm: np.ndarray,
    intensity_profile: np.ndarray,
    start_index: int = 1,
    end_index: Optional[int] = None,
) -> dict[str, object]:
    """
    Kompleksowa, uczciwa analiza zaniku mocy wzdłuż skończonego nanołańcucha:
      - `L_prop_ols_um`, `fit_r2`: klasyczne dopasowanie MNK ln(P_l) = const - z_l / L_prop,
      - `L_prop_env_um`, `env_r2`, `n_peaks_env`: dopasowanie do obwiedni lokalnych maksimów
        (strzałek fali stojącej Fabry'ego–Pérota dla l >= 1),
      - `T_end = P_N / P_1` oraz `T_far_half`: jednoznaczne metryki transmisji bez artefaktów dopasowania,
      - `regime_flag`: 'exponential' (R^2 >= 0.70), 'standing_wave' (R^2 < 0.70),
        'stop_band' (gwałtowny zanik L_prop < 0.05 um, R^2 >= 0.70) lub 'non_decaying'.
    """
    z = np.asarray(z_centers_nm, dtype=float)
    y = np.asarray(intensity_profile, dtype=float)
    n = len(z)

    L_ols, r2_ols = fit_propagation_length_um(z, y, start_index=start_index, end_index=end_index)
    t_end = float(y[-1] / max(float(y[0]), 1e-30)) if n >= 1 else 0.0
    t_far_half = float(np.sum(y[n // 2 :]) / max(float(np.sum(y)), 1e-30)) if n >= 2 else 0.0

    # Wykrycie lokalnych maksimów (strzałek fali stojącej) dla indeksów l >= 1
    peak_indices: list[int] = []
    for i in range(1, n):
        if y[i] <= 0.0:
            continue
        is_left_ok = (i == 1) or (y[i] >= y[i - 1])
        is_right_ok = (i == n - 1) or (y[i] >= y[i + 1])
        if i == 1 and n > 2 and y[1] < y[2]:
            is_right_ok = False
        if i == n - 1 and n > 2 and y[n - 1] < y[n - 2]:
            is_left_ok = False
        if is_left_ok and is_right_ok:
            peak_indices.append(i)

    if len(peak_indices) >= 2:
        zp = z[peak_indices]
        yp = np.log(y[peak_indices])
        sl_p, ic_p = np.polyfit(zp, yp, 1)
        yp_pred = sl_p * zp + ic_p
        ss_res = float(np.sum((yp - yp_pred) ** 2))
        ss_tot = float(np.sum((yp - np.mean(yp)) ** 2))
        env_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
        L_env = float((-1.0 / sl_p) * 1e-3) if sl_p < -1e-12 else float("inf")
    else:
        L_env, env_r2 = L_ols, r2_ols

    # Klasyfikacja reżimu propagacji
    if (not np.isfinite(L_ols)) or (len(peak_indices) >= 2 and not np.isfinite(L_env)) or (t_end > 1.05):
        regime = "non_decaying"
    elif np.isfinite(L_ols) and L_ols < 0.05 and r2_ols >= 0.70:
        regime = "stop_band"
    elif r2_ols >= 0.70:
        regime = "exponential"
    else:
        regime = "standing_wave"

    return {
        "L_prop_ols_um": float(L_ols),
        "fit_r2": float(r2_ols),
        "L_prop_env_um": float(L_env),
        "env_r2": float(env_r2),
        "n_peaks_env": int(len(peak_indices)),
        "T_end": float(t_end),
        "T_far_half": float(t_far_half),
        "regime_flag": regime,
    }


def _compute_half_max_width_nm(t_pos_nm: np.ndarray, profile_norm: np.ndarray) -> float:
    """
    Wyznacza pełną szerokość połówkową FWHM [nm] dla symetrycznego profilu próbkowanego
    na t >= 0 (t_pos_nm[0] == 0, profile_norm w [0, 1]).
    Używa najbardziej zewnętrznego przekroczenia progu 0.5 (poprawne zarówno dla maksimum
    w środku szczeliny, jak i dla maksimów brzegowych w płaszczyźnie równikowej sfery).
    """
    above = np.where(profile_norm >= 0.5)[0]
    if len(above) == 0:
        return float("nan")
    idx_last = int(above[-1])
    if idx_last >= len(t_pos_nm) - 1:
        return float(2.0 * t_pos_nm[-1])
    y0 = float(profile_norm[idx_last])
    y1 = float(profile_norm[idx_last + 1])
    t0 = float(t_pos_nm[idx_last])
    t1 = float(t_pos_nm[idx_last + 1])
    if abs(y0 - y1) < 1e-15:
        t_half = t0
    else:
        frac = (y0 - 0.5) / (y0 - y1)
        t_half = t0 + frac * (t1 - t0)
    return float(2.0 * t_half)


def sample_transverse_profile(
    sol: FEMSolution,
    z_pos_nm: float,
    t_max_nm: float = 80.0,
    n_half_points: int = 81,
    axis: Literal["x", "y"] = "x",
    use_total_field: bool = True,
) -> dict[str, object]:
    """
    Próbkuje przekrój poprzeczny natężenia pola |E(t, z0)| i intensywności |E(t, z0)|^2
    prostopadle do osi łańcucha (t in [-t_max_nm, +t_max_nm]) oraz wyznacza szerokość
    połówkową FWHM dla |E| i |E|^2 w zestawieniu z granicą dyfrakcyjną lambda / 2.
    """
    mesh = sol.bundle.mesh
    sym = sol.bundle.symmetry_mode
    cf = sol.E_tot_cf if use_total_field else sol.E_sc
    if cf is None:
        cf = sol.E_tot_cf

    t_pos = np.linspace(0.0, float(t_max_nm), int(n_half_points))
    e_pos = np.full_like(t_pos, np.nan, dtype=float)
    eps_shift = 1e-3

    zq = abs(float(z_pos_nm)) if sym == "quarter_yz" else float(z_pos_nm)
    if sym == "quarter_yz" and zq < eps_shift:
        zq = eps_shift

    for i, tv in enumerate(t_pos):
        if axis == "x":
            xq, yq = float(tv), 0.0
        else:
            xq, yq = 0.0, float(tv)

        if sym in ("quarter_xy", "half_x") and xq < eps_shift:
            xq = eps_shift
        if sym in ("quarter_xy", "quarter_yz") and yq < eps_shift:
            yq = eps_shift
        try:
            val = np.asarray(cf(mesh(xq, yq, zq)), dtype=complex)
            e_pos[i] = float(np.linalg.norm(val))
        except Exception:
            e_pos[i] = np.nan

    # Uzupełnienie ewentualnych pojedynczych punktów brzegowych przez interpolację
    finite = np.isfinite(e_pos)
    if np.any(~finite) and np.any(finite):
        e_pos = np.interp(t_pos, t_pos[finite], e_pos[finite])

    e_max = float(np.max(e_pos)) if len(e_pos) > 0 else 0.0
    e_norm_pos = e_pos / max(e_max, 1e-30)
    i_norm_pos = e_norm_pos**2

    fwhm_e = _compute_half_max_width_nm(t_pos, e_norm_pos)
    fwhm_i = _compute_half_max_width_nm(t_pos, i_norm_pos)
    diff_limit = 0.5 * float(sol.wavelength_nm)

    # Pełny symetryczny profil [-t_max, +t_max]
    t_full = np.concatenate([-t_pos[:0:-1], t_pos])
    e_full = np.concatenate([e_pos[:0:-1], e_pos])
    e_norm_full = np.concatenate([e_norm_pos[:0:-1], e_norm_pos])
    i_norm_full = np.concatenate([i_norm_pos[:0:-1], i_norm_pos])

    return {
        "z_pos_nm": float(z_pos_nm),
        "axis": axis,
        "t_nm": t_full,
        "E_abs": e_full,
        "E_norm": e_norm_full,
        "I_norm": i_norm_full,
        "E_max": e_max,
        "fwhm_E_nm": fwhm_e,
        "fwhm_I_nm": fwhm_i,
        "diffraction_limit_nm": diff_limit,
        "confinement_ratio_E": float(diff_limit / fwhm_e) if (np.isfinite(fwhm_e) and fwhm_e > 0) else float("nan"),
        "confinement_ratio_I": float(diff_limit / fwhm_i) if (np.isfinite(fwhm_i) and fwhm_i > 0) else float("nan"),
    }


def sample_field_slice_2d(
    sol: FEMSolution,
    z_range_nm: tuple[float, float],
    transverse_range_nm: tuple[float, float],
    nz: int = 180,
    nt: int = 80,
    plane: Literal["xz", "yz"] = "xz",
    use_total_field: bool = True,
    exclude_dipole_radius_nm: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Próbkuje natężenie pola |E(r)| na siatce 2D w płaszczyźnie xz (y=0) lub yz (x=0).
    Automatycznie wykorzystuje symetrię lustrzaną z domeny 1/4 lub 1/2, aby zwrócić
    pełną symetryczną mapę 2D na [-T, +T] x [z_min, z_max].

    Zwraca: (t_coords_nm, z_coords_nm, E_mag_2d) o kształcie (nt, nz).
    """
    mesh = sol.bundle.mesh
    sym = sol.bundle.symmetry_mode
    cf = sol.E_tot_cf if use_total_field else sol.E_sc
    if cf is None:
        cf = sol.E_tot_cf

    z_arr = np.linspace(float(z_range_nm[0]), float(z_range_nm[1]), nz)
    t_arr = np.linspace(float(transverse_range_nm[0]), float(transverse_range_nm[1]), nt)
    mag = np.full((nt, nz), np.nan, dtype=float)

    eps_shift = 1e-3
    for it, tv in enumerate(t_arr):
        for iz, zv in enumerate(z_arr):
            if plane == "xz":
                x_eval, y_eval, z_eval = float(tv), 0.0, float(zv)
            else:
                x_eval, y_eval, z_eval = 0.0, float(tv), float(zv)

            # Wykluczenie osobliwego otoczenia dipola punktowego w scattered_dipole
            if (
                use_total_field
                and sol.formulation == "scattered_dipole"
                and sol.dipole_pos_nm is not None
            ):
                dist_d = np.sqrt(
                    (x_eval - sol.dipole_pos_nm[0]) ** 2
                    + (y_eval - sol.dipole_pos_nm[1]) ** 2
                    + (z_eval - sol.dipole_pos_nm[2]) ** 2
                )
                if dist_d < exclude_dipole_radius_nm:
                    continue

            # Mapowanie współrzędnych do ćwiartki/połówki siatki (|E| jest symetryczne!)
            xq = abs(x_eval) if sym in ("quarter_xy", "half_x") else x_eval
            yq = abs(y_eval) if sym in ("quarter_xy", "quarter_yz") else y_eval
            zq = abs(z_eval) if sym == "quarter_yz" else z_eval

            # Minimalne odsunięcie od płaszczyzn symetrii dla stabilnego lookupu w siatce
            if sym in ("quarter_xy", "half_x") and xq < eps_shift:
                xq = eps_shift
            if sym in ("quarter_xy", "quarter_yz") and yq < eps_shift:
                yq = eps_shift
            if sym == "quarter_yz" and zq < eps_shift:
                zq = eps_shift

            try:
                val = np.asarray(cf(mesh(xq, yq, zq)), dtype=complex)
                mag[it, iz] = float(np.linalg.norm(val))
            except Exception:
                mag[it, iz] = np.nan

    # Uzupełnienie ewentualnych pojedynczych NaN medianą lokalną (np. dokładnie w punkcie dipola)
    if np.any(np.isnan(mag)):
        finite_vals = mag[np.isfinite(mag)]
        fill = float(np.percentile(finite_vals, 99.0)) if len(finite_vals) > 0 else 0.0
        mag = np.where(np.isfinite(mag), mag, fill)

    return t_arr, z_arr, mag


def sample_gap_hotspots(sol: FEMSolution, n_points_per_gap: int = 25) -> dict[str, float]:
    """
    Mierzy wzmocnienie pola w szczelinach między kolejnymi nanosferami wzdłuż osi z.
    Zwraca maksimum w szczelinach, średnią w środkach szczelin oraz maksimum na osi.
    Margines brzegowy przy powierzchni metalu skaluje się adaptacyjnie ze szczeliną
    (`min(0.35, 0.08 * gap)`), dzięki czemu ciasne szczeliny d/a = 2.2 są próbkowane dokładnie.
    """
    bundle = sol.bundle
    mesh = bundle.mesh
    sym = bundle.symmetry_mode
    cf = sol.E_tot_cf
    a = bundle.radius_nm
    z_centers = bundle.sphere_centers_nm[:, 2]

    if bundle.n_spheres < 2:
        return {"hotspot_max": 0.0, "gap_center_mean": 0.0}

    xq = 1e-3 if sym in ("quarter_xy", "half_x") else 0.0
    yq = 1e-3 if sym in ("quarter_xy", "quarter_yz") else 0.0

    gap_maxes = []
    gap_centers = []
    for i in range(bundle.n_spheres - 1):
        gap_w = float((z_centers[i + 1] - a) - (z_centers[i] + a))
        margin = min(0.35, max(0.08 * gap_w, 0.05))
        z_lo = z_centers[i] + a + margin
        z_hi = z_centers[i + 1] - a - margin
        if z_hi <= z_lo:
            continue
        zs = np.linspace(z_lo, z_hi, n_points_per_gap)
        vals = []
        for zv in zs:
            zq = abs(float(zv)) if sym == "quarter_yz" else float(zv)
            if sym == "quarter_yz" and zq < 1e-3:
                zq = 1e-3
            try:
                v = np.asarray(cf(mesh(xq, yq, zq)), dtype=complex)
                vals.append(float(np.linalg.norm(v)))
            except Exception:
                pass
        if vals:
            gap_maxes.append(max(vals))
            gap_centers.append(vals[len(vals) // 2])

    return {
        "hotspot_max": float(max(gap_maxes)) if gap_maxes else 0.0,
        "gap_center_mean": float(np.mean(gap_centers)) if gap_centers else 0.0,
    }


def sample_pml_radial_profile(
    sol: FEMSolution,
    n_points: int = 60,
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> dict[str, np.ndarray | float]:
    """
    Próbkuje pole rozproszone E_sc wzdłuż promienia przechodzącego przez granicę PML
    w celu weryfikacji dwóch warunków fizycznych konwencji exp(-i*omega*t):
      1. Zanik amplitudy w PML: |E_sc(R_out)| << |E_sc(R_pml_in)|.
      2. Dodatnie nachylenie fazy w obszarze fizycznym: d(arg E)/dr > 0 (fala wychodząca exp(+ikr)).
    """
    if sol.E_sc is None:
        raise ValueError("`sample_pml_radial_profile` wymaga pola rozproszonego E_sc.")
    bundle = sol.bundle
    if bundle.pml_type != "radial":
        raise ValueError("`sample_pml_radial_profile` dotyczy sferycznej warstwy PML.")

    mesh = bundle.mesh
    r_start = bundle.radius_nm * 2.0
    r_pml_in = float(bundle.pml_params["rad"])
    r_pml_out = float(bundle.pml_params["r_pml_out"])
    r_arr = np.linspace(r_start, r_pml_out - 2.0, n_points)

    d_vec = np.asarray(direction, dtype=float)
    d_vec = d_vec / np.linalg.norm(d_vec)
    eps_shift = 1e-2

    amps = np.zeros(n_points, dtype=float)
    comp = np.zeros(n_points, dtype=complex)
    pol_idx = 0 if sol.polarization == "T" else 2

    # W NGSolve ewaluacja GridFunction(mesh(x,y,z)) w aktywnej domenie PML zwraca 0;
    # tymczasowe zdjęcie transformacji PML odsłania rzeczywiste wartości stopni swobody E_sc
    # we współrzędnych fizycznych (wykładniczy zanik w PML), po czym PML jest przywracane.
    saved_alpha = complex(bundle.pml_params.get("alpha", 1.0j))
    for mat_name in bundle.pml_materials:
        mesh.UnSetPML(mat_name)
    try:
        for i, r in enumerate(r_arr):
            pt = r * d_vec
            x = max(float(pt[0]), eps_shift) if bundle.symmetry_mode in ("quarter_xy", "half_x") else float(pt[0])
            y = max(float(pt[1]), eps_shift) if bundle.symmetry_mode in ("quarter_xy", "quarter_yz") else float(pt[1])
            z = max(float(pt[2]), eps_shift) if bundle.symmetry_mode == "quarter_yz" else float(pt[2])
            val = np.asarray(sol.E_sc(mesh(x, y, z)), dtype=complex)
            amps[i] = float(np.linalg.norm(val))
            comp[i] = val[pol_idx]
    finally:
        bundle.apply_pml(alpha=saved_alpha)

    phys_mask = (r_arr > 0.5 * (r_start + r_pml_in)) & (r_arr < r_pml_in - 3.0)
    phases = np.unwrap(np.angle(comp[phys_mask]))
    dphi_dr = float(np.mean(np.diff(phases) / np.diff(r_arr[phys_mask]))) if np.sum(phys_mask) >= 3 else 0.0

    idx_in = int(np.argmin(np.abs(r_arr - r_pml_in)))
    attenuation = float(amps[-1] / max(amps[idx_in], 1e-30))

    return {
        "r_nm": r_arr,
        "E_sc_abs": amps,
        "E_sc_norm": amps / max(amps[0], 1e-30),
        "R_pml_in_nm": r_pml_in,
        "R_pml_out_nm": r_pml_out,
        "dphi_dr_nm_inv": dphi_dr,
        "pml_attenuation_ratio": attenuation,
    }
