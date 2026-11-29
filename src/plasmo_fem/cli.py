"""Prosty interfejs wiersza poleceń (CLI) pakietu `plasmo_fem`."""

from __future__ import annotations

import argparse

from .geometry import build_single_sphere_mesh
from .materials import epsilon_metal, wavelength_to_omega
from .mie_analytic import mie_efficiencies
from .postprocess import compute_scattering_metrics, sample_pml_radial_profile
from .solver import PlasmonicFEMSolver


def main_validate() -> None:
    """Szybka walidacja CLI: porównanie 3D FEM (1/4 symetrii) z dokładną teorią Mie."""
    parser = argparse.ArgumentParser(
        prog="plasmo-fem-validate",
        description="Szybki benchmark 3D FEM (NGSolve HCurl) vs dokładna teoria Mie.",
    )
    parser.add_argument("--material", choices=["Au", "Ag", "Cu"], default="Ag")
    parser.add_argument("--radius-nm", type=float, default=15.0)
    parser.add_argument("--wavelength-nm", type=float, default=242.0)
    parser.add_argument("--model", choices=["rpa_drude", "johnson_christy"], default="rpa_drude")
    parser.add_argument("--order", type=int, default=2)
    args = parser.parse_args()

    omega = float(wavelength_to_omega(args.wavelength_nm * 1e-9))
    eps_m = complex(epsilon_metal(omega, material=args.material, radius_m=args.radius_nm * 1e-9, model=args.model))
    mie = mie_efficiencies(args.wavelength_nm * 1e-9, args.radius_nm * 1e-9, eps_m, eps_bg=1.0)

    bundle = build_single_sphere_mesh(
        radius_nm=args.radius_nm,
        symmetry="quarter_xy",
        h_metal_nm=args.radius_nm / 4.5,
        h_air_nm=20.0,
        h_pml_nm=20.0,
        r_pml_in_nm=105.0,
        r_pml_out_nm=210.0,
        pml_alpha=1.0j,
    )
    solver = PlasmonicFEMSolver(bundle, order=args.order)
    sol = solver.solve_plane_wave(args.wavelength_nm, eps_m, eps_bg=1.0, polarization="T")
    met = compute_scattering_metrics(sol)
    pml = sample_pml_radial_profile(sol)

    print(f"[plasmo_fem] {args.material}, a={args.radius_nm} nm, lambda={args.wavelength_nm} nm ({args.model})")
    print(f"  eps_m = {eps_m.real:.4f} + {eps_m.imag:.4f}j | DOFs = {sol.ndof} | t = {sol.solve_time_s:.2f} s")
    print(f"  Mie  : Q_ext={mie.Q_ext:.4f}, Q_sca={mie.Q_sca:.4f}, Q_abs={mie.Q_abs:.4f}")
    print(
        f"  FEM  : Q_ext={met.Q_ext:.4f} ({100*(met.Q_ext-mie.Q_ext)/mie.Q_ext:+.2f}%), "
        f"Q_sca={met.Q_sca_vol:.4f} ({100*(met.Q_sca_vol-mie.Q_sca)/mie.Q_sca:+.2f}%), "
        f"Q_abs={met.Q_abs:.4f} ({100*(met.Q_abs-mie.Q_abs)/mie.Q_abs:+.2f}%)"
    )
    if met.Q_sca_poynting is not None:
        print(f"  Poynt: Q_sca={met.Q_sca_poynting:.4f} (bilans energii diff={100*met.energy_balance_rel_diff:.2f}%)")
    print(
        f"  PML  : d(phi)/dr = {pml['dphi_dr_nm_inv']:+.4f} nm^-1 (want >0), "
        f"tłumienie = {pml['pml_attenuation_ratio']:.4f}"
    )
