"""
Moduł danych materiałowych i stałych fizycznych dla pakietu `plasmo_fem`.

Konwencja czasowa (obowiązująca globalnie w całym pakiecie):
    E(r, t) = Re[ E(r) * exp(-i * omega * t) ]

W tej konwencji:
  - Fala wychodząca ma zależność przestrzenną exp(+i * k * r).
  - Ośrodek pasywny stratny (metal, absorbujący półprzewodnik) MUSI spełniać
    Im(eps_r(omega)) > 0 dla wszystkich omega > 0.
  - Współczynnik załamania n_c = n + i*k spełnia k >= 0 (eps_r = n_c^2).

Dwa tryby funkcji dielektrycznej metali:
  1. `rpa_drude` (domyślny, weryfikacja 1:1 z notatnikiem CDA):
         gamma(a) = v_F / lambda_B + C * v_F / a  (= 2 / tau_0)
         eps_m(omega, a) = 1 - omega_p^2 / (omega^2 + i * gamma(a) * omega)
     Stałe dla Au, Ag i Cu są identyczne z `praca_inzynierska_plazmonika.ipynb`.
  2. `johnson_christy` (opcjonalny, zakres widzialny/NIR):
     Interpolacja PCHIP tablicowych danych optycznych Johnsona i Christy'ego
     (Phys. Rev. B 6, 4370, 1972) dla Au, Ag i Cu z opcjonalną poprawką
     rozmiarową Kreibiga–Vollmera Delta_gamma_surf(a) = C * v_F / a.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
from scipy.interpolate import PchipInterpolator

# ==============================================================================
# 1. KONWENCJA CZASOWA I STAŁE FIZYCZNE (SI, CODATA 2018 — zgodne 1:1 z CDA)
# ==============================================================================
TIME_CONVENTION: str = "exp(-i*omega*t)"

C_LIGHT: float = 2.99792458e8           # Prędkość światła w próżni [m/s]
HBAR_EV: float = 6.582119569e-16        # Zredukowana stała Plancka [eV*s]
HBAR_J: float = 1.054571817e-34         # Zredukowana stała Plancka [J*s]
E_CHARGE: float = 1.602176634e-19       # Ładunek elementarny [C]
EPS_0: float = 8.8541878128e-12         # Przenikalność elektryczna próżni [F/m]
MU_0: float = 1.0 / (EPS_0 * C_LIGHT**2)  # Przenikalność magnetyczna próżni [H/m]
Z_0: float = float(np.sqrt(MU_0 / EPS_0))  # Impedancja falowa próżni [Ohm]

MaterialName = Literal["Au", "Ag", "Cu"]
MaterialModel = Literal["rpa_drude", "johnson_christy"]

# ==============================================================================
# 2. PARAMETRY MATERIAŁOWE RPA-DRUDE (identyczne z praca_inzynierska_plazmonika.ipynb)
# ==============================================================================
MATERIAL_PARAMS: dict[str, dict[str, object]] = {
    "Au": {
        "name": "Złoto (Au)",
        "short": "Au",
        "omega_p_eV": 8.57,     # Objętościowa częstość plazmowa [eV] (Jacak RPA / Materials 2015)
        "v_F": 1.396e6,         # Prędkość Fermiego [m/s]
        "lambda_B": 53.0e-9,    # Droga swobodna elektronów w objętości [m]
        "C": 1.0,               # Stała rozpraszania na powierzchni sfery
        "color": "#d95f02",
        "marker": "o",
    },
    "Ag": {
        "name": "Srebro (Ag)",
        "short": "Ag",
        "omega_p_eV": 9.01,     # Objętościowa częstość plazmowa [eV] (Drude / J-C)
        "v_F": 1.400e6,         # Prędkość Fermiego [m/s]
        "lambda_B": 57.0e-9,    # Droga swobodna elektronów w objętości [m]
        "C": 1.0,               # Stała rozpraszania na powierzchni sfery
        "color": "#1f78b4",
        "marker": "s",
    },
    "Cu": {
        "name": "Miedź (Cu)",
        "short": "Cu",
        "omega_p_eV": 8.80,     # Objętościowa częstość plazmowa [eV] (model RPA)
        "v_F": 1.570e6,         # Prędkość Fermiego [m/s]
        "lambda_B": 39.0e-9,    # Droga swobodna elektronów w objętości [m]
        "C": 1.0,               # Stała rozpraszania na powierzchni sfery
        "color": "#33a02c",
        "marker": "^",
    },
}

# Otoczenia dielektryczne (Tabela 4 konspektu, zgodne 1:1 z CDA)
ENVIRONMENTS_DICT: dict[str, dict[str, object]] = {
    "Powietrze": {"eps": 1.00, "label": r"Powietrze ($\varepsilon_d = 1.00$)"},
    "Woda": {"eps": 1.78, "label": r"Woda ($\varepsilon_d = 1.78$)"},
    "SiO2": {"eps": 2.10, "label": r"$\mathrm{SiO}_2$ ($\varepsilon_d = 2.10$)"},
    "Polimer": {"eps": 2.25, "label": r"Polimer ($\varepsilon_d = 2.25$)"},
    "Si_eff": {"eps": 4.00, "label": r"Podłoże $\mathrm{Si}_{\mathrm{eff}}$ ($\varepsilon_d = 4.00$)"},
}

# ==============================================================================
# 3. TABLICOWE DANE OPTYCZNE JOHNSON-CHRISTY (1972) (Phys. Rev. B 6, 4370)
#    Wartości: (lambda_nm, n, k)
# ==============================================================================
_JC_DATA_NM: dict[str, np.ndarray] = {
    "Au": np.array([
        [187.9, 1.28, 1.188],
        [206.6, 1.38, 1.403],
        [229.6, 1.48, 1.519],
        [248.0, 1.33, 1.688],
        [269.5, 1.36, 1.816],
        [295.2, 1.52, 1.883],
        [317.9, 1.54, 1.898],
        [344.4, 1.53, 1.874],
        [367.9, 1.48, 1.895],
        [397.4, 1.47, 1.952],
        [430.5, 1.45, 1.948],
        [450.9, 1.38, 1.914],
        [471.4, 1.31, 1.849],
        [495.9, 1.04, 1.833],
        [520.9, 0.62, 2.081],
        [548.6, 0.43, 2.455],
        [582.1, 0.29, 2.863],
        [616.8, 0.21, 3.272],
        [659.5, 0.14, 3.697],
        [704.5, 0.13, 4.103],
        [756.0, 0.14, 4.542],
        [821.1, 0.16, 5.083],
        [892.0, 0.17, 5.663],
        [984.0, 0.22, 6.350],
        [1088.0, 0.27, 7.150],
        [1216.0, 0.35, 8.145],
    ], dtype=float),
    "Ag": np.array([
        [187.9, 1.07, 1.212],
        [206.6, 1.18, 1.312],
        [229.6, 1.34, 1.346],
        [248.0, 1.39, 1.342],
        [269.5, 1.41, 1.331],
        [295.2, 1.42, 1.164],
        [317.9, 0.93, 0.504],
        [331.5, 0.17, 0.829],
        [342.5, 0.14, 1.142],
        [354.2, 0.10, 1.419],
        [367.9, 0.07, 1.657],
        [381.5, 0.05, 1.864],
        [397.4, 0.05, 2.070],
        [413.3, 0.05, 2.275],
        [430.5, 0.04, 2.462],
        [450.9, 0.04, 2.657],
        [471.4, 0.05, 2.869],
        [495.9, 0.05, 3.093],
        [520.9, 0.05, 3.324],
        [548.6, 0.06, 3.586],
        [582.1, 0.05, 3.858],
        [616.8, 0.06, 4.152],
        [659.5, 0.05, 4.483],
        [704.5, 0.04, 4.838],
        [756.0, 0.03, 5.242],
        [821.1, 0.04, 5.727],
        [892.0, 0.04, 6.312],
        [984.0, 0.04, 6.992],
        [1088.0, 0.04, 7.795],
        [1216.0, 0.09, 8.828],
    ], dtype=float),
    "Cu": np.array([
        [187.9, 0.94, 1.337],
        [206.6, 1.04, 1.545],
        [229.6, 1.24, 1.678],
        [248.0, 1.37, 1.783],
        [269.5, 1.45, 1.733],
        [295.2, 1.37, 1.671],
        [317.9, 1.36, 1.775],
        [344.4, 1.34, 1.866],
        [367.9, 1.32, 1.946],
        [397.4, 1.32, 2.116],
        [430.5, 1.25, 2.305],
        [471.4, 1.18, 2.468],
        [520.9, 1.12, 2.599],
        [548.6, 0.94, 2.574],
        [582.1, 0.60, 2.750],
        [616.8, 0.30, 3.205],
        [659.5, 0.22, 3.747],
        [704.5, 0.21, 4.205],
        [756.0, 0.24, 4.665],
        [821.1, 0.26, 5.180],
        [892.0, 0.30, 5.768],
        [984.0, 0.32, 6.421],
        [1088.0, 0.36, 7.217],
        [1216.0, 0.44, 8.212],
    ], dtype=float),
}

# Dane optyczne krystalicznego krzemu (c-Si) wg Aspnes & Studna (PRB 27, 985, 1983) / Green (2008)
# dla Modułu K6 (podłoże półprzewodnikowe Si w zakresie UV-VIS-NIR)
_SI_DATA_NM: np.ndarray = np.array([
    [220.0, 1.32, 3.16],
    [240.0, 1.60, 3.45],
    [250.0, 1.66, 3.63],
    [260.0, 1.74, 3.92],
    [275.0, 2.13, 4.55],
    [290.0, 3.85, 5.30],
    [300.0, 5.00, 4.16],
    [310.0, 5.06, 3.55],
    [320.0, 5.09, 3.26],
    [340.0, 5.22, 3.05],
    [360.0, 6.24, 2.92],
    [380.0, 6.55, 0.89],
    [400.0, 5.57, 0.39],
    [450.0, 4.67, 0.15],
    [500.0, 4.30, 0.073],
    [550.0, 4.08, 0.041],
    [600.0, 3.94, 0.025],
    [700.0, 3.78, 0.012],
    [800.0, 3.69, 0.006],
    [1000.0, 3.57, 0.001],
], dtype=float)

# Budowa interpolatorów PCHIP (gwarantuje brak przeregulowań ujemnych dla n, k > 0)
_JC_INTERP: dict[str, tuple[PchipInterpolator, PchipInterpolator]] = {
    mat: (
        PchipInterpolator(arr[:, 0], arr[:, 1], extrapolate=False),
        PchipInterpolator(arr[:, 0], arr[:, 2], extrapolate=False),
    )
    for mat, arr in _JC_DATA_NM.items()
}
_SI_INTERP: tuple[PchipInterpolator, PchipInterpolator] = (
    PchipInterpolator(_SI_DATA_NM[:, 0], _SI_DATA_NM[:, 1], extrapolate=False),
    PchipInterpolator(_SI_DATA_NM[:, 0], _SI_DATA_NM[:, 2], extrapolate=False),
)


# ==============================================================================
# 4. FUNKCJE KONWERSJI JEDNOSTEK SPEKTRALNYCH
# ==============================================================================
def wavelength_to_omega(wavelength_m: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Konwertuje długość fali w próżni lambda [m] -> częstość kołowa omega [rad/s]."""
    wl = np.asarray(wavelength_m, dtype=float)
    res = 2.0 * np.pi * C_LIGHT / wl
    return float(res) if np.ndim(wavelength_m) == 0 else res


def omega_to_wavelength(omega: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Konwertuje częstość kołową omega [rad/s] -> długość fali w próżni lambda [m]."""
    om = np.asarray(omega, dtype=float)
    res = 2.0 * np.pi * C_LIGHT / om
    return float(res) if np.ndim(omega) == 0 else res


def energy_eV_to_omega(energy_eV: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Konwertuje energię fotonu hbar*omega [eV] -> częstość kołową omega [rad/s]."""
    e = np.asarray(energy_eV, dtype=float)
    res = e / HBAR_EV
    return float(res) if np.ndim(energy_eV) == 0 else res


def omega_to_energy_eV(omega: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Konwertuje częstość kołową omega [rad/s] -> energię fotonu hbar*omega [eV]."""
    om = np.asarray(omega, dtype=float)
    res = om * HBAR_EV
    return float(res) if np.ndim(omega) == 0 else res


def wavelength_to_k0(wavelength_m: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Zwraca liczbę falową w próżni k0 = 2*pi/lambda [1/m]."""
    wl = np.asarray(wavelength_m, dtype=float)
    res = 2.0 * np.pi / wl
    return float(res) if np.ndim(wavelength_m) == 0 else res


# ==============================================================================
# 5. PARAMETRY POJEDYNCZEJ NANOSFERY I FUNKCJA DIELEKTRYCZNA METALU
# ==============================================================================
def get_material_params(material: str) -> dict[str, object]:
    """Zwraca słownik stałych materiałowych dla Au, Ag lub Cu."""
    if material not in MATERIAL_PARAMS:
        raise ValueError(
            f"Nieznany materiał '{material}'. Obsługiwane: {list(MATERIAL_PARAMS.keys())}."
        )
    return MATERIAL_PARAMS[material]


def damping_rate_drude(
    material: str,
    radius_m: Optional[Union[float, np.ndarray]] = None,
    C_surface: Optional[float] = None,
) -> Union[float, np.ndarray]:
    """
    Zwraca częstość zderzeń Drudego gamma(a) [rad/s] z poprawką rozmiarową:
        gamma(a) = v_F / lambda_B + C * v_F / a  (= 2 / tau_0).

    Uwaga na zgodność 1:1 z notatnikiem CDA:
      W modelu CDA: inv_tau_0 = v_F/(2*lambda_B) + C*v_F/(2*a),
      natomiast w funkcji dielektrycznej Drudego: gamma = 2 * inv_tau_0.
    """
    mat = get_material_params(material)
    v_F = float(mat["v_F"])
    lambda_B = float(mat["lambda_B"])
    C_val = float(mat["C"]) if C_surface is None else float(C_surface)

    gamma_bulk = v_F / lambda_B
    if radius_m is None or (np.ndim(radius_m) == 0 and np.isinf(radius_m)):
        return float(gamma_bulk)

    a_arr = np.asarray(radius_m, dtype=float)
    if np.any(a_arr <= 0.0):
        raise ValueError("Promień nanosfery radius_m musi być ściśle dodatni.")
    gamma_surf = np.where(np.isinf(a_arr), 0.0, (C_val * v_F) / a_arr)
    res = gamma_bulk + gamma_surf
    return float(res) if np.ndim(radius_m) == 0 else res


def get_single_sphere_cda_params(
    radius_m: float,
    material: str = "Au",
    eps_env: float = 1.0,
) -> tuple[float, float, float]:
    """
    Zwraca parametry pojedynczej nanosfery identycznie z funkcją `get_single_sphere_params`
    z notatnika CDA (`praca_inzynierska_plazmonika.ipynb`):
      - omega_1   = omega_p / sqrt(3 * eps_env)  [rad/s]
      - v         = c / sqrt(eps_env)            [m/s]
      - inv_tau_0 = gamma(a) / 2                 [1/s]
    """
    mat = get_material_params(material)
    omega_p = float(mat["omega_p_eV"]) / HBAR_EV
    omega_1 = omega_p / np.sqrt(3.0 * eps_env)
    v = C_LIGHT / np.sqrt(eps_env)
    inv_tau_0 = 0.5 * float(damping_rate_drude(material, radius_m))
    return float(omega_1), float(v), float(inv_tau_0)


def frohlich_resonance_omega(
    material: str = "Au",
    eps_env: float = 1.0,
    model: MaterialModel = "rpa_drude",
    radius_m: Optional[float] = 15.0e-9,
) -> float:
    """
    Zwraca kwazistatyczną częstość rezonansu dipolowego Fröhlicha (Re[eps_m(omega)] = -2*eps_env):
      - Dla `rpa_drude` (eps_inf = 1): omega_F = omega_p / sqrt(1 + 2*eps_env).
        Uwaga: w powietrzu (eps_env = 1) dokładnie 1 + 2*eps_env = 3*eps_env = 3,
        więc rezonans Fröhlicha pokrywa się 1:1 z omega_1 z modelu RPA Jacaka!
      - Dla `johnson_christy`: wyszukiwanie pierwiastka Re[eps_m(lambda)] + 2*eps_env = 0
        w zakresie widzialnym/UV.
    """
    if model == "rpa_drude":
        mat = get_material_params(material)
        omega_p = float(mat["omega_p_eV"]) / HBAR_EV
        return float(omega_p / np.sqrt(1.0 + 2.0 * eps_env))

    if model == "johnson_christy":
        wl_grid_nm = np.linspace(250.0, 900.0, 2000)
        om_grid = wavelength_to_omega(wl_grid_nm * 1e-9)
        eps_grid = epsilon_metal(
            om_grid,
            material=material,
            radius_m=radius_m,
            model="johnson_christy",
        )
        # Szukamy minimalnego |eps_m + 2*eps_env| po czerwonej stronie przejścia międzypasmowego
        idx = int(np.argmin(np.abs(eps_grid.real + 2.0 * eps_env)))
        return float(om_grid[idx])

    raise ValueError(f"Nieznany model materiałowy: '{model}'.")


def epsilon_rpa_drude(
    omega: Union[float, np.ndarray],
    material: str = "Au",
    radius_m: Optional[float] = 15.0e-9,
    C_surface: Optional[float] = None,
) -> Union[complex, np.ndarray]:
    """
    Zespolona przenikalność względna metalu w trybie `rpa_drude` (identyczna z CDA):
        eps_m(omega, a) = 1 - omega_p^2 / (omega^2 + i * gamma(a) * omega)
    W konwencji exp(-i*omega*t) zachodzi Im(eps_m) > 0 dla wszystkich omega > 0.
    """
    mat = get_material_params(material)
    omega_p = float(mat["omega_p_eV"]) / HBAR_EV
    gamma = float(damping_rate_drude(material, radius_m, C_surface=C_surface))
    om = np.asarray(omega, dtype=float)
    if np.any(om <= 0.0):
        raise ValueError("Częstość kołowa omega musi być ściśle dodatnia.")
    eps = 1.0 - (omega_p**2) / (om**2 + 1j * gamma * om)
    return complex(eps) if np.ndim(omega) == 0 else eps


def epsilon_johnson_christy(
    omega: Union[float, np.ndarray],
    material: str = "Au",
    radius_m: Optional[float] = None,
    apply_size_correction: bool = True,
    C_surface: Optional[float] = None,
) -> Union[complex, np.ndarray]:
    """
    Zespolona przenikalność względna metalu z tablicowych danych Johnsona i Christy'ego (1972)
    z opcjonalną poprawką powierzchniową Kreibiga–Vollmera:
        eps(omega, a) = eps_JC(omega)
                        + omega_p^2 / (omega^2 + i*gamma_b*omega)
                        - omega_p^2 / (omega^2 + i*(gamma_b + Delta_gamma_surf(a))*omega)

    Obsługiwany zakres długości fal: ~190–1200 nm.
    W konwencji exp(-i*omega*t) zachodzi ściśle Im(eps) > 0.
    """
    if material not in _JC_INTERP:
        raise ValueError(
            f"Brak danych Johnson-Christy dla '{material}'. Dostępne: {list(_JC_INTERP.keys())}."
        )
    om = np.asarray(omega, dtype=float)
    if np.any(om <= 0.0):
        raise ValueError("Częstość kołowa omega musi być ściśle dodatnia.")
    wl_nm = omega_to_wavelength(om) * 1e9

    arr = _JC_DATA_NM[material]
    wl_min, wl_max = float(arr[0, 0]), float(arr[-1, 0])
    if np.any((wl_nm < wl_min) | (wl_nm > wl_max)):
        raise ValueError(
            f"Długość fali poza zakresem danych Johnson-Christy dla {material}: "
            f"[{wl_min:.1f}, {wl_max:.1f}] nm."
        )

    n_interp, k_interp = _JC_INTERP[material]
    n_val = n_interp(wl_nm)
    k_val = k_interp(wl_nm)
    eps_jc = (n_val + 1j * k_val) ** 2

    if apply_size_correction and radius_m is not None and not np.isinf(radius_m):
        mat = get_material_params(material)
        omega_p = float(mat["omega_p_eV"]) / HBAR_EV
        gamma_b = float(damping_rate_drude(material, radius_m=None))
        gamma_tot = float(damping_rate_drude(material, radius_m=radius_m, C_surface=C_surface))
        delta_eps = (omega_p**2) / (om**2 + 1j * gamma_b * om) - (omega_p**2) / (
            om**2 + 1j * gamma_tot * om
        )
        eps_jc = eps_jc + delta_eps

    return complex(eps_jc) if np.ndim(omega) == 0 else eps_jc


def epsilon_metal(
    omega: Union[float, np.ndarray],
    material: str = "Au",
    radius_m: Optional[float] = 15.0e-9,
    model: MaterialModel = "rpa_drude",
    apply_size_correction: bool = True,
    C_surface: Optional[float] = None,
) -> Union[complex, np.ndarray]:
    """
    Ujednolicony interfejs funkcji dielektrycznej metalu eps_m(omega, a).

    Parametry
    ---------
    omega : float lub ndarray
        Częstość kołowa [rad/s].
    material : {'Au', 'Ag', 'Cu'}
        Nazwa metalu.
    radius_m : float lub None
        Promień nanosfery [m] do obliczenia poprawki powierzchniowej C*v_F/a.
    model : {'rpa_drude', 'johnson_christy'}
        Model materiałowy (domyślnie 'rpa_drude' do weryfikacji 1:1 z CDA).
    apply_size_correction : bool
        Dla 'johnson_christy': czy dodać poprawkę Kreibiga–Vollmera dla skończonego a.
    C_surface : float lub None
        Nadpisanie stałej rozpraszania powierzchniowego C (domyślnie C=1.0 z CDA).
    """
    if model == "rpa_drude":
        return epsilon_rpa_drude(
            omega=omega,
            material=material,
            radius_m=radius_m if apply_size_correction else None,
            C_surface=C_surface,
        )
    if model == "johnson_christy":
        return epsilon_johnson_christy(
            omega=omega,
            material=material,
            radius_m=radius_m,
            apply_size_correction=apply_size_correction,
            C_surface=C_surface,
        )
    raise ValueError(f"Nieznany model materiałowy '{model}'. Użyj 'rpa_drude' lub 'johnson_christy'.")


def epsilon_silicon(wavelength_m: Union[float, np.ndarray]) -> Union[complex, np.ndarray]:
    """
    Zespolona przenikalność względna krystalicznego krzemu c-Si (Aspnes & Studna 1983 / Green 2008)
    w zakresie 220–1000 nm, z konwencją Im(eps_Si) > 0 (exp(-i*omega*t)).
    """
    wl_nm = np.asarray(wavelength_m, dtype=float) * 1e9
    wl_min, wl_max = float(_SI_DATA_NM[0, 0]), float(_SI_DATA_NM[-1, 0])
    if np.any((wl_nm < wl_min) | (wl_nm > wl_max)):
        raise ValueError(f"Długość fali poza zakresem danych c-Si: [{wl_min:.0f}, {wl_max:.0f}] nm.")
    n_val = _SI_INTERP[0](wl_nm)
    k_val = _SI_INTERP[1](wl_nm)
    eps = (n_val + 1j * k_val) ** 2
    return complex(eps) if np.ndim(wavelength_m) == 0 else eps


@dataclass(frozen=True)
class DielectricSpec:
    """Specyfikacja parametrów optycznych układu w wybranej długości fali."""

    wavelength_m: float
    material: MaterialName
    radius_m: float
    eps_bg: float = 1.0
    model: MaterialModel = "rpa_drude"
    apply_size_correction: bool = True

    @property
    def omega(self) -> float:
        return float(wavelength_to_omega(self.wavelength_m))

    @property
    def energy_eV(self) -> float:
        return float(omega_to_energy_eV(self.omega))

    @property
    def k0(self) -> float:
        return float(wavelength_to_k0(self.wavelength_m))

    @property
    def eps_metal(self) -> complex:
        return complex(
            epsilon_metal(
                self.omega,
                material=self.material,
                radius_m=self.radius_m,
                model=self.model,
                apply_size_correction=self.apply_size_correction,
            )
        )
