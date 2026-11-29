import numpy as np


def build_3d_grid(R0_fm, N=48, box_scale=3.5):
    """
    Создаёт симметричную 3D-сетку (x, y, z) в фемтометрах и маску открытых граничных условий (open BC).
    """
    L_half = float(R0_fm) * float(box_scale)
    axis = np.linspace(-L_half, L_half, int(N), dtype=np.float64)
    dx = float(axis[1] - axis[0])
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing="ij")

    # Плавная сферическая маска затухания у границ куба (open BC: поле -> 0 на границе)
    r_box = np.sqrt(X**2 + Y**2 + Z**2) / L_half
    boundary_mask = np.clip(1.0 - np.maximum(0.0, (r_box - 0.72) / 0.28) ** 2, 0.0, 1.0)

    return {
        "X": X,
        "Y": Y,
        "Z": Z,
        "dx": dx,
        "dV": dx**3,
        "L_half": L_half,
        "boundary_mask": boundary_mask,
        "alias_scale": 1.0,
    }


def _single_elliptic_torus(X, Y, Z, R_major, R_minor, sigma_fm, m_tor, n_pol, phase_offset=0.0):
    """
    Генерирует один эллиптический вихревой тор в плоскости (X, Y) вокруг оси Z.
    """
    # Масштабируем координаты для получения эллипса с полуосями R_major (по X) и R_minor (по Y)
    Xn = X / max(float(R_major), 1e-6)
    Yn = Y / max(float(R_minor), 1e-6)
    rho_norm = np.sqrt(Xn**2 + Yn**2) + 1e-12
    phi = np.arctan2(Yn, Xn)

    # Расстояние от точки до осевой линии эллипса в 3D
    x_core = float(R_major) * (Xn / rho_norm)
    y_core = float(R_minor) * (Yn / rho_norm)
    dr_plane = np.sqrt((X - x_core) ** 2 + (Y - y_core) ** 2)
    signed_radial = np.where(rho_norm >= 1.0, dr_plane, -dr_plane)

    theta = np.arctan2(Z, signed_radial)
    dist_to_core = np.sqrt(dr_plane**2 + Z**2)

    core_profile = np.exp(-0.5 * (dist_to_core / max(float(sigma_fm), 1e-3)) ** 2)
    phase = float(m_tor) * phi + float(n_pol) * theta + float(phase_offset)
    return core_profile * np.exp(1j * phase)

def init_proton_borromean_3d(grid, R0_fm, sigma_fm, m_tor=1, n_pol=1, amplitude=1.0, aspect=1.22, signs=(1, 1, 1)):
    """
    Формирует объёмный 3D-вихрь протона из трёх взаимно ортогональных сцепленных
    эллиптических торов Борромео в плоскостях (XY), (YZ) и (ZX) с заданными знаками вращения signs.
    """
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    mask = grid["boundary_mask"]

    R_base = float(R0_fm) * 0.65
    R_maj = R_base * float(aspect)
    R_min = R_base / float(aspect)
    tube_sigma = float(sigma_fm) * 0.50

    s1, s2, s3 = signs
    psi_xy = _single_elliptic_torus(X, Y, Z, R_maj, R_min, tube_sigma, s1 * m_tor, s1 * n_pol, phase_offset=0.0)
    psi_yz = _single_elliptic_torus(Y, Z, X, R_maj, R_min, tube_sigma, s2 * m_tor, s2 * n_pol, phase_offset=2.0 * np.pi / 3.0)
    psi_zx = _single_elliptic_torus(Z, X, Y, R_maj, R_min, tube_sigma, s3 * m_tor, s3 * n_pol, phase_offset=4.0 * np.pi / 3.0)

    psi = (psi_xy + psi_yz + psi_zx) * mask

    max_amp = np.max(np.abs(psi))
    if max_amp > 0:
        psi = psi / max_amp * (float(amplitude) * 0.65)

    return psi.astype(np.complex128)



def init_hopf_vortex_3d(grid, R0_fm, sigma_fm, m_tor, n_pol, amplitude=1.0):
    """
    Формирует начальное комплексное 3D-поле тороидально-полоидального вихря Хопфа (m_tor, n_pol).
    Если m_tor < 0, автоматически строит трёхосевой 3D-вихрь протона Борромео с (abs(m_tor), n_pol).
    """


    m_int = int(m_tor)
    if m_int < 0:

        sign_map = {
            -101: (1, 1, 1),    # ppp (S = 3/2, Delta++)
            -102: (1, 1, -1),   # ppm (S = 1/2, Proton uud)
            -103: (1, -1, 1),   # pmp (S = 1/2, Proton udu)
            -104: (-1, 1, 1),   # mpp (S = 1/2, Proton duu)
            -105: (1, -1, -1),  # pmm (S = 1/2, Neutron udd)
            -106: (-1, 1, -1),  # mpm (S = 1/2, Neutron dud)
            -107: (-1, -1, 1),  # mmp (S = 1/2, Neutron ddu)
            -108: (-1, -1, -1), # mmm (S = 3/2, Anti-Delta)
        }

        signs = sign_map.get(m_int, (1, 1, 1))
        base_m = 1 if m_int in sign_map else abs(m_int)
        return init_proton_borromean_3d(
            grid, R0_fm, sigma_fm, m_tor=base_m, n_pol=int(n_pol), amplitude=amplitude, signs=signs
        )

    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    mask = grid["boundary_mask"]

    # Тороидальные координаты в 3D
    rho = np.sqrt(X**2 + Y**2) + 1e-12
    phi = np.arctan2(Y, X)                          # Тороидальный угол [ -pi, pi ]
    theta = np.arctan2(Z, rho - R0_fm)              # Полоидальный угол вокруг осевой линии тора

    # Расстояние от каждой точки 3D-пространства до осевой окружности тора радиуса R0_fm
    dist_to_core = np.sqrt((rho - R0_fm) ** 2 + Z**2)

    # Поперечный профиль амплитуды силовой трубки (исчезает на оси при m_tor*n_pol > 0)
    core_profile = np.exp(-0.5 * (dist_to_core / max(sigma_fm, 1e-3)) ** 2)
    alias_scale = max(1.0, max(abs(float(m_tor)), abs(float(n_pol))) / 4.0)
    grid["alias_scale"] = float(alias_scale)

    # Топологическая 3D-фаза узла Хопфа: m_tor обходов по большому кольцу + n_pol по малому
    phase = float(m_tor) * phi + float(n_pol) * theta

    psi = float(amplitude) * core_profile * np.exp(1j * phase) * mask

    # Нормировка по максимуму амплитуды
    max_amp = np.max(np.abs(psi))
    if max_amp > 0:
        psi = psi / max_amp * float(amplitude)

    return psi.astype(np.complex128)


def init_noise_field_3d(grid, noise_amp=1e-3, seed=42):
    """
    Генерирует слабое шумовое поле вокруг psi = 0 для теста №1 (проверка устойчивости релаксации).
    """
    rng = np.random.default_rng(seed)
    shape = grid["X"].shape
    real_part = rng.normal(0.0, noise_amp, size=shape)
    imag_part = rng.normal(0.0, noise_amp, size=shape)
    psi = (real_part + 1j * imag_part) * grid["boundary_mask"]
    return psi.astype(np.complex128)
