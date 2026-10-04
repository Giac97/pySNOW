import numpy as np

import math
def ck_shell_size(h: int, k: int) -> int:
    """_summary_

    Args:
        h (int): _description_
        k (int): _description_

    Returns:
        int: _description_
    """
    T = h * h + k * k + h * k
    return 1 if T == 0 else 10 * T + 2


def ck_shell_radius(d: float, h: int, k: int) -> float:
    """Computes the radius of an icosahedral cluster built according to the Caspar-Klug construction
    given the indices h, k and the atomic diameter.

    Args:
        d (float): Atomic diameter in Angstrom
        h (int): Index h
        k (int): Index k

    Returns:
        float: the radius of the CK icosahedral cluster given h, k
    """
    T = h * h + k * k + h * k
    return np.sin(np.pi / 5.0) * d * np.sqrt(T)


def ck_shell_builder(d: float, h: int, k: int) -> np.ndarray:
    """Builds an icosahedral shell following the Caspar Klug construction for given indices h and k and atomic diameter in Angstrom

    Parameters
    ----------
    d : float
        _description_
    h : int
        _description_
    k : int
        _description_

    Returns
    -------
    np.ndarray
        _description_
    """

    n_atoms_shell = ck_shell_size(h, k)
    x_ico = np.zeros(n_atoms_shell)
    y_ico = np.zeros(n_atoms_shell)
    z_ico = np.zeros(n_atoms_shell)
    theta_vertex = np.zeros(12)
    phi_vertex = np.zeros(12)

    T = h * h + k * k + h * k
    l = d * np.sqrt(T)  # distance between adjacent verteces, ie vbertex length
    r_ico = l * np.sin(2 * np.pi / 5)  # distance between vertex and center
    cos_gamma = (2 * h + k) / (2 * np.sqrt(T))  # cos of chiral angle
    sin_gamma = (np.sqrt(3) * k) / (2 * np.sqrt(T))  # sin of chiral angle

    # below the spherical coordinates of the verteces are computed

    theta_vertex[0] = np.pi / 2
    phi_vertex[0] = 0

    for i in range(1, 6):
        theta_vertex[i] = np.arctan(0.5)
        phi_vertex[i] = 2 * np.pi * (i - 1) / 5.0

    for i in range(6, 12):
        theta_vertex[i] = -np.arctan(0.5)
        phi_vertex[i] = 2 * np.pi * (i - 1) / 5.0 + np.pi / 5.0

    theta_vertex[11] = -np.pi / 2
    phi_vertex[11] = 0

    # below coords are transformed into cartesian

    for i in range(12):
        x_ico[i] = r_ico * np.cos(theta_vertex[i]) * np.cos(phi_vertex[i])
        y_ico[i] = r_ico * np.cos(theta_vertex[i]) * np.sin(phi_vertex[i])
        z_ico[i] = r_ico * np.sin(theta_vertex[i])

    # facets
    i_facet = np.array(
        [
            [1, 2, 0],
            [2, 3, 0],
            [3, 4, 0],
            [4, 5, 0],
            [5, 1, 0],
            [6, 10, 11],
            [10, 9, 11],
            [9, 8, 11],
            [8, 7, 11],
            [7, 6, 11],
            [1, 6, 2],
            [2, 7, 3],
            [3, 8, 4],
            [4, 9, 5],
            [5, 10, 1],
            [6, 7, 2],
            [7, 8, 3],
            [8, 9, 4],
            [9, 10, 5],
            [10, 6, 1],
        ],
        dtype=int,
    )

    i_atom = 12

    for i in range(10):
        i_v1 = i_facet[i, 0]
        i_v2 = i_facet[i, 1]
        i_v3 = i_facet[i, 2]

        x_a1 = (x_ico[i_v2] - x_ico[i_v1]) / l
        y_a1 = (y_ico[i_v2] - y_ico[i_v1]) / l
        z_a1 = (z_ico[i_v2] - z_ico[i_v1]) / l

        x_a2 = (x_ico[i_v3] - x_ico[i_v1]) / l
        y_a2 = (y_ico[i_v3] - y_ico[i_v1]) / l
        z_a2 = (z_ico[i_v3] - z_ico[i_v1]) / l

        for i1 in range(-k, h + 1):
            for i2 in range(h + k + 1):
                if (
                    (i1 == 0 and i2 == 0)
                    or (i1 == h and i2 == k)
                    or (i1 == -k and i2 == h + k)
                ):
                    continue
                if (
                    k * i1 - h * i2 <= 0
                    and (h + k) * i1 + k * i2 >= 0
                    and h * i1 + (h + k) * i2 < T
                ):

                    alpha_1 = i1 * cos_gamma + (
                        i1 + 2 * i2
                    ) * sin_gamma / np.sqrt(3)
                    alpha_2 = i2 * cos_gamma - (
                        2 * i1 + i2
                    ) * sin_gamma / np.sqrt(3)
                    alpha_1 *= d
                    alpha_2 *= d

                    x_ico[i_atom] = (
                        x_ico[i_v1] + alpha_1 * x_a1 + alpha_2 * x_a2
                    )
                    y_ico[i_atom] = (
                        y_ico[i_v1] + alpha_1 * y_a1 + alpha_2 * y_a2
                    )
                    z_ico[i_atom] = (
                        z_ico[i_v1] + alpha_1 * z_a1 + alpha_2 * z_a2
                    )

                    i_atom += 1

    for i in range(10, 20):
        i_v1 = i_facet[i, 0]
        i_v2 = i_facet[i, 1]
        i_v3 = i_facet[i, 2]

        x_a1 = (x_ico[i_v2] - x_ico[i_v1]) / l
        y_a1 = (y_ico[i_v2] - y_ico[i_v1]) / l
        z_a1 = (z_ico[i_v2] - z_ico[i_v1]) / l

        x_a2 = (x_ico[i_v3] - x_ico[i_v1]) / l
        y_a2 = (y_ico[i_v3] - y_ico[i_v1]) / l
        z_a2 = (z_ico[i_v3] - z_ico[i_v1]) / l

        for i1 in range(-k, h + 1):
            for i2 in range(h + k + 1):
                if (
                    (i1 == 0 and i2 == 0)
                    or (i1 == h and i2 == k)
                    or (i1 == -k and i2 == h + k)
                ):
                    continue
                if (
                    k * i1 - h * i2 < 0
                    and (h + k) * i1 + k * i2 > 0
                    and h * i1 + (h + k) * i2 <= T
                ):

                    alpha_1 = i1 * cos_gamma + (
                        i1 + 2 * i2
                    ) * sin_gamma / np.sqrt(3)
                    alpha_2 = i2 * cos_gamma - (
                        2 * i1 + i2
                    ) * sin_gamma / np.sqrt(3)
                    alpha_1 *= d
                    alpha_2 *= d

                    x_ico[i_atom] = (
                        x_ico[i_v1] + alpha_1 * x_a1 + alpha_2 * x_a2
                    )
                    y_ico[i_atom] = (
                        y_ico[i_v1] + alpha_1 * y_a1 + alpha_2 * y_a2
                    )
                    z_ico[i_atom] = (
                        z_ico[i_v1] + alpha_1 * z_a1 + alpha_2 * z_a2
                    )

                    i_atom += 1
    return x_ico, y_ico, z_ico


def am_shell_size(n: int, m: int) -> int:
    """_summary_

    Args:
        n (float): _description_
        m (float): _description_

    Returns:
        int: _description_
    """
    return 10*(n*n+3*m*m+3*n*m+n+3*m+1)+2


def am_shell_radius(d: float, n: int, m: int) -> float:
    return d * np.sin(2 * np.pi / 5) * (n - 1 + np.sqrt(3) * (m + 1))


import numpy as np

def am_shell_builder(d: float, n: int, m: int):
    """Generates an anti-Mackay shell with indices n, m, requires the computation of the number of atoms per shell

    Args:
        d (float): Distance parameter
        n (int): Shell parameter n
        m (int): Shell parameter m

    Returns:
        tuple: (x_ico, y_ico, z_ico) coordinates of atoms
    """
    n_atoms_shell = am_shell_size(n, m)

    theta_vertex = np.zeros(12)
    phi_vertex = np.zeros(12)

    l = d * (n - 1 + np.sqrt(3) * (m + 1))  # icosahedral edge
    r_ico = l * np.sin(2 * np.pi / 5)       # distance from center to vertex

    x_ico = np.zeros(n_atoms_shell)
    y_ico = np.zeros(n_atoms_shell)
    z_ico = np.zeros(n_atoms_shell)

    # --- Icosahedron vertices (spherical coordinates) ---
    theta_vertex[0] = np.pi / 2
    phi_vertex[0] = 0

    for i in range(1, 6):
        theta_vertex[i] = np.arctan(0.5)
        phi_vertex[i] = 2 * np.pi * (i - 1) / 5

    for i in range(6, 12):
        theta_vertex[i] = -np.arctan(0.5)
        phi_vertex[i] = 2 * np.pi * (i - 1) / 5 + np.pi / 5

    theta_vertex[11] = -np.pi / 2
    phi_vertex[11] = 0

    # --- Convert to Cartesian coordinates ---
    for i in range(12):
        x_ico[i] = r_ico * np.cos(theta_vertex[i]) * np.cos(phi_vertex[i])
        y_ico[i] = r_ico * np.cos(theta_vertex[i]) * np.sin(phi_vertex[i])
        z_ico[i] = r_ico * np.sin(theta_vertex[i])

    # --- Facets ---
    i_facet = np.array([
        [1, 2, 0], [2, 3, 0], [3, 4, 0], [4, 5, 0], [5, 1, 0],
        [6, 10, 11], [10, 9, 11], [9, 8, 11], [8, 7, 11], [7, 6, 11],
        [1, 6, 2], [2, 7, 3], [3, 8, 4], [4, 9, 5], [5, 10, 1],
        [6, 7, 2], [7, 8, 3], [8, 9, 4], [9, 10, 5], [10, 6, 1]
    ])

    i_atom = 12

    # --- Loop over first 10 facets ---
    for i in range(10):
        i_v1, i_v2, i_v3 = i_facet[i]

        x_a1 = (x_ico[i_v2] - x_ico[i_v1]) / l
        y_a1 = (y_ico[i_v2] - y_ico[i_v1]) / l
        z_a1 = (z_ico[i_v2] - z_ico[i_v1]) / l

        x_a2 = (x_ico[i_v3] - x_ico[i_v1]) / l
        y_a2 = (y_ico[i_v3] - y_ico[i_v1]) / l
        z_a2 = (z_ico[i_v3] - z_ico[i_v1]) / l

        x_a3 = x_a1 * np.sqrt(3) / 3 + x_a2 * np.sqrt(3) / 3
        y_a3 = y_a1 * np.sqrt(3) / 3 + y_a2 * np.sqrt(3) / 3
        z_a3 = z_a1 * np.sqrt(3) / 3 + z_a2 * np.sqrt(3) / 3

        x_a4 = -x_a1 * np.sqrt(3) / 3 + x_a2 * 2 * np.sqrt(3) / 3
        y_a4 = -y_a1 * np.sqrt(3) / 3 + y_a2 * 2 * np.sqrt(3) / 3
        z_a4 = -z_a1 * np.sqrt(3) / 3 + z_a2 * 2 * np.sqrt(3) / 3

        x_a5 = x_a1 * 2 * np.sqrt(3) / 3 - x_a2 * np.sqrt(3) / 3
        y_a5 = y_a1 * 2 * np.sqrt(3) / 3 - y_a2 * np.sqrt(3) / 3
        z_a5 = z_a1 * 2 * np.sqrt(3) / 3 - z_a2 * np.sqrt(3) / 3

        x_a6 = x_a1 - x_a2
        y_a6 = y_a1 - y_a2
        z_a6 = z_a1 - z_a2

        # --- Central triangle ---
        for j in range(n):
            for k in range(n - j):
                x_ico[i_atom] = x_ico[i_v1] + (m + 1) * d * x_a3 + j * d * x_a2 + k * d * x_a1
                y_ico[i_atom] = y_ico[i_v1] + (m + 1) * d * y_a3 + j * d * y_a2 + k * d * y_a1
                z_ico[i_atom] = z_ico[i_v1] + (m + 1) * d * z_a3 + j * d * z_a2 + k * d * z_a1
                i_atom += 1

        # Mediane
        for j in range(1, m + 1):
            x_ico[i_atom] = x_ico[i_v1] + j * d * x_a3
            y_ico[i_atom] = y_ico[i_v1] + j * d * y_a3
            z_ico[i_atom] = z_ico[i_v1] + j * d * z_a3
            i_atom += 1

            x_ico[i_atom] = x_ico[i_v2] - j * d * x_a5
            y_ico[i_atom] = y_ico[i_v2] - j * d * y_a5
            z_ico[i_atom] = z_ico[i_v2] - j * d * z_a5
            i_atom += 1

            x_ico[i_atom] = x_ico[i_v3] - j * d * x_a4
            y_ico[i_atom] = y_ico[i_v3] - j * d * y_a4
            z_ico[i_atom] = z_ico[i_v3] - j * d * z_a4
            i_atom += 1

        # Faccette 100
        for j in range(n):
            for k in range(1, (m + 1) // 2 + 1):
                x_ico[i_atom] = x_ico[i_v1] + (m + 1) * d * x_a3 + j * d * x_a1 - k * d * x_a4
                y_ico[i_atom] = y_ico[i_v1] + (m + 1) * d * y_a3 + j * d * y_a1 - k * d * y_a4
                z_ico[i_atom] = z_ico[i_v1] + (m + 1) * d * z_a3 + j * d * z_a1 - k * d * z_a4
                i_atom += 1

                x_ico[i_atom] = x_ico[i_v2] - (m + 1) * d * x_a5 - j * d * x_a6 + k * d * x_a3
                y_ico[i_atom] = y_ico[i_v2] - (m + 1) * d * y_a5 - j * d * y_a6 + k * d * y_a3
                z_ico[i_atom] = z_ico[i_v2] - (m + 1) * d * z_a5 - j * d * z_a6 + k * d * z_a3
                i_atom += 1

        for j in range(n):
            for k in range(1, (m + 1) // 2):
                x_ico[i_atom] = x_ico[i_v3] - (m + 1) * d * x_a4 - j * d * x_a2 - k * d * x_a5
                y_ico[i_atom] = y_ico[i_v3] - (m + 1) * d * y_a4 - j * d * y_a2 - k * d * y_a5
                z_ico[i_atom] = z_ico[i_v3] - (m + 1) * d * z_a4 - j * d * z_a2 - k * d * z_a5
                i_atom += 1

        # Dalla mediana alle faccette 100
        for j in range(m):
            for k in range(1, m):
                if j  + 2 * k  < (m + 1) :
                    x_ico[i_atom] = x_ico[i_v1] + j * d * x_a3 + k * np.sqrt(3) * d * x_a1
                    y_ico[i_atom] = y_ico[i_v1] + j * d * y_a3 + k * np.sqrt(3) * d * y_a1
                    z_ico[i_atom] = z_ico[i_v1] + j * d * z_a3 + k * np.sqrt(3) * d * z_a1
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v2] - j * d * x_a5 - k * np.sqrt(3) * d * x_a1
                    y_ico[i_atom] = y_ico[i_v2] - j * d * y_a5 - k * np.sqrt(3) * d * y_a1
                    z_ico[i_atom] = z_ico[i_v2] - j * d * z_a5 - k * np.sqrt(3) * d * z_a1
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v2] - j * d * x_a5 - k * np.sqrt(3) * d * x_a6
                    y_ico[i_atom] = y_ico[i_v2] - j * d * y_a5 - k * np.sqrt(3) * d * y_a6
                    z_ico[i_atom] = z_ico[i_v2] - j * d * z_a5 - k * np.sqrt(3) * d * z_a6
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v3] - j * d * x_a4 + k * np.sqrt(3) * d * x_a6
                    y_ico[i_atom] = y_ico[i_v3] - j * d * y_a4 + k * np.sqrt(3) * d * y_a6
                    z_ico[i_atom] = z_ico[i_v3] - j * d * z_a4 + k * np.sqrt(3) * d * z_a6
                    i_atom += 1

        for j in range(1, m):
            for k in range(1, m):
                if (m == n):
                    cond = j  + 2 * k  <= (m + 1)
                else:
                    cond = j  + 2 * k  < (m + 1)
                if cond:
                    x_ico[i_atom] = x_ico[i_v3] - j * d * x_a4 - k * np.sqrt(3) * d * x_a2
                    y_ico[i_atom] = y_ico[i_v3] - j * d * y_a4 - k * np.sqrt(3) * d * y_a2
                    z_ico[i_atom] = z_ico[i_v3] - j * d * z_a4 - k * np.sqrt(3) * d * z_a2
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v1] + j * d * x_a3 + k * np.sqrt(3) * d * x_a2
                    y_ico[i_atom] = y_ico[i_v1] + j * d * y_a3 + k * np.sqrt(3) * d * y_a2
                    z_ico[i_atom] = z_ico[i_v1] + j * d * z_a3 + k * np.sqrt(3) * d * z_a2
                    i_atom += 1

    # --- Loop over second 10 facets (10-19) ---
    for i in range(10, 20):
        i_v1, i_v2, i_v3 = i_facet[i]

        x_a1 = (x_ico[i_v2] - x_ico[i_v1]) / l
        y_a1 = (y_ico[i_v2] - y_ico[i_v1]) / l
        z_a1 = (z_ico[i_v2] - z_ico[i_v1]) / l

        x_a2 = (x_ico[i_v3] - x_ico[i_v1]) / l
        y_a2 = (y_ico[i_v3] - y_ico[i_v1]) / l
        z_a2 = (z_ico[i_v3] - z_ico[i_v1]) / l

        x_a3 = x_a1 * np.sqrt(3) / 3 + x_a2 * np.sqrt(3) / 3
        y_a3 = y_a1 * np.sqrt(3) / 3 + y_a2 * np.sqrt(3) / 3
        z_a3 = z_a1 * np.sqrt(3) / 3 + z_a2 * np.sqrt(3) / 3

        x_a4 = -x_a1 * np.sqrt(3) / 3 + x_a2 * 2 * np.sqrt(3) / 3
        y_a4 = -y_a1 * np.sqrt(3) / 3 + y_a2 * 2 * np.sqrt(3) / 3
        z_a4 = -z_a1 * np.sqrt(3) / 3 + z_a2 * 2 * np.sqrt(3) / 3

        x_a5 = x_a1 * 2 * np.sqrt(3) / 3 - x_a2 * np.sqrt(3) / 3
        y_a5 = y_a1 * 2 * np.sqrt(3) / 3 - y_a2 * np.sqrt(3) / 3
        z_a5 = z_a1 * 2 * np.sqrt(3) / 3 - z_a2 * np.sqrt(3) / 3

        x_a6 = x_a1 - x_a2
        y_a6 = y_a1 - y_a2
        z_a6 = z_a1 - z_a2

        # Triangolo centrale
        for j in range(n):
            for k in range(n - j):
                x_ico[i_atom] = x_ico[i_v1] + (m + 1) * d * x_a3 + j * d * x_a2 + k * d * x_a1
                y_ico[i_atom] = y_ico[i_v1] + (m + 1) * d * y_a3 + j * d * y_a2 + k * d * y_a1
                z_ico[i_atom] = z_ico[i_v1] + (m + 1) * d * z_a3 + j * d * z_a2 + k * d * z_a1
                i_atom += 1

        # Mediane
        for j in range(1, m + 1):
            x_ico[i_atom] = x_ico[i_v1] + j * d * x_a3
            y_ico[i_atom] = y_ico[i_v1] + j * d * y_a3
            z_ico[i_atom] = z_ico[i_v1] + j * d * z_a3
            i_atom += 1

            x_ico[i_atom] = x_ico[i_v2] - j * d * x_a5
            y_ico[i_atom] = y_ico[i_v2] - j * d * y_a5
            z_ico[i_atom] = z_ico[i_v2] - j * d * z_a5
            i_atom += 1

            x_ico[i_atom] = x_ico[i_v3] - j * d * x_a4
            y_ico[i_atom] = y_ico[i_v3] - j * d * y_a4
            z_ico[i_atom] = z_ico[i_v3] - j * d * z_a4
            i_atom += 1

        # Faccette 100
        for j in range(n):
            for k in range(1, (m + 1) // 2 + 1):
                x_ico[i_atom] = x_ico[i_v2] - (m + 1) * d * x_a5 - j * d * x_a6 + k * d * x_a3
                y_ico[i_atom] = y_ico[i_v2] - (m + 1) * d * y_a5 - j * d * y_a6 + k * d * y_a3
                z_ico[i_atom] = z_ico[i_v2] - (m + 1) * d * z_a5 - j * d * z_a6 + k * d * z_a3
                i_atom += 1

        for j in range(n):
            for k in range(1, (m + 1) // 2):
                x_ico[i_atom] = x_ico[i_v1] + (m + 1) * d * x_a3 + j * d * x_a1 - k * d * x_a4
                y_ico[i_atom] = y_ico[i_v1] + (m + 1) * d * y_a3 + j * d * y_a1 - k * d * y_a4
                z_ico[i_atom] = z_ico[i_v1] + (m + 1) * d * z_a3 + j * d * z_a1 - k * d * z_a4
                i_atom += 1

                x_ico[i_atom] = x_ico[i_v3] - (m + 1) * d * x_a4 - j * d * x_a2 - k * d * x_a5
                y_ico[i_atom] = y_ico[i_v3] - (m + 1) * d * y_a4 - j * d * y_a2 - k * d * y_a5
                z_ico[i_atom] = z_ico[i_v3] - (m + 1) * d * z_a4 - j * d * z_a2 - k * d * z_a5
                i_atom += 1

        # Dalla mediana alle faccette 100
        for j in range(m):
            for k in range(1, m):
                
                if j  + 2 * k  < (m + 1) :
                    x_ico[i_atom] = x_ico[i_v2] - j * d * x_a5 - k * np.sqrt(3) * d * x_a6
                    y_ico[i_atom] = y_ico[i_v2] - j * d * y_a5 - k * np.sqrt(3) * d * y_a6
                    z_ico[i_atom] = z_ico[i_v2] - j * d * z_a5 - k * np.sqrt(3) * d * z_a6
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v3] - j * d * x_a4 + k * np.sqrt(3) * d * x_a6
                    y_ico[i_atom] = y_ico[i_v3] - j * d * y_a4 + k * np.sqrt(3) * d * y_a6
                    z_ico[i_atom] = z_ico[i_v3] - j * d * z_a4 + k * np.sqrt(3) * d * z_a6
                    i_atom += 1

        for j in range(1, m):
            for k in range(1, m):
                if (m == n):
                    cond = j  + 2 * k  <= (m + 1)
                else:
                    cond = j  + 2 * k  < (m + 1)
                if cond:
                    x_ico[i_atom] = x_ico[i_v1] + j * d * x_a3 + k * np.sqrt(3) * d * x_a1
                    y_ico[i_atom] = y_ico[i_v1] + j * d * y_a3 + k * np.sqrt(3) * d * y_a1
                    z_ico[i_atom] = z_ico[i_v1] + j * d * z_a3 + k * np.sqrt(3) * d * z_a1
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v2] - j * d * x_a5 - k * np.sqrt(3) * d * x_a1
                    y_ico[i_atom] = y_ico[i_v2] - j * d * y_a5 - k * np.sqrt(3) * d * y_a1
                    z_ico[i_atom] = z_ico[i_v2] - j * d * z_a5 - k * np.sqrt(3) * d * z_a1
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v3] - j * d * x_a4 - k * np.sqrt(3) * d * x_a2
                    y_ico[i_atom] = y_ico[i_v3] - j * d * y_a4 - k * np.sqrt(3) * d * y_a2
                    z_ico[i_atom] = z_ico[i_v3] - j * d * z_a4 - k * np.sqrt(3) * d * z_a2
                    i_atom += 1

                    x_ico[i_atom] = x_ico[i_v1] + j * d * x_a3 + k * np.sqrt(3) * d * x_a2
                    y_ico[i_atom] = y_ico[i_v1] + j * d * y_a3 + k * np.sqrt(3) * d * y_a2
                    z_ico[i_atom] = z_ico[i_v1] + j * d * z_a3 + k * np.sqrt(3) * d * z_a2
                    i_atom += 1

    return x_ico, y_ico, z_ico




def am_index_n(h: int, k: int) -> int:
    if k >= h:
        return k - h + 1
    else:
        return h - k + 1


def am_index_m(h: int, k: int) -> int:
    if k >= h:
        return h - 1
    else:
        return k - 1


def blank_spaces(x: float) -> str:
    if 0 <= x < 10:
        return "      "
    elif x > 10:
        return "     "
    elif -10 < x < 0:
        return "     "
    else:
        return "    "
