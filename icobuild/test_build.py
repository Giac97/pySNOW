import numpy as np
from ase import Atoms
from ase.io import write

        

from icobuild import (
    am_index_m,
    am_index_n,
    am_shell_builder,
    am_shell_radius,
    am_shell_size,
    ck_shell_builder,
    ck_shell_radius,
    ck_shell_size,
)


def main():
    # --- Read parameters ---
    try:
        with open("icosahedron_parameters.in", "r") as f:
            lines = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(
            "\n❌ File icosahedron_parameters.in not found in the directory.\n"
        )
        return

    n = len(lines)
    h = np.zeros(n, dtype=int)
    k = np.zeros(n, dtype=int)
    d = np.zeros(n, dtype=float)
    el = [""] * n
    type_ = [""] * n

    for i, line in enumerate(lines):
        parts = line.split()
        h[i], k[i] = int(parts[0]), int(parts[1])
        d[i] = float(parts[2])
        el[i] = parts[3]
        type_[i] = parts[4].lower()

    # --- Check radii ordering ---
    r_prev = None
    for i in range(n):
        if type_[i] == "ck":
            r_cur = ck_shell_radius(d[i], h[i], k[i])
        elif type_[i] == "am":
            am_n, am_m = am_index_n(h[i], k[i]), am_index_m(h[i], k[i])
            if am_m < 0:
                print(
                    f"\n❌ Error: Layer {i+1} invalid (anti-Mackay shells require non-zero h,k)\n"
                )
                return
            r_cur = am_shell_radius(d[i], am_n, am_m)
        else:
            print(f"\n❌ Error: Layer {i+1} has invalid type '{type_[i]}'\n")
            return

        if r_prev is not None and r_cur <= r_prev + 1e-8:
            print(
                f"\n❌ Error: Radius of layer {i+1} ({r_cur:.3f} Å) "
                f"is not larger than layer {i} ({r_prev:.3f} Å)\n"
            )
            return
        r_prev = r_cur

    # --- Count total atoms ---
    N = 0
    for i in range(n):
        if h[i] == 0 and k[i] == 0:
            N += 1
        elif type_[i] == "ck":
            N += ck_shell_size(h[i], k[i])
        else:
            am_n, am_m = am_index_n(h[i], k[i]), am_index_m(h[i], k[i])
            N += am_shell_size(am_n, am_m)

    coords = np.zeros((N, 3))
    els = []
    atom_index = 0

    # --- Build cluster ---
    print("\n✨ Building Icosahedron ✨\n")
    for i in range(n):
        if h[i] == 0 and k[i] == 0:
            # Central atom
            coords[atom_index] = [0.0, 0.0, 0.0]
            els.append(el[i])
            atom_index += 1
            print(f" Layer {i+1:2d}: type=center, atoms=1, radius=0.000 Å")
        elif type_[i] == "ck":
            n_atoms = ck_shell_size(h[i], k[i])
            x, y, z = ck_shell_builder(d[i], h[i], k[i])
            for j in range(n_atoms):
                coords[atom_index] = [x[j], y[j], z[j]]
                els.append(el[i])
                atom_index += 1
            r = ck_shell_radius(d[i], h[i], k[i])
            print(
                f" Layer {i+1:2d}: type=CK, h={h[i]}, k={k[i]}, atoms={n_atoms}, radius={r:.3f} Å"
            )
        else:
            am_n, am_m = am_index_n(h[i], k[i]), am_index_m(h[i], k[i])
            n_atoms = am_shell_size(am_n, am_m)
            x, y, z = am_shell_builder(d[i], am_n, am_m)
            for j in range(n_atoms):
                coords[atom_index] = [x[j], y[j], z[j]]
                els.append(el[i])
                atom_index += 1
            r = am_shell_radius(d[i], am_n, am_m)
            print(
                f" Layer {i+1:2d}: type=AM, h={h[i]}, k={k[i]}, atoms={n_atoms}, radius={r:.3f} Å"
            )

    if atom_index != N:
        print(f"\n⚠️ Warning: Expected {N} atoms, built {atom_index}.\n")

    # --- Write ASE object ---
    nano = Atoms(els, positions=coords)
    fname = f"{nano.get_chemical_formula()}.xyz"
    write(fname, nano)

    # --- Summary ---
    print("\n✅ Icosahedron built successfully!\n")
    print(f" Total layers : {n}")
    print(f" Total atoms  : {N}")
    print(f" Final radius : {r_prev:.3f} Å")
    print(f" Saved to     : {fname}\n")


if __name__ == "__main__":
    main()
