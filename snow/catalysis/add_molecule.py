import numpy as np
from scipy.spatial.distance import cdist

from snow.misc.rototranslation import align_z_to_axis, rotate_around_ax
from snow.descriptors.shape_descriptors import geometric_com as gcom
from snow.descriptors.coordination import coordination_number, bridge_gcn, three_hollow_gcn, four_hollow_gcn
from snow.descriptors.utils import minimum_image

def add_molecule(el: list[str],
                coords: np.ndarray, 
                site: np.ndarray, 
                direction: np.ndarray, 
                distance: float, 
                el_molecule: list[str], 
                coords_molecule: np.ndarray,
                theta: float=0.,
                phi: float=0.,
                molecule_only: bool=False):
    """
    Add a molecule at a distance from a given site and along a given direction. 

    Regarding the final orientation: the molecule will be taken as provided to the function, 
    rotated by theta (angle wrt direction vector around the x axis) and phi (angle around the direction vector),
    and placed at a distance from the adsorption site along the given direction. Provide its coordinates 
    so that the anchor atom/site is in the origin.
    
    Parameters
    ----------
    el: list[str]
        list of chemical symbols of atoms in the system.
    coords: np.ndarray
        positions of atoms in the system
    site: np.ndarray
        coordinates of the adsorption site. The anchor atom will be placed at a distance=distance from this site
    direction: np.ndarray
        direction (3-d vector) to place the adsorbed molecule in
    distance: float 
        distance at which to place the (anchor atom of the) molecule
    el_molecule: list[str]
        list of chemical symbols of the atoms in the molecule
    coords_molecule: np.ndarray
        cooridnates of the atoms making up the molecule
    theta: float, deafult 0.
        angle in radians with respect to the direction vector. The molecule will be rotated around the original
        x axis of an angle theta, resulting in an adsorbed configuration with theta being the angle between the
        direction vector and the initial z axis of your molecule
    phi: float, default 0.
        angle in radians to rotate the molecule around the direction vector.
    molecule_only: bool, default False
        Only return the elements list and coords array of the molecule rather than those of the entire system.
    

    Returns
    -------
    new_el : list[str]
        the list of chemnical symbols of atoms in the system with the adsorbed molecule
    new_coords : np.ndarray
        coordinates of atoms in the system with the adsorbed molecule
    
    """

    #rotate the molecule 
    if theta != 0.:
        coords_molecule = rotate_around_ax(coords_molecule, [1.,0.,0.], theta)
    if phi != 0.:
        coords_molecule = rotate_around_ax(coords_molecule, [0.,0.,1.], phi)

    #normalize direction
    norm_direction = np.asarray(direction, dtype=float)
    norm_direction /= np.linalg.norm(norm_direction)

    #compute shift
    shift = distance*norm_direction

    #place molecule
    coords_molecule = align_z_to_axis(coords_molecule, norm_direction)
    coords_adsorbed_molecule = np.array([coord_mol + site + shift for coord_mol in coords_molecule])

    if molecule_only:
        return el_molecule, coords_adsorbed_molecule

    else:
        el = el + el_molecule
        coords = np.vstack([coords, coords_adsorbed_molecule])

        return el, coords


def get_local_neighbours(coords, site, cutoff, box=None):
    """get coordinates of atoms inside a given cutoff wrt to a given site
    
    Parameters
    ----------
    coords : np.ndarray
        coordinates of the atoms in the system
    site : np.ndarray
        site around which the cutoff sphere is deifned
    cutoff : float
        cutoff value to distinguish atoms inside or outside the bubble
    box : np.ndarray, optional
        simulation box for periodic boundary conditions ((3,), (3,2) or (3,3)). If given, the periodic
        images of the neighbours closest to the site are returned.
    
    Returns
    -------
    neighbours : list
        list of coordinates of atoms inside the cutoff sphere wrt to center """


    coords = np.asarray(coords, dtype=float)
    displacements = coords - site
    if box is not None:
        displacements = minimum_image(displacements, box)
    neighbours = site + displacements[np.linalg.norm(displacements, axis=1) < cutoff]

    if neighbours is None:
        raise Exception("cutoff is too small in locally_normal_direction, no neighbours found to define a locally normal direction.")

    return neighbours

def locally_normal_direction(coords: np.ndarray, site: np.ndarray, cutoff: float, box=None):
    """
    get a locally normal orinetation with respect to a site on a surface.

    get a direction to place adsorbed molecules on nanoparticles and surfaces
    by computing the line connecting the adsorption site 
    and the (geometric) center of mass of the local environment of the site.
    
    Parameters
    ----------
    coords : np.ndarray
        coordinates of the atoms in the system
    site : np.ndarray
        cordinates of the site
    cutoff : float
        cutoff value to define the local atomic environment of the site 
    box : np.ndarray, optional
        simulation box for periodic boundary conditions

    Returns
    -------
    direction : np.ndarray
        the vector pointing in the locally normal direction.
    """

    #should we remove the two atoms from birdge sites neighbour calculations?

    #get neighbours of the site
    neighbours = get_local_neighbours(coords, site, cutoff, box)

    #compute a locally normal direction

    direction = site - gcom(neighbours)

    if np.all( direction == np.array([0.,0.,0.]) ):
        raise Exception("cutoff is too small in locally_normal_direction, not enough neighbours found to define a locally normal direction (the adsorption site coincides with the geometric center of mass of the neighbourhood).")

    direction = direction / np.linalg.norm(direction)

    return direction 


def triplet_normal(coords: np.ndarray, triplet: list[int], cutoff, box=None):
    """
    get the normal direction wrt to a plane defined by the three atoms making up a triplet.

    You still need a cutoff to define a lcoal atomic environmoment - this is used to compute
    the 'outside' orientation with respect to the local surface.

    Parameters
    ----------
    coords : np.ndarray
        coordinates of the atoms in the system
    triplet : list[int]
        list of the ids of the atoms making up the triplet
    cutoff : float
        cutoff value to define the local atomic environment of the atom to correctly point outwards wrt to the surface
    box : np.ndarray, optional
        simulation box for periodic boundary conditions

    Returns
    -------
    normal : np.ndarray
        the vector pointing in the locally normal direction.

    """

    p1, p2, p3 = coords[triplet[0]], coords[triplet[1]], coords[triplet[2]]
    if box is not None:
        # use the periodic images of the triplet atoms closest to the first one
        p2, p3 = p1 + minimum_image(np.array([p2 - p1, p3 - p1]), box)

    ax1 = p2-p1
    ax2 = p3-p1

    normal = np.cross(ax1, ax2)
    normal /= np.linalg.norm(normal)

    #a check on orientation:
    site = (p1+p2+p3)/3.
    neighs = get_local_neighbours(coords, site, cutoff, box)

    if np.dot(normal, site-gcom(neighs)) >= 0:
        return normal
    else:
        return normal*-1.


def fourplet_normal(coords: np.ndarray, fourplet: list[int], cutoff, box=None):
    """
    get the local normal direction for a fourplet of atoms.

    get the normal direction wrt to the surface defined by the atoms in a fourplet.
    If the four atoms are not on a single plane, an average over the planes defined 
    by the possible triplets is returned.
    You still need a cutoff to define a local atomic environmoment - this is used to compute
    the 'outside' orientation with respect to the local surface.

    Parameters
    ----------
    coords : np.ndarray
        coordinates of the atoms in the system
    fourplet : list[int]
        list of the ids of the atoms making up the fourplet
    cutoff : float
        cutoff value to define the local atomic environment of the atom to correctly point outwards wrt to the surface
    box : np.ndarray, optional
        simulation box for periodic boundary conditions

    Returns
    -------
    normal : np.ndarray
        the vector pointing in the locally normal direction.
    """

    p1, p2, p3, p4 = coords[fourplet[0]], coords[fourplet[1]], coords[fourplet[2]], coords[fourplet[3]]
    
    n1 = triplet_normal(coords, [fourplet[0], fourplet[1], fourplet[2]], cutoff, box)
    n2 = triplet_normal(coords, [fourplet[0], fourplet[1], fourplet[3]], cutoff, box)
    n3 = triplet_normal(coords, [fourplet[1], fourplet[2], fourplet[3]], cutoff, box)
    n4 = triplet_normal(coords, [fourplet[0], fourplet[2], fourplet[3]], cutoff, box)

    normal = n1+n2+n3+n4
    return normal / np.linalg.norm(normal)



def check_overlapping(el: list[str], coords: np.ndarray, atomic_radii: dict):
    """
    Check if any atom in the system is overlapping with any other atom.

    Parameters
    ----------
    el : list[str]
        list of chemical symbols of atoms in the system
    coords : np.ndarray
        coordinates of atoms in the system
    atomic_radii : dict
        a dictionary in the form { element : radius } to check that generated
        geometries do not have overlapping atoms
    
    Returns
    -------
    overlap : bool
        wether atoms are overlapping in this configuration or not
    
    """

    radii = np.array([atomic_radii[s] for s in el])          # (N,)
    radii_sum = radii[:, None] + radii[None, :]              # (N, N) pairwise sums

    dist_matrix = cdist(coords, coords)                      # (N, N) pairwise distances

    # ignore self-pairs by setting diagonal to infinity
    np.fill_diagonal(dist_matrix, np.inf)

    return np.any(dist_matrix < radii_sum)#, np.where(dist_matrix < radii_sum)

def cover_sites(el, coords, sites, directions, el_adsorbate, coords_adsorbate, distance, atomic_radii, ratio=1.0,
                theta=0., phi=0., seed=None, verbose=True, box=None):
    """
    Place molecules on the given sites, in random order, skipping those that would overlap with other atoms.

    Only the atoms of each new molecule are checked against the atoms already in the system (substrate and
    previously placed molecules), so the substrate itself may have overlapping radii.

    Parameters
    ----------
    el : list
        list of chemical symbols of atoms in the original system
    coords : np.ndarray
        coordinates of atoms in the original system
    sites : np.ndarray
        (n_sites, 3) coordinates of the adsorption sites
    directions : np.ndarray
        (n_sites, 3) outward directions along which molecules are placed on each site
    el_adsorbate : list
        list of chemical symbols of atoms in the molecule to be added
    coords_adsorbate : np.ndarray
        coordinates of atoms in the molecule to be added (anchor atom in the origin)
    distance : float
        distance at which the molecule should be placed from the adsorption site
    atomic_radii : dict
        a dictionary in the form { element : radius } to check that generated
        geometries do not have overlapping atoms
    ratio : float, default 1.0
        fraction of the placed molecules to keep (randomly chosen)
    theta : float
        tilt angle in radians of the molecule with respect to the direction vector
    phi : float
        angle in radians to rotate the molecule around the direction vector.
    seed : int, optional
        seed of the random number generator, for reproducible coverages. If None, numpy's global
        random state is used.
    verbose : bool, default True
        print how many sites were rejected
    box : np.ndarray, optional
        simulation box: if given, overlaps are checked with the minimum image convention

    Returns
    -------
    new_el : list
        list of chemical symbols of atoms in the system with the appended molecules
    new_coords : np.ndarray
        coordinates of atoms in the system with the appended molecules
    """

    assert 0.0 <= ratio <= 1.0
    rng = np.random if seed is None else np.random.default_rng(seed)

    el = list(el)
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    radii = [atomic_radii[s] for s in el]
    radii_ads = np.array([atomic_radii[s] for s in el_adsorbate])

    placed_coords = [coords]
    el_ads_list = []
    coords_ads_list = []
    overlap_count = 0

    #iterate randomly over sites and try to place a molecule there
    for i in rng.permutation(len(sites)):
        el_ads, coords_ads = add_molecule(el, coords, sites[i], directions[i], distance, el_adsorbate,
                                          coords_adsorbate, theta, phi, molecule_only=True)
        current = np.vstack(placed_coords)
        if box is None:
            dist = cdist(coords_ads, current)
        else:
            dist = np.linalg.norm(minimum_image(coords_ads[:, None, :] - current[None, :, :], box), axis=-1)
        too_close = dist < radii_ads[:, None] + np.asarray(radii)[None, :]
        if too_close.any():
            overlap_count += 1
            continue
        placed_coords.append(coords_ads)
        radii.extend(radii_ads)
        el_ads_list.append(list(el_ads))
        coords_ads_list.append(coords_ads)

    if verbose:
        print('tries that resulted in overlapping atoms:', overlap_count)

    #only keep a (random) ratio fraction of the full coverage
    keep = np.arange(len(el_ads_list))
    if ratio < 1.:
        keep = np.sort(rng.choice(len(el_ads_list), int(np.round(ratio * len(el_ads_list))), replace=False))
        if verbose:
            print('only kept', len(keep), 'adsorbates out of', len(el_ads_list), 'possible ones ')

    new_el = el + [s for i in keep for s in el_ads_list[i]]
    new_coords = np.vstack([coords] + [coords_ads_list[i] for i in keep])
    return new_el, new_coords


def surface_sites(coords, cutoff, thr_cn, sites_type='atop', pbc=False, box=None):
    """
    Adsorption sites of a given type on the surface of a system and their outward normal directions.

    Parameters
    ----------
    coords : np.ndarray
        coordinates of atoms in the system
    cutoff : float
        cutoff to compute nearest neighbours and coordination numbers
    thr_cn : int
        only atoms with coordination number < thr_cn are considered surface atoms
    sites_type : str, default 'atop'
        'atop', 'bridge', 'three-hollow' or 'four-hollow'
    pbc : bool, default False
        use periodic boundary conditions, so that atoms at the box faces of e.g. a periodic slab are not
        considered surface atoms
    box : np.ndarray, optional
        simulation box, required if pbc is True ((3,) lengths with coordinates in [0, L), (3,2) or (3,3))

    Returns
    -------
    sites : np.ndarray
        (n_sites, 3) coordinates of the sites. Sites without a well defined outward direction are skipped.
    directions : np.ndarray
        (n_sites, 3) locally normal outward directions
    """
    if pbc and box is None:
        raise ValueError("A box is required when pbc is True")
    nbox = box if pbc else None
    if sites_type == 'atop':
        cns = coordination_number(coords, cutoff, pbc=pbc, box=nbox)
        sites = np.asarray([coord for coord, cn in zip(coords, cns) if cn<thr_cn ])
        normal = [lambda k: locally_normal_direction(coords, sites[k], cutoff, nbox)]
    elif sites_type == 'bridge':
        sites, pairs, bgcns = bridge_gcn(coords, cutoff, thr_cn, pbc=pbc, box=nbox)
        normal = [lambda k: locally_normal_direction(coords, sites[k], cutoff, nbox)]
    elif sites_type == 'three-hollow':
        sites, triplets, tgcns = three_hollow_gcn(coords, cutoff, thr_cn, pbc=pbc, box=nbox)
        normal = [lambda k: triplet_normal(coords, triplets[k], cutoff, nbox)]
    elif sites_type == 'four-hollow':
        sites, fourplets, fgcns = four_hollow_gcn(coords, cutoff, thr_cn, pbc=pbc, box=nbox)
        normal = [lambda k: fourplet_normal(coords, fourplets[k], cutoff, nbox)]
    else:
        raise Exception(f'sites_type {sites_type} not recognized.')

    # sites whose environment is symmetric have no outward direction (e.g. inside a slab without pbc): skip them
    keep, directions = [], []
    for k in range(len(sites)):
        try:
            direction = normal[0](k)
        except Exception:
            continue
        if np.all(np.isfinite(direction)):
            keep.append(k)
            directions.append(direction)
    sites = np.asarray(sites, dtype=float).reshape(-1, 3)[keep]
    return sites, np.asarray(directions, dtype=float).reshape(-1, 3)


def cover_surface(el, coords, cutoff, thr_cn, el_adsorbate, coords_adsorbate, distance, atomic_radii, ratio=1.0,
                  sites_type: str = 'atop', theta=0., phi=0., seed=None, verbose=True, pbc=False, box=None):
    """
    Cover as much as possible the surface of a system with molecules while avoiding overlapping.

    Eventually you can decide to only keep a given fraction of all the molecules with the ratio argument. 
    The order in which sites will tentatively be covered by a molecule is random. The orientation of the molecule can be specified. 
    The sites can be chosen as atop, bridge, three-hollow or four-hollow.
    
    Parameters
    ----------
    el : list
        list of chemical symbols of atoms in the original system
    coords : np.ndarray
        coordinates of atoms in the original system
    cutoff : float
        cutoff to compute nearest neighbours and (generalized) coordination numbers
    thr_cn : int
        only atoms with coordination number < thr_cn are considered surface atoms
    el_adsorbate : list
        list of chemical symbols of atoms in the molecule to be added
    coords_adsorbate : np.ndarray
        coordinates of atoms in the molecule to be added
    distance : float
        distance at which the molecule should be placed from the adsorption site
    atomic_radii : dict
        a dictionary in the form { element : radius } to check that generated
        geometries do not have overlapping atoms
    ratio : float, default 1.0
        ratio of molecules to keep on the surface. Default to 1.0, which means that all molecules
        that were placed stayed in place. If ratio is < 1., only an according fraction of the molecules that
        were placed on the surface are eventually kept and returned by the function.
    sites_type : str, default 'atop'
        decide where the adsorbed molecules should be placed (either 'atop', 'bridge', 'three-hollow', or 'four-hollow')
    theta: float
        angle in radians with respect to the direction vector. The molecule will be rotated around the original
        x axis of an angle theta, resulting in an adsorbed configuration with theta being the angle between the
        direction vector and the initial z axis of your molecule
    phi: float
        angle in radians to rotate the molecule around the direction vector.
    seed : int, optional
        seed of the random number generator, for reproducible coverages. If None (default), numpy's
        global random state is used.
    verbose : bool, default True
        print how many sites were rejected because of overlapping atoms
    pbc : bool, default False
        use periodic boundary conditions (e.g. for slabs: no molecules on the periodic box faces)
    box : np.ndarray, optional
        simulation box, required if pbc is True. With (3,) box lengths, coordinates must lie in [0, L).

    Returns
    -------
    test_el : list
        list of chemical symbols of atoms in the system with the appended molecules
    test_coords : np.ndarray
        coordinates of atoms in the system with the appended molecules
    
    """

    sites, directions = surface_sites(coords, cutoff, thr_cn, sites_type, pbc=pbc, box=box)
    return cover_sites(el, coords, sites, directions, el_adsorbate, coords_adsorbate, distance, atomic_radii,
                       ratio=ratio, theta=theta, phi=phi, seed=seed, verbose=verbose, box=box if pbc else None)
