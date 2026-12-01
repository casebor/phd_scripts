#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2026 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  

import os
import numpy as np
import itertools as itt
from typing import List
import biotite.structure as struc
import biotite.structure.io.pdb as pdb_hand


# These points are organized in the following way: the first point is on the Y-axis,
# the following points are distributed into three layers, the first layer is below
# the first point and oriented to the X-axis, then it follows a clock-wise order;
# the next layer follows the same principle. Hence, the order of the points can
# be used later for debugging purposes
POINTS = np.array([[ 0.000000, 1.000000, 0.000000],
                   [ 0.525730, 0.850652, 0.000000],
                   [ 0.162456, 0.850654, 0.499995],
                   [-0.425323, 0.850654, 0.309011],
                   [-0.425323, 0.850654,-0.309011],
                   [ 0.162456, 0.850654,-0.499995],
                   [ 0.894426, 0.447216, 0.000000],
                   [ 0.688189, 0.525736, 0.499997],
                   [ 0.276388, 0.447220, 0.850649],
                   [-0.262869, 0.525738, 0.809012],
                   [-0.723607, 0.447220, 0.525725],
                   [-0.850648, 0.525736, 0.000000],
                   [-0.723607, 0.447220,-0.525725],
                   [-0.262869, 0.525738,-0.809012],
                   [ 0.276388, 0.447220,-0.850649],
                   [ 0.688189, 0.525736,-0.499997],
                   [ 0.951058, 0.000000, 0.309013],
                   [ 0.587786, 0.000000, 0.809017],
                   [ 0.000000, 0.000000, 1.000000],
                   [-0.587786, 0.000000, 0.809017],
                   [-0.951058, 0.000000, 0.309013],
                   [-0.951058, 0.000000,-0.309013],
                   [-0.587786, 0.000000,-0.809017],
                   [ 0.000000, 0.000000,-1.000000],
                   [ 0.587786, 0.000000,-0.809017],
                   [ 0.951058, 0.000000,-0.309013]], dtype=np.float32)

HIS = struc.info.residue("HIS")
HID = HIS[HIS.atom_name != "HE2"].copy()
HID.res_name[:] = "HID"
ASP = struc.info.residue("ASP")
ASP = ASP[ASP.atom_name != "HD2"].copy()


def get_unit_vector(vector: np.ndarray) -> np.ndarray:
    """ Returns the unit vector of vector.
    """
    assert np.linalg.norm(vector) > 0.0, "Vector error: vector has magnitude of 0"
    return vector / np.linalg.norm(vector)

def get_angle_deg(vec0: np.ndarray, vec1: np.ndarray) -> float:
    """ Return angle [0..pi] between two vectors."""
    vec0 = np.array(vec0, dtype=np.float32)
    vec1 = np.array(vec1, dtype=np.float32)
    assert np.linalg.norm(vec0) != 0.0, "Value error: magnitude of vec0 cannot be 0.0"
    assert np.linalg.norm(vec1) != 0.0, "Value error: magnitude of vec1 cannot be 0.0"
    vec0 /= np.linalg.norm(vec0)
    vec1 /= np.linalg.norm(vec1)
    return np.degrees(np.arccos(np.clip(np.dot(vec0, vec1), -1.0, 1.0)))

def rotate_coords(points: List[np.ndarray], axis: List[float],
                  angle_degrees: float) -> List[np.ndarray]:
    """
    Rotate a set of 3D points around an arbitrary vector (axis) by a given angle.
    
    Parameters:
    - points: List of points, where each point is a numpy array/list of shape (3,)
    - axis: Vector defining the rotation axis (not necessarily unit length)
    - angle_degrees: Angle in degrees around which to rotate
    
    Returns:
    - List of rotated points, same structure as input
    
    Example:
        points = [[1, 0, 0], [0, 1, 0]]
        axis = [1, 1, 1]
        angle_degrees = 45
        rotated = rotate_coords(points, axis, angle_degrees)
    """
    # Validate inputs
    if len(points) == 0:
        return []
    # Convert angle to radians
    theta_degrees = np.radians(angle_degrees)
    axis_normalized = get_unit_vector(axis)
    sx, sy, sz = axis_normalized[0], axis_normalized[1], axis_normalized[2]
    # Convert angle to radians
    cos_t = np.cos(theta_degrees)
    sin_t = np.sin(theta_degrees)
    # Construct rotation matrix and the matrix takes the form of:
    #   | x*x*(1-c)+c   x*y*(1-c)-z*s   x*z*(1-c)+y*s|
    #   |y*x*(1-c)+z*s   y*y*(1-c)+c    y*z*(1-c)-x*s|
    #   |x*z*(1-c)-y*s  y*z*(1-c)+x*s    z*z*(1-c)+c |
    rotmat = np.array([
          [sx*sx*(1-cos_t) + cos_t,     sx*sy*(1-cos_t) - sz*sin_t,  sx*sz*(1-cos_t) + sy*sin_t],
          [sx*sy*(1-cos_t) + sz*sin_t,  sy*sy*(1-cos_t) + cos_t,     sy*sz*(1-cos_t) - sx*sin_t],
          [sx*sz*(1-cos_t) - sy*sin_t,  sy*sz*(1-cos_t) + sx*sin_t,  sz*sz*(1-cos_t) + cos_t]
    ])
    # Apply rotation to each point
    rotated_points = [rotmat @ pt for pt in points]
    return rotated_points

def get_ser_cb_og_vec(atoms):
    for at in atoms:
        if at.atom_name == "CB":
            at_cb = at.coord
        if at.atom_name == "OG":
            at_og = at.coord
    vec = at_og - at_cb
    return get_unit_vector(vec), at_og

def get_hid_vec_ring(atoms, atom_name="NE2"):
    ring_atoms = []
    for at in atoms:
        if at.atom_name in ["CG","CD2","ND1","CE1","NE2"]:
            ring_atoms.append(at.coord)
        if at.atom_name == atom_name:
            at_dir = at.coord
    assert len(ring_atoms) == 5
    ring_atoms = np.array(ring_atoms)
    ring_com = ring_atoms.mean(axis=0)
    ring_vec = ring_com - at_dir
    return get_unit_vector(ring_vec)

def move_hid_atoms(ser_atoms, hid_atoms):
    for atom in ser_atoms:
        if atom.atom_name == "OG":
            move_to = atom.coord
    for i,atom in enumerate(hid_atoms):
        hid_atoms[i] = struc.translate(atom, -move_to)

def get_angle_rad(v0: np.ndarray, v1: np.ndarray) -> float:
    """ Return angle [0..pi] between two vectors."""
    v0 = np.array(v0, dtype=np.float32)
    v1 = np.array(v1, dtype=np.float32)
    assert np.linalg.norm(v0) != 0.0, "Value error: magnitude of v0 cannot be 0.0"
    assert np.linalg.norm(v1) != 0.0, "Value error: magnitude of v1 cannot be 0.0"
    v0 /= np.linalg.norm(v0)
    v1 /= np.linalg.norm(v1)
    return np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0))

def get_angle_deg(v0: np.ndarray, v1: np.ndarray) -> float:
    """ Return angle [0..pi] between two vectors."""
    v0 = np.array(v0, dtype=np.float32)
    v1 = np.array(v1, dtype=np.float32)
    assert np.linalg.norm(v0) != 0.0, "Value error: magnitude of v0 cannot be 0.0"
    assert np.linalg.norm(v1) != 0.0, "Value error: magnitude of v1 cannot be 0.0"
    v0 /= np.linalg.norm(v0)
    v1 /= np.linalg.norm(v1)
    return np.degrees(np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0)))

def get_normal_from_vecs(vec1, vec2):
    vec1u = get_unit_vector(vec1)
    vec2u = get_unit_vector(vec2)
    norm = np.cross(vec1u, vec2u)
    return get_unit_vector(norm)

def rotate_hid_NE2(hid_atoms, vec, angle):
    coord = hid_atoms.coord.copy()
    for atom in hid_atoms:
        if atom.atom_name == "NE2":
            support = atom.coord
    for i in range(len(hid_atoms)):
        coord[i] = struc.rotate_about_axis(coord[i], vec, angle, support)
    return coord, support

def rotate_asp_CG(asp_atoms, vec, angle):
    coord = asp_atoms.coord.copy()
    for atom in asp_atoms:
        if atom.atom_name == "CG":
            support = atom.coord
    for i in range(len(asp_atoms)):
        coord[i] = struc.rotate_about_axis(coord[i], vec, angle, support)
    return coord, support

def move_atoms_to_pt(atoms, to_zero, point):
    atoms -= to_zero
    return atoms + point

def rotate_points(points, vec):
    vec_y = np.array([0.,1.,0.])
    angle = get_angle_deg(vec, vec_y)
    norm = get_unit_vector(np.cross(vec, vec_y))
    return rotate_coords(points, norm, -angle)

def move_points(points, pos):
    return points + pos

def get_asp_side_vector(atoms):
    for at in atoms:
        if at.atom_name == "CB":
            at_cb = at.coord
        if at.atom_name == "CG":
            at_cg = at.coord
    side_vector = get_unit_vector(at_cg-at_cb)
    return side_vector

def get_asp_new_pos(atoms, dir_vec, dist=3.3):
    for at in atoms:
        if at.atom_name == "ND1":
            at_nd1 = at.coord
    return at_nd1 - dir_vec*dist

def build_triads(ser_clufile, hid_clufile, asp_clufile, debug=True):
    if not os.path.isdir("conformers"):
        os.makedirs("conformers", exist_ok=True)
    # First load the file with the clusters for each residue
    hand_file = pdb_hand.PDBFile.read(ser_clufile)
    ser_clu = hand_file.get_structure()
    hand_file = pdb_hand.PDBFile.read(hid_clufile)
    hid_clu = hand_file.get_structure()
    hand_file = pdb_hand.PDBFile.read(asp_clufile)
    asp_clu = hand_file.get_structure()
    # We create a chain object to have SER and HID in the same molecule, and add
    # templates for both residues. The chains are different here only because
    # PyMol has issues when rendering if they are in the same chain.
    # TODO: This is only added here for debugging purposes, in the final stage
    # should be all residues in the same chain.
    chain_temp = struc.AtomArray(0)
    _ser = struc.info.residue("SER")
    for i in range(len(_ser)):
        _ser.chain_id[i] = "A"
        _ser.res_id[i] = 1
    _hid = HID.copy()
    for i in range(len(_hid)):
        _hid.chain_id[i] = "B"
        _hid.res_id[i] = 5
    _asp = ASP.copy()
    for i in range(len(_asp)):
        _asp.chain_id[i] = "C"
        _asp.res_id[i] = 9
    chain_temp += _ser
    chain_temp += _hid
    chain_temp += _asp
    # We need to rotate the points to align with the CB-OG vector of each rotamer.
    # Hence, we need to calculate the vectors and points for each conformation
    for si,ser_conf in enumerate(ser_clu):
        points = POINTS.copy() * 3
        ser_vec, ser_og = get_ser_cb_og_vec(ser_conf)
        # First we rotate the points and then translate them to the OG atom
        points = rotate_points(points, ser_vec)
        points = move_points(points, ser_og)
        # For each point, we need to generate all the HID conformations possible
        for pi,point in enumerate(points):
            hid_coords = np.empty([len(hid_clu)*len(asp_clu),hid_clu.array_length(), 3])
            asp_coords = np.empty([len(hid_clu)*len(asp_clu),asp_clu.array_length(), 3])
            for hi,hid_conf in enumerate(hid_clu):
                # Get the necessary vectors that will be employed in following steps
                ser_pt_vec = get_unit_vector(point - ser_og)
                hid_vec_ring = get_hid_vec_ring(hid_conf)
                # Now we calculate the normal vector between ser_pt_vec and hid_vec_ring and
                # the angle between them. Thid will be useful for aligning both vectors, so
                # at the end they will form a OG-NE2_ring 180 angle
                ser_hid_norm = get_normal_from_vecs(ser_pt_vec, hid_vec_ring)
                ser_hid_angle = get_angle_rad(ser_pt_vec, hid_vec_ring)
                # Now with the angle and the vector, we can rotate the atoms of HID to align
                # with the vector from SER using atom NE2 as pivot
                rot_hid, hid_ne2 = rotate_hid_NE2(hid_conf, ser_hid_norm, -ser_hid_angle)
                rot_hid = move_atoms_to_pt(rot_hid, hid_ne2, point)
                rot_hid = struc.from_template(HID, rot_hid[np.newaxis,:])
                rot_hid = rot_hid.get_array(0)
                # asp_coords = np.empty([len(asp_clu),len(asp_clu[0]), 3])
                for ai,asp_conf in enumerate(asp_clu):
                    asp_vec = get_asp_side_vector(asp_conf)
                    # We need a new vector for the HID ring, but thid time pointing
                    # to the ND1 atom because we will align the ASP to thid vector
                    hid_vec_ring = get_hid_vec_ring(rot_hid, "ND1")
                    hid_asp_norm = get_normal_from_vecs(hid_vec_ring, asp_vec)
                    hid_asp_angle = get_angle_rad(hid_vec_ring, asp_vec)
                    rot_asp, asp_cg = rotate_asp_CG(asp_conf, hid_asp_norm, -hid_asp_angle)
                    new_pos = get_asp_new_pos(rot_hid, hid_vec_ring, 3.3)
                    rot_asp = move_atoms_to_pt(rot_asp, asp_cg, new_pos)
                    asp_coords[hi*len(asp_clu)+ai] = rot_asp
                # build the numpy arrays for each residue
                hid_coords[hi*len(asp_clu):(hi+1)*len(asp_clu)] = np.broadcast_to(rot_hid.coord, (len(asp_clu),rot_hid.array_length(),3))
            # Now we create a ser of coordinates for each point and each rotamer
            # of HID with the same SER coordinates
            ser_coords = np.broadcast_to(ser_conf.coord, (hid_coords.shape[0],ser_conf.array_length(),3))
            # Create the chain object using the template created before, and we
            # add the coordinates of SER, HID and ASP with np.hstack, since the coords
            # need to be together, not one after the other
            chain = struc.from_template(chain_temp, np.hstack([ser_coords, hid_coords, asp_coords]))
            outfile = "conformers/conf_S{:0>2}_p{:0>2}.pdb".format(si, pi)
            struc.io.save_structure(outfile, chain)
        if debug:
            debug_triad_build_pymol(points, si)

def debug_triad_build_pymol(points, ser_id):
    out = ""
    for p in points:
        out += "pseudoatom points, pos=[{:8.6f}, {:8.6f}, {:8.6f}], color=violet\n".format(p[0], p[1], p[2])
    for i in range(points.shape[0]):
        out += "load conf_S{:0>2}_p{:0>2}.pdb\n".format(ser_id, i)
    out += "as lines, all\n"
    out += "as nb_spheres, points\n"
    out += "care_color_HH all\n"
    out += "color violet, points\n"
    out += "hide lines, element H\n"
    out += "show sticks, resn SER\n"
    out += "center resn SER and name OG\n"
    with open("conformers/debug_S{:0>2}.pml".format(ser_id), "w") as outstream:
        outstream.write(out)

def get_ser_normal(ser_atoms):
    for atom in ser_atoms:
        if atom.atom_name == "CA":
            ca = atom.coord
        if atom.atom_name == "CB":
            cb = atom.coord
    return get_unit_vector(cb-ca)

def same_side_on_plane(normal, point, atoms):
    # We only calculate the constant d for the plane equation AX + BY + CZ + D = 0
    # since ABC are known, these a re the components of the normal, so A = nx,
    # B = ny and C = nz
    d = -np.dot(normal, point)
    # Then we create a point on the side of the plane that points towards the
    # backbone of the residue to store its value
    temp = point - normal
    temp = np.dot(normal, temp) + d
    for atom in atoms:
        # Depending which atom we choose here, the method will be less or more
        # restrictive with the conformations allowed.
        # TODO: check later if the distance from the position is inside a threshold
        if atom.atom_name == "CA":
            # We use the coordinates of CA to check the value provided by the
            # plane equation
            pos = np.dot(normal, atom.coord) + d
            # Check if has the same sign as the temp point
            if pos*temp > 0:
                return True
    return False

def get_vdw_sum_pow(elem1, elem2):
    d = struc.info.vdw_radius_single(elem1)
    d += struc.info.vdw_radius_single(elem2)
    d /= 2.0
    return d*d

def get_cov_sum_pow(elem1, elem2):
    radii = {"C":0.77, "H":0.37, "O":0.73, "N":0.75, "S":1.02}
    d = radii[elem1] + radii[elem2]
    return d*d

def get_pow_distance(at1, at2):
    dist = at1.coord - at2.coord
    return dist[0]*dist[0] + dist[1]*dist[1] + dist[2]*dist[2]

def are_atoms_clashing(atoms1, atoms2):
    elems = set(atoms1.element).union(set(atoms2.element))
    pairs = [c for c in itt.product(elems, repeat=2)]
    distances = {}
    for p in pairs:
        distances[p] = get_vdw_sum_pow(p[0], p[1])
    for at1 in atoms1:
        for at2 in atoms2:
            dist = get_pow_distance(at1, at2)
            if dist <= distances[(at1.element, at2.element)]:
                return True
    return False

def evaluate_backbones(conformer_path):
    conformer_name = os.path.basename(conformer_path)
    hand_file = pdb_hand.PDBFile.read(conformer_path)
    traj = hand_file.get_structure()
    ser_mask = traj[0].res_name == "SER"
    hid_mask = traj[0].res_name == "HID"
    asp_mask = traj[0].res_name == "ASP"
    valid_frames = []
    for frame in traj:
        ser_norm = get_ser_normal(frame[ser_mask])
        ser_cb_mask = traj[0].res_name == "SER"
        ser_cb_mask &= traj[0].atom_name == "CB"
        is_valid = same_side_on_plane(ser_norm, frame[ser_cb_mask].coord[0], frame[hid_mask])
        is_valid &= same_side_on_plane(ser_norm, frame[ser_cb_mask].coord[0], frame[asp_mask])
        is_valid &= not are_atoms_clashing(frame[ser_mask], frame[~ser_mask])
        is_valid &= not are_atoms_clashing(frame[hid_mask], frame[asp_mask])
        if is_valid:
            valid_frames.append(frame)
    print("Valid conformations for", conformer_name, "file:", len(valid_frames))
    if len(valid_frames) > 0:
        if not os.path.isdir("validated"):
            os.makedirs("validated", exist_ok=True)
        coords = np.empty([len(valid_frames),len(traj[0]), 3])
        for i,frame in enumerate(valid_frames):
            coords[i] = frame.coord
        chain = struc.from_template(traj[0], coords)
        outfile = os.path.join("validated", conformer_name)
        struc.io.save_structure(outfile, chain)



# build_triads("ser_clusters.pdb", "hid_clusters.pdb", "asp_clusters.pdb")
conf_files = [os.path.join("conformers",f) for f in os.listdir("conformers") if f.startswith("conf_") and f.endswith(".pdb")]
conf_files.sort()
for cf in conf_files:
    evaluate_backbones(cf)
