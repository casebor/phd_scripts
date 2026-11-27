#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2026 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  

import numpy as np
from typing import List
import biotite.structure as struc

# These points are organized in the following way: the first point is on the Y-axis,
# the following points are distributed into three layers, the first layer is below
# the first point and oriented to the X-axis, then it follows a clock-wise order;
# the next layer follows the same principle. Hence, the order of the points can
# be used later for debugging purposes
points = np.array([[ 0.000000, 1.000000, 0.000000],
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

def rotate_points(points: List[np.ndarray], axis: List[float],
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
        rotated = rotate_points(points, axis, angle_degrees)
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
          [sx*sz*(1-cos_t) - sy*sin_t,  sy*sz*(1-cos_t) + sx*sin_t,  sz*sz*(1-cos_t) + cos_theta]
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
    return get_unit_vector(vec)

def get_his_vec_ring(atoms):
    ring_atoms = []
    for at in atoms:
        if at.atom_name in ["CG","CD2","ND1","CE1","NE2"]:
            ring_atoms.append(at.coord)
        if at.atom_name == "NE2":
            at_ne2 = at.coord
    assert len(ring_atoms) == 5
    ring_atoms = np.array(ring_atoms)
    ring_com = ring_atoms.mean(axis=0)
    ring_vec = ring_com - at_ne2
    return get_unit_vector(ring_vec)


def func1(clusterfile):
    hand_file = struc.io.pdb.PDBFile(clusterfile)
    ser_clu = hand_file.get_structure()
    ser_vec = get_ser_cb_og_vec(ser_clu[0])
    hand_file = struc.io.pdb.PDBFile("HIS_CA_CB_cluster_01.pdb")
    his_clu = hand_file.get_structure()
    his_vec_ring = get_his_vec_ring(his_clu[0])
    his_vec_rot = get_his_vec_rot(his_clu[0])
    rotated_his_coords



def debug():
    pts = points * 3
    # print(pts)
    rots = rotate_points(pts, axis=[3,5,1], angle_degrees=45)
    i = 27
    # print(rots)
    for r in rots:
        print("pseudoatom p{}, pos=[{:8.6f}, {:8.6f}, {:8.6f}], color=magenta".format(i, r[0], r[1], r[2]))
        i += 1


