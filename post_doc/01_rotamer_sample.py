#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2025 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  

import numpy as np
import biotite.structure as struc
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster


# HIS = struc.info.residue("HIS")
# HID = HIS[HIS.atom_name != "HE2"].copy()
# HID.res_name[:] = "HID"


def get_rotamers(resname, bbone=None, sample_size=60):
    if bbone is None:
        bbone = ["N", "C", "O", "OXT"]
    resid = struc.info.residue(resname)
    bond_list = resid.bonds
    rotatable_bonds = struc.find_rotatable_bonds(bond_list)
    for atom_name in bbone:
        index = np.where(resid.atom_name == atom_name)[0][0]
        rotatable_bonds.remove_bonds_to(index)
    print("Rotatable bonds in", resname + ":")
    for atom_i, atom_j, _ in rotatable_bonds.as_array():
        print(resid.atom_name[atom_i] + " <-> " + resid.atom_name[atom_j])
    
    vdw_radii = np.zeros(resid.array_length())
    for i, element in enumerate(resid.element):
        vdw_radii[i] = struc.info.vdw_radius_single(element)
    # The Minimum required distance between two atoms is mean of their
    # VdW radii
    vdw_radii_mean = (vdw_radii[:, np.newaxis] + vdw_radii[np.newaxis, :]) / 2
    ### Rotate randomly about bonds ###
    np.random.seed(0)
    rotamer_coord = np.zeros((sample_size, resid.array_length(), 3))
    for i in range(sample_size):
        # Coordinates for the current rotamer model
        coord = resid.coord.copy()
        for atom_i, atom_j, _ in rotatable_bonds.as_array():
            # The bond axis
            axis = coord[atom_j] - coord[atom_i]
            # Position of one of the involved atoms
            support = coord[atom_i]
            # Only atoms at one side of the rotatable bond should be moved
            # So the original Bondlist is taken...
            bond_list_without_axis = resid.bonds.copy()
            # ...the rotatable bond is removed...
            bond_list_without_axis.remove_bond(atom_i, atom_j)
            # ...and these atoms are found by identifying the atoms that
            # are still connected to one of the two atoms involved
            rotated_atom_indices = struc.find_connected(bond_list_without_axis, root=atom_i)
            accepted = False
            while not accepted:
                # A random angle between 0 and 360 degrees
                angle = np.random.rand() * 2 * np.pi
                # Rotate
                coord[rotated_atom_indices] = struc.rotate_about_axis(
                    coord[rotated_atom_indices], axis, angle, support)
                # Check if the atoms clash with each other:
                # The distance between each pair of atoms must be larger
                # than the sum of their VdW radii, if they are not bonded to
                # each other
                accepted = True
                distances = struc.distance(coord[:, np.newaxis], coord[np.newaxis, :])
                clashed = distances < vdw_radii_mean
                for clash_atom1, clash_atom2 in zip(*np.where(clashed)):
                    if clash_atom1 == clash_atom2:
                        # Ignore distance of an atom to itself
                        continue
                    if (clash_atom1, clash_atom2) not in bond_list:
                        # Nonbonded atoms clash
                        # -> structure is not accepted
                        accepted = False
        rotamer_coord[i] = coord
    rotamers = struc.from_template(resid, rotamer_coord)
    ### Superimpose backbone onto first model for better visualization ###
    rotamers = struc.superimpose(rotamers[0], rotamers,
        atom_mask=struc.filter_peptide_backbone(rotamers)).apply(rotamers)
    return rotamers

def get_rotamers2(resname, bbone=None, sample_size=60):
    if bbone is None:
        bbone = ["N", "C", "O", "OXT"]
    resid = struc.info.residue(resname)
    for i in range(len(resid)):
        resid.chain_id[i] = "A"
    bond_list = resid.bonds
    rotatable_bonds = struc.find_rotatable_bonds(bond_list)
    for atom_name in bbone:
        index = np.where(resid.atom_name == atom_name)[0][0]
        rotatable_bonds.remove_bonds_to(index)
    print("Rotatable bonds in", resname + ":")
    for atom_i, atom_j, _ in rotatable_bonds.as_array():
        print(resid.atom_name[atom_i] + " <-> " + resid.atom_name[atom_j])
    
    vdw_radii = np.zeros(resid.array_length())
    for i, element in enumerate(resid.element):
        vdw_radii[i] = struc.info.vdw_radius_single(element)
    # The Minimum required distance between two atoms is mean of their
    # VdW radii
    vdw_radii_mean = (vdw_radii[:, np.newaxis] + vdw_radii[np.newaxis, :]) / 2
    ### Rotate randomly about bonds ###
    np.random.seed(0)
    final_coords = []
    ini_coords = []
    for atom_i, atom_j, _ in rotatable_bonds.as_array():
        if len(ini_coords) == 0:
            ini_coords = [resid.coord.copy()]
        else:
            ini_coords = final_coords
            final_coords = []
        for i_coord in ini_coords:
            for i in range(sample_size):
                coord = i_coord.copy()
                axis = coord[atom_j] - coord[atom_i]
                support = coord[atom_i]
                bond_list_without_axis = resid.bonds.copy()
                bond_list_without_axis.remove_bond(atom_i, atom_j)
                rotated_atom_indices = struc.find_connected(bond_list_without_axis, root=atom_i)
                accepted = False
                while not accepted:
                    angle = np.random.rand() * 2 * np.pi
                    coord[rotated_atom_indices] = struc.rotate_about_axis(
                        coord[rotated_atom_indices], axis, angle, support)
                    accepted = True
                    distances = struc.distance(coord[:, np.newaxis], coord[np.newaxis, :])
                    clashed = distances < vdw_radii_mean
                    for clash_atom1, clash_atom2 in zip(*np.where(clashed)):
                        if clash_atom1 == clash_atom2:
                            continue
                        if (clash_atom1, clash_atom2) not in bond_list:
                            accepted = False
                final_coords.append(coord)
    final_coords = np.array(final_coords)
    rotamers = struc.from_template(resid, final_coords)
    rotamers = struc.superimpose(rotamers[0], rotamers,
        atom_mask=struc.filter_peptide_backbone(rotamers)).apply(rotamers)
    print("Number of conformations generated:", rotamers.coord.shape[0])
    if resname == "HIS":
        _mask = rotamers.res_name == "HIS"
        _mask &= rotamers.atom_name == "HE2"
        rotamers = rotamers[:,~_mask].copy()
        rotamers.res_name[:] = "HID"
    elif resname == "ASP":
        _mask = rotamers.res_name == "ASP"
        _mask &= rotamers.atom_name == "HD2"
        rotamers = rotamers[:,~_mask].copy()
    return rotamers

def get_clusters(prepname, atoms, threshold=0.5):
    h_inds = np.where(atoms[0].element != "H")[0]
    h_coords = np.empty([len(atoms), len(h_inds), 3], dtype=np.float32)
    for i in range(len(atoms)):
        h_coords[i] = atoms[i][h_inds].coord
    _temp = struc.AtomArray(len(h_inds))
    h_atoms = struc.from_template(_temp, h_coords)
    dist_mat = np.zeros([h_atoms.shape[0], h_atoms.shape[0]])
    for i in range(h_atoms.shape[0]):
        for j in range(i+1, h_atoms.shape[0]):
            _fitted = struc.superimpose(h_atoms[i], h_atoms[j]).apply(h_atoms[j])
            _rmsd = struc.rmsd(h_atoms[i], _fitted)
            dist_mat[i,j] = dist_mat[j,i] = _rmsd
    sq_mat = squareform(dist_mat)
    tree = linkage(sq_mat, method="ward")
    labels = fcluster(tree, t=threshold, criterion="distance")
    clusts = list(set(labels))
    for c in clusts:
        _clu_i = np.where(labels == c)[0]
        struc.io.save_structure("{}_cl_{:0>2}.pdb".format(prepname, c), atoms[_clu_i])

def make_cluster_inputs():
    out = """parm SER_all.pdb
trajin SER_all.pdb
cluster serclus hieragglo clusters 5 complete rms nofit !@H= out ser_clusters.out info ser_clusters.info summary ser_clusters.summ singlerepout ser_clusters.pdb singlerepfmt pdb
go
quit
"""
    with open("ser_clust.in", "w") as outstream:
        outstream.write(out)
    out = """parm HIS_all.pdb
trajin HIS_all.pdb
cluster hisclus hieragglo clusters 20 complete rms nofit !@H= out his_clusters.out info his_clusters.info summary his_clusters.summ singlerepout his_clusters.pdb singlerepfmt pdb
go
quit
"""
    with open("his_clust.in", "w") as outstream:
        outstream.write(out)
    out = """parm ASP_all.pdb
trajin ASP_all.pdb
cluster aspclus hieragglo clusters 20 complete rms nofit !@H= out asp_clusters.out info asp_clusters.info summary asp_clusters.summ singlerepout asp_clusters.pdb singlerepfmt pdb
go
quit
"""
    with open("asp_clust.in", "w") as outstream:
        outstream.write(out)


# Rotamers for SER are simpler since there is only the OG that moves with respect
# to the rest of the residue
# myrot = get_rotamers2("SER")
# struc.io.save_structure("SER_all.pdb", myrot)
# get_clusters("SER", myrot)

# In the case of HIS it is a bit more complicated, since the rotation can occur
# between CB-CG and CG-ring, so two rotations were performed. At the end, the
# total number of structures should be one ring rotation per bond rotation
# myrot = get_rotamers("HIS", bbone=["N", "C", "O", "OXT", "CG"])
# get_clusters("Z_HIS_CA_CB", myrot)
# myrot = get_rotamers("HIS", bbone=["N", "C", "O", "OXT", "CA"])
# get_clusters("Z_HIS_CB_CG", myrot)

# myrot = get_rotamers2("HIS")
# struc.io.save_structure("HID_all.pdb", myrot)
# get_clusters("HIS", myrot)

myrot = get_rotamers2("ASP", bbone=["N", "C", "O", "OXT", "OD2"])
# struc.io.save_structure("ASP_all.pdb", myrot)

# make_cluster_inputs()