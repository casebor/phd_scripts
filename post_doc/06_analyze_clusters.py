#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2026 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  


import os
import json
import time
import warnings
import numpy as np
import MDAnalysis as mda
import multiprocessing as mp
import matplotlib.pyplot as plt
from collections import defaultdict
from MDAnalysis.lib.distances import calc_angles
import biotite.structure as struc
import biotite.structure.io.pdb as pdb_hand


def get_all_files_from(inpath):
    data = [(p,s,f) for (p,s,f) in os.walk(inpath)]
    data.pop(0)
    data.sort(key=lambda x:x[0])
    files = []
    for d in data:
        files.extend([os.path.join(d[0], f) for f in d[2]])
    files.sort()
    return files

def _load_pdbs_to_trajMDA(clu_files):
    topo = mda.Universe(clu_files[0])
    coords = np.empty([len(clu_files), topo.atoms.n_atoms, 3], dtype=np.float32)
    for i, cf in enumerate(clu_files):
        _frame = mda.Universe(cf)
        coords[i] = _frame.atoms.positions
    topo.load_new(coords)
    return topo

def calculate_descriptorsMDA(inpath="04_clusters"):
    files = get_all_files_from(inpath)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traj = _load_pdbs_to_traj(files)
    ser_cb = traj.select_atoms("resname SER and name CB")
    ser_og = traj.select_atoms("resname SER and name OG")
    his_ne2 = traj.select_atoms("resname HIS and name NE2")
    his_nd1 = traj.select_atoms("resname HIS and name ND1")
    asp_cb = traj.select_atoms("resname ASP and name CB")
    asp_cg = traj.select_atoms("resname ASP and name CG")
    angs1 = []
    angs2 = []
    for frame in traj.trajectory:
        ang1 = calc_angles(ser_cb.positions, ser_og.positions, his_ne2.positions)[0]
        ang2 = calc_angles(asp_cb.positions, asp_cg.positions, his_nd1.positions)[0]
        angs1.append(float(np.rad2deg(ang1)))
        angs2.append(float(np.rad2deg(ang2)))
    return files, angs1, angs2

def _load_pdbs_to_traj(clu_files):
    topo = pdb_hand.PDBFile.read(clu_files[0]).get_structure()
    coords = np.empty([len(clu_files), topo.array_length(), 3], dtype=np.float32)
    for i, cf in enumerate(clu_files):
        _hs = pdb_hand.PDBFile.read(cf).get_structure()
        coords[i] = _hs.coord[0]
    traj = struc.from_template(topo, coords)
    return traj

def calculate_descriptors(inpath="04_clusters"):
    files = get_all_files_from(inpath)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traj =_load_pdbs_to_traj(files)
    ser_cb = traj.res_name == "SER"
    ser_cb &= traj.atom_name == "CB"
    ser_og = traj.res_name == "SER"
    ser_og &= traj.atom_name == "OG"
    his_ne2 = traj.res_name == "HIS"
    his_ne2 &= traj.atom_name == "NE2"
    his_nd1 = traj.res_name == "HIS"
    his_nd1 &= traj.atom_name == "ND1"
    asp_cb = traj.res_name == "ASP"
    asp_cb &= traj.atom_name == "CB"
    asp_cg = traj.res_name == "ASP"
    asp_cg &= traj.atom_name == "CG"
    angs1 = np.rad2deg(struc.angle(traj[:,ser_cb], traj[:,ser_og], traj[:,his_ne2]))
    angs2 = np.rad2deg(struc.angle(traj[:,asp_cb], traj[:,asp_cg], traj[:,his_nd1]))
    return files, angs1.reshape(angs1.shape[0]), angs2.reshape(angs2.shape[0])

def _get_sizes(clu_files):
    clusters = defaultdict(int)
    for cf in clu_files:
        chunks = cf.split("/")
        clusters[chunks[1]] += 1
    return clusters



data = calculate_descriptors("04_clusters")
clusters = _get_sizes(data[0])
bdat1 = []
bdat2 = []
clu_ids = list(clusters.keys())
clu_ids.sort()
i = 0
for cid in clu_ids:
    bdat1.append(data[1][i:i+clusters[cid]])
    bdat2.append(data[2][i:i+clusters[cid]])
    i += clusters[cid]

fig, ax = plt.subplots()
# ax.set_ylabel()
bplot = ax.boxplot(bdat1)
fig.savefig("test.png", dpi=300)

