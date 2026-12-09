#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2025 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  


import os
import json
import numpy as np
from os import path
import MDAnalysis as mda
import multiprocessing as mp
from MDAnalysis.analysis import distances as mda_di


def _equalize_his(first, second):
    mask = []
    for fr in first.resids:
        mask.append(fr in second.resids)
    mask = np.array(mask)
    first = first[mask]
    mask = []
    for sr in second.resids:
        mask.append(sr in first.resids)
    mask = np.array(mask)
    second = second[mask]
    return first, second

def get_his_atoms_in_chain(atoms, protein):
    rids = np.unique(atoms.resids)
    ne2, nd1 = mda.AtomGroup([], protein), mda.AtomGroup([], protein)
    for i in rids:
        _ne2 = atoms.select_atoms("resid {} and name NE2".format(i))
        _nd1 = atoms.select_atoms("resid {} and name ND1".format(i))
        if len(_ne2)==0 or len(_nd1)==0:
            continue
        else:
            if len(_ne2) == len(_nd1):
                ne2 += _ne2
                nd1 += _nd1
    return ne2, nd1

def present_triad(protein, code, dist1=5.0, dist2=5.0):
    # Since there were issues between atoms that were not in the same chain, now
    # I check only between atoms that are in the same chain. This will mean that
    # if there are active sites composed by two or more chains, this approach
    # will disregard them
    chains = np.unique(protein.select_atoms("protein").chainIDs)
    triads = []
    for ch in chains:
        try:
            _ch_atoms = protein.select_atoms("chainID "+ch)
        except:
            print("Error on pdb", code, "with chain", ch)
            continue
        _his_atoms = _ch_atoms.select_atoms("resname HIS")
        his_ne2, his_nd1 = get_his_atoms_in_chain(_his_atoms, protein)
        ser_og = _ch_atoms.select_atoms("resname SER and name OG")
        asp_cg = _ch_atoms.select_atoms("resname ASP and name CG")
        to_reject = len(ser_og) == 0
        to_reject |= len(his_ne2) == 0
        to_reject |= len(his_nd1) == 0
        to_reject |= len(asp_cg) == 0
        if to_reject:
            continue
        if len(his_nd1) != len(his_ne2):
            print("Amount of atom in HIS is not matching:", code)
            continue
        dists_ser_his = mda_di.distance_array(ser_og.positions, his_ne2.positions)
        dists_his_asp = mda_di.distance_array(his_nd1.positions, asp_cg.positions)
        mask_sh = dists_ser_his < dist1
        mask_hd = dists_his_asp < dist2
        if mask_sh.shape[1] != mask_hd.shape[0]:
            print("Error in masks:", code)
            continue
        if mask_sh.sum() > 0 and mask_hd.sum() > 0:
            triad_ids = []
            _s, _h = np.where(mask_sh == True)
            for s_id,h_id in zip(_s,_h):
                if mask_hd[h_id].sum() > 0:
                    _d = np.where(mask_hd[h_id] == True)[0]
                    for d_id in _d:
                        triad_ids.append((s_id, h_id, d_id))
            if len(triad_ids) > 0:
                for ids in triad_ids:
                    s = {"chain":ser_og[ids[0]].chainID, "resid":int(ser_og[ids[0]].resid),
                         "resname":ser_og[ids[0]].resname, "atom":ser_og[ids[0]].name,
                         "pos":ser_og[ids[0]].position.tolist(), "dist":dists_ser_his[ids[0],ids[1]]}
                    he = {"chain":his_ne2[ids[1]].chainID, "resid":int(his_ne2[ids[1]].resid),
                          "resname":his_ne2[ids[1]].resname, "atom":his_ne2[ids[1]].name,
                          "pos":his_ne2[ids[1]].position.tolist(), "dist":dists_ser_his[ids[0],ids[1]]}
                    hd = {"chain":his_nd1[ids[1]].chainID, "resid":int(his_nd1[ids[1]].resid),
                          "resname":his_nd1[ids[1]].resname, "atom":his_nd1[ids[1]].name,
                          "pos":his_nd1[ids[1]].position.tolist(), "dist":dists_his_asp[ids[1],ids[2]]}
                    d = {"chain":asp_cg[ids[2]].chainID, "resid":int(asp_cg[ids[2]].resid),
                         "resname":asp_cg[ids[2]].resname, "atom":asp_cg[ids[2]].name,
                         "pos":asp_cg[ids[2]].position.tolist(), "dist":dists_his_asp[ids[1],ids[2]]}
                    triads.append((s, he, hd, d))
    if len(triads) == 0:
        return None
    return triads

def split_pdb_files(filelist, nproc):
    fsize = int(np.ceil(len(filelist)/nproc))
    fout = []
    for i in range(nproc):
        fout.append(filelist[i*fsize:(i+1)*fsize])
    return fout

def _process_pdbs(files):
    outs = {}
    for f in files:
        protein = mda.Universe(f)
        prot_code = os.path.basename(f)[:-7]
        outs[prot_code] = present_triad(protein, prot_code, 3.5, 4.0)
        protein.trajectory.close()
    return outs

def search_database(datapath, nproc=20):
    codes = os.listdir(datapath)
    files = []
    for c in codes:
        _path = os.path.join(datapath, c)
        _files = os.listdir(_path)
        _files = [os.path.join(_path, f) for f in _files]
        files.extend(_files)
    batches = split_pdb_files(files, nproc)
    processing = []
    results = {}
    pool = mp.Pool(processes=nproc)
    for b in batches:
        processing.append(pool.apply_async(_process_pdbs, args=(b,)))
    for p in processing:
        results.update(p.get())
    pool.close()
    return results

def function():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = search_database("/media/casebor/e5a88398-bb94-4e21-9e17-a96197885a3c/PDB_database_03_12_2026/mmCIF")
    with open("search_3.5A_4A_singlechain_list.json", "w") as outs:
        outs.write(json.dumps(results, indent=2))

function()

